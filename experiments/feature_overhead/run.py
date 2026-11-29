"""Measure uncached circuit features + warm decision latency, frozen original models."""
import os,sys,json,time,csv,platform,hashlib
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits,threadpool_info
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work'))
from core import load_context,save_csv,sha256
import subset_complete as sub
import features as feats
ctx=load_context(ROOT/'configs/project.json');cache=ctx.module('cache');cache.configure(ctx)
weights=ctx.weights();floor=ctx.cfg['cache']['normalization_floor']
prov={str(p):sha256(p) for p in [ROOT/'models/sequence22.joblib',ROOT/'models/subset_complete.joblib',ROOT/'work/cache.py',ROOT/'work/features.py',ROOT/'work/core.py',ROOT/'work/subset_complete.py',ROOT/'configs/project.json',Path(__file__)]}
start=time.perf_counter();st=time.perf_counter();rf=ctx.artifact(1);rf_load=time.perf_counter()-st
st=time.perf_counter();multi=joblib.load(ROOT/'models/subset_complete.joblib');multi_load=time.perf_counter()-st
paths={};topos={};setup=[]
# Reusable backend initialization. Includes actual snapshot verification and all
# original topology/calibration routes, not charged anew on every warm request.
for backend in ctx.cfg['groups']['train']+ctx.cfg['groups']['transfer']:
 st=time.perf_counter();cache.backend_data(backend);base_s=time.perf_counter()-st
 snap=json.loads(ctx.path('snapshots',backend).read_text())
 st=time.perf_counter();paths[backend]=feats.routes(snap,ctx.cfg['features']);path_s=time.perf_counter()-st
 st=time.perf_counter();topos[backend]=feats.topology(snap);top_s=time.perf_counter()-st
 setup.append(dict(backend=backend,backend_initialization_s=base_s,calibration_routes_s=path_s,sequence_topology_s=top_s,total_s=base_s+path_s+top_s))
save_csv(OUT/'backend_setup.csv',setup)

def all_features(c):
 # Parse once for the selector. Mapper worker parsing remains in cached pipeline_s.
 st=time.perf_counter();q=cache.load_circuit(ctx.circuit_path(c));parse=time.perf_counter()-st
 st=time.perf_counter();base=cache.features(q,c['backend']);base_time=time.perf_counter()-st
 st=time.perf_counter();weighted={};wd=np.zeros(q.num_qubits);pairs=[]
 for ins in q.data:
  if len(ins.qubits)!=2 or ins.operation.name=='barrier':continue
  a,b=sorted(q.find_bit(x).index for x in ins.qubits);pairs.append((a,b));weighted[a,b]=weighted.get((a,b),0)+1;wd[a]+=1;wd[b]+=1
 logical=sorted(range(q.num_qubits),key=lambda i:(-wd[i],i));physical,errors,durations=paths[c['backend']];placement=dict(zip(logical,physical));values=[];counts=[];lengths=[]
 for (a,b),count in weighted.items():
  x,y=placement[a],placement[b];values.append(errors[x,y]);lengths.append(durations[x,y]);counts.append(count)
 if not counts:extra=[0.,0.,0.,0.]
 else:
  values=np.asarray(values);counts=np.asarray(counts,dtype=float);counts/=counts.sum();mean=float(values@counts);std=float(np.sqrt(((values-mean)**2)@counts));order=np.argsort(values,kind='stable');idx=min(np.searchsorted(np.cumsum(counts[order]),ctx.cfg['features']['quantile']),len(order)-1)
  extra=[mean,std,float(values[order[idx]]),float(np.asarray(lengths)@counts)]
 physical,distance=topos[c['backend']];seq=feats.sequence_features(pairs,q.num_qubits,physical,distance,ctx.cfg['sequence']['windows']);extra_time=time.perf_counter()-st
 return np.asarray(base+extra+seq,dtype=float).reshape(1,32),(parse,base_time,extra_time)

def rf_dec(x,w):return (ctx.predict(rf,x)@w).argmin(1)
def multi_dec(x,w):
 f=sub.features(x,w);p=np.column_stack([np.maximum(np.expm1(m.predict(f)),0) for m in multi['models']]);return sub.choose(p)

def interval(cases,v):
 keys,inv=np.unique([c['sha256'] for c in cases],return_inverse=True);sums=np.bincount(inv,weights=v);counts=np.bincount(inv);rng=np.random.default_rng(20261128);bs=[]
 for _ in range(2000):
  pick=rng.integers(len(keys),size=len(keys));bs.append(sums[pick].sum()/counts[pick].sum())
 return np.quantile(bs,[.025,.975]).tolist()

summary=[];perweight=[];cis=[];latency_summary=[];maxerr=0.;all_arrays={};max_baseline_error=0.
with (ROOT/'results/subset_complete/weights.csv').open() as f:original={(r['dataset'],int(r['weight_id']),r['method']):float(r['cost']) for r in csv.DictReader(f)}
with threadpool_limits(limits=1):
 for group in ['qasm','transfer']:
  cases,x,z,t,extra=sub.data(ctx,group);n=len(cases);ii=np.arange(n);inv_range=[]
  with ctx.database() as db:
   for c in cases:
    d=ctx.record(db,c);times=np.array([[d['results'][f'{m}/{r}']['metrics'][3] for m in ctx.mappers] for r in range(ctx.repeats(c))]);inv_range.append(np.mean(1/np.maximum(np.ptp(times,axis=1),floor)))
  inv_range=np.array(inv_range)
  # Bring parser and both prediction paths to warm state; no timed circuit features
  # are reused for subsequent requests, and each request rereads the QASM input.
  all_features(cases[0])
  for _ in range(30):rf_dec(x[:1],weights[4]);multi_dec(x[:1],weights[4])
  raw=[];timing=np.empty((n,3,3));decision=np.empty((n,3,2,2));feature_total=np.empty((n,3))
  for i,c in enumerate(cases):
   if sha256(ctx.circuit_path(c))!=c['sha256']:raise ValueError('Circuit changed '+c['instance_id'])
   for rep in range(3):
    st=time.perf_counter();one,parts=all_features(c);feature_total[i,rep]=time.perf_counter()-st;timing[i,rep]=parts
    err=float(np.max(np.abs(one[0]-x[i])));maxerr=max(maxerr,err)
    assert np.allclose(one[0],x[i],rtol=1e-12,atol=1e-10),(c['instance_id'],err)
    for oi,wi in enumerate([4,5+(i+rep)%100]):
     funcs=[(0,rf_dec),(1,multi_dec)]
     if (i+rep)%2:funcs.reverse()
     for mi,fn in funcs:
      st=time.perf_counter_ns();fn(one,weights[wi]);elapsed=(time.perf_counter_ns()-st)/1e9;decision[i,rep,oi,mi]=elapsed
      raw.append(dict(dataset=group,instance=c['instance_id'],sha256=c['sha256'],backend=c['backend'],scale=c.get('scale','unknown'),repeat=rep,objective='equal' if oi==0 else 'mixed',weight_id=wi,method='rf32' if mi==0 else 'subset_model',parse_s=parts[0],base24_s=parts[1],extra8_s=parts[2],feature_total_s=feature_total[i,rep],decision_s=elapsed))
   if (i+1)%50==0 or i==n-1:
    print('TIMED',group,i+1,'/',n,'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    save_csv(OUT/f'{group}_timing_raw.csv',raw)
  np.savez_compressed(OUT/f'{group}_timing.npz',feature_components=timing,feature_total=feature_total,decision=decision,instance_id=np.array([c['instance_id'] for c in cases]),inverse_runtime_range=inv_range)
  pred=ctx.predict(rf,x);acc={'equal':[],'mixed':[]}
  for wi,w in enumerate(weights):
   if wi<4:continue
   oi=0 if wi==4 else 1;obj='equal' if wi==4 else 'mixed';f=sub.features(x,w);est=np.column_stack([np.maximum(np.expm1(m.predict(f)),0) for m in multi['models']]);idx=sub.choose(est);rfidx=(1<<(pred@w).argmin(1))-1
   costs,_,seconds=sub.costs(z,t,w,extra);oracle=costs.min(1);sabre=costs[:,(1<<ctx.mappers.index('sabre'))-1]
   rfbase=costs[ii,rfidx];mbase=costs[ii,idx]
   max_baseline_error=max(max_baseline_error,abs(float(rfbase.mean())-original[group,wi,'rf32']),abs(float(mbase.mean())-original[group,wi,'subset_model']))
   h_rf=feature_total.mean(1)+decision[:,:,oi,0].mean(1);h_multi=feature_total.mean(1)+decision[:,:,oi,1].mean(1)
   rfnew=rfbase+float(w[3])*h_rf*inv_range;mnew=mbase+float(w[3])*h_multi*inv_range
   values={'sabre':sabre,'oracle':oracle,'rf32_original':rfbase,'multimapper_original':mbase,'rf32_with_overhead':rfnew,'multimapper_with_overhead':mnew}
   for method,value in values.items():perweight.append(dict(dataset=group,objective=obj,weight_id=wi,method=method,cost=float(value.mean()),regret=float((value-oracle).mean())))
   acc[obj].append(np.column_stack([sabre,oracle,rfbase,mbase,rfnew,mnew,seconds[ii,rfidx],seconds[ii,idx],h_rf,h_multi]))
  for obj,vs in acc.items():
   arr=np.mean(vs,axis=0);means=arr.mean(0);sabre,oracle,rfbase,mbase,rfnew,mnew=means[:6]
   summary.append(dict(dataset=group,objective=obj,instances=n,circuits=len(set(c['sha256'] for c in cases)),sabre_cost=sabre,oracle_cost=oracle,rf_original_cost=rfbase,multi_original_cost=mbase,rf_total_cost=rfnew,multi_total_cost=mnew,original_multi_vs_rf_reduction_pct=100*(rfbase-mbase)/rfbase,total_multi_vs_rf_reduction_pct=100*(rfnew-mnew)/rfnew,total_multi_vs_sabre_reduction_pct=100*(sabre-mnew)/sabre,rf_closure_original=100*(sabre-rfbase)/(sabre-oracle),multi_closure_original=100*(sabre-mbase)/(sabre-oracle),rf_closure_total=100*(sabre-rfnew)/(sabre-oracle),multi_closure_total=100*(sabre-mnew)/(sabre-oracle),rf_mapping_s=means[6],multi_mapping_s=means[7],rf_overhead_s=means[8],multi_overhead_s=means[9]))
   for label,v in [('multi_total_minus_rf_total',arr[:,5]-arr[:,4]),('multi_total_minus_sabre',arr[:,5]-arr[:,0]),('rf_total_minus_sabre',arr[:,4]-arr[:,0])]:
    lo,hi=interval(cases,v);cis.append(dict(dataset=group,objective=obj,contrast=label,mean=float(v.mean()),ci95_low=lo,ci95_high=hi))
   all_arrays[group+'_'+obj]=arr
  for scale in ['all']+sorted(set(c.get('scale','unknown') for c in cases)):
   ix=np.array([i for i,c in enumerate(cases) if scale=='all' or c.get('scale','unknown')==scale])
   for label,vals in [('parse',timing[ix,:,0]),('base24',timing[ix,:,1]),('extra8',timing[ix,:,2]),('features_total',feature_total[ix])]:
    latency_summary.append(dict(dataset=group,scale=scale,component=label,mean_ms=float(vals.mean()*1000),median_ms=float(np.median(vals)*1000),p95_ms=float(np.quantile(vals,.95)*1000),calls=int(vals.size)))
   for oi,obj in enumerate(['equal','mixed']):
    for mi,method in enumerate(['rf32','multimapper']):
     vals=decision[ix,:,oi,mi];latency_summary.append(dict(dataset=group,scale=scale,component=method+'_'+obj,mean_ms=float(vals.mean()*1000),median_ms=float(np.median(vals)*1000),p95_ms=float(np.quantile(vals,.95)*1000),calls=int(vals.size)))
  all_arrays[group+'_sha']=np.array([c['sha256'] for c in cases]);all_arrays[group+'_instances']=np.array([c['instance_id'] for c in cases])
  save_csv(OUT/'summary.csv',summary);save_csv(OUT/'per_weight.csv',perweight);save_csv(OUT/'cluster_ci.csv',cis);save_csv(OUT/'latency_summary.csv',latency_summary)
  print('GROUP COMPLETE',group,json.dumps([r for r in summary if r['dataset']==group]),flush=True)
assert max_baseline_error<1e-10
assert all(sha256(Path(p))==h for p,h in prov.items())
np.savez_compressed(OUT/'case_costs.npz',**all_arrays)
meta=dict(status='complete',rf_load_s=rf_load,multi_load_s=multi_load,feature_max_absolute_difference=maxerr,baseline_max_absolute_difference=max_baseline_error,elapsed_s=time.perf_counter()-start,provenance=prov,python=platform.python_version(),machine=platform.node(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].splitlines()[0],affinity=sorted(os.sched_getaffinity(0)),threads=threadpool_info(),filter=sub.FILTER_AUDIT,notes='Cache-based overhead sensitivity, not full online deployment benchmark. Original selectors frozen. Fresh QASM parsing and all32 features per request, same formulas; parse shared within selector, but mapper worker parses still retained in cached pipeline_s. Backend preprocessing and model loading measured separately, amortized in warm-service results. Numeric1,Rayon2,2CPU8GB. Three timing repetitions per instance, both models timed at equal weights and three rotating mixed weights. Mixed costs cover all100 weights using per-instance mean mixed inference time. Added cost=w_time * measured_mean_overhead * mean(1/original_repeat_runtime_range); original normalization bounds and cached quality decisions unchanged. No mapper rerun; no queue/scheduling, interpreter/library imports, model loading or backend initialization in warm costs. No claim that oracle-dependent retained-output selection is deployable. Bootstrap resamples circuit SHA clusters,2000 samples.')
ctx.save(OUT/'metadata.json',meta)
print('COMPLETE',flush=True)
