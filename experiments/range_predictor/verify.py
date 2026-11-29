"""Independent raw-cache evaluation of both retention protocols and paired intervals."""
import sys,json,csv,time
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'work'))
from core import load_context,save_csv,sha256
import subset_complete as sub
ctx=load_context(ROOT/'configs/project.json');floor=ctx.cfg['cache']['normalization_floor']
art=joblib.load(OUT/'range_model.joblib');multi=joblib.load(ROOT/'models/subset_complete.joblib');rf=ctx.artifact(8)
saved=np.load(OUT/'case_results.npz');report=json.loads((OUT/'report.json').read_text());latency=report['inference_median_ms']/1000
old={(r['dataset'],int(r['weight_id']),r['method']):float(r['cost']) for r in csv.DictReader((OUT/'per_weight.csv').open())}
r_old={(r['dataset'],int(r['weight_id'])):r for r in csv.DictReader((OUT/'per_repeat.csv').open())}
rows=[];intervals=[];maxerr=0.;pureerr=0.
def ci(cases,v):
 keys,inv=np.unique([c['sha256'] for c in cases],return_inverse=True)
 sums=np.bincount(inv,weights=v);cnt=np.bincount(inv);rng=np.random.default_rng(20261128)
 draws=rng.integers(len(keys),size=(2000,len(keys)));b=sums[draws].sum(1)/cnt[draws].sum(1)
 return np.quantile(b,[.025,.975]).tolist()
with threadpool_limits(limits=8):
 for group in ['synthetic','qasm','transfer']:
  cases,x,z,t,extra=sub.data(ctx,group);n=len(cases);ii=np.arange(n)
  raw=[]
  with ctx.database() as db:
   for c in cases:
    d=ctx.record(db,c);raw.append([[d['results'][f'{m}/{r}']['metrics'] for m in ctx.mappers] for r in range(ctx.repeats(c))])
  raw=np.array(raw);rr=np.arange(raw.shape[1])[None,:]
  ranges=np.maximum(np.expm1(np.column_stack([m.predict(np.log1p(x).astype('float32')) for m in art['models']])),floor)
  assert np.array_equal(ranges,saved[group+'_ranges'])
  norm=(raw-raw.min(2,keepdims=True))/np.maximum(np.ptp(raw,axis=2,keepdims=True),floor)
  original_pred=ctx.predict(rf,x);agg={}
  for wi,w in enumerate(ctx.weights()):
   est=np.column_stack([np.maximum(np.expm1(m.predict(sub.features(x,w))),0) for m in multi['models']]);idx=sub.choose(est);mask=sub.MASKS[idx]
   # Enumerate candidate returned mapper costs directly: own normalized score +
   # every other selected mapper's raw runtime divided by actual time range.
   trange=np.maximum(np.ptp(raw[:,:,:,3],axis=2),floor)
   candidate=norm@w + w[3]*((raw[:,:,:,3]*mask[:,None,:]).sum(2)[:,:,None]-raw[:,:,:,3])/trange[:,:,None]
   candidate=np.where(mask[:,None,:],candidate,np.inf)
   predscore=(raw[:,:,:,:3]/ranges[:,None,None,:])@w[:3]
   choose_repeat=np.where(mask[:,None,:],predscore,np.inf).argmin(2)
   dep=candidate[ii[:,None],rr,choose_repeat].mean(1);ideal=candidate.min(2).mean(1)
   choose_mean=np.where(mask,(raw[:,:,:,:3].mean(1)/ranges[:,None,:])@w[:3],np.inf).argmin(1)
   paper=candidate.mean(1)[ii,choose_mean]
   rfidx=(original_pred@w).argmin(1);single=(norm.mean(1)@w)[ii,rfidx]
   maxerr=max(maxerr,abs(paper.mean()-old[group,wi,'multimapper_predicted_range']),abs(dep.mean()-float(r_old[group,wi]['predicted_range_cost'])),abs(ideal.mean()-float(r_old[group,wi]['true_range_cost'])))
   if wi<4:
    pureerr=max(pureerr,float(np.max(np.abs(dep-ideal))))
   obj='single' if wi<4 else 'equal' if wi==4 else 'mixed'
   # Approximate extra J due only to separately measured auxiliary warm inference,
   # skipped for singleton subsets; not a measured end-to-end benchmark.
   overhead=w[3]*latency*(1/trange).mean(1)*(mask.sum(1)>1)
   agg.setdefault(obj,[]).append(np.column_stack([single,ideal,dep,paper,overhead]))
  for obj,vs in agg.items():
   a=np.mean(vs,axis=0)
   rows.append(dict(dataset=group,objective=obj,singlemapper_cost=float(a[:,0].mean()),true_range_cost=float(a[:,1].mean()),predicted_range_cost=float(a[:,2].mean()),cost_reduction_percent=float(100*(a[:,0].mean()-a[:,2].mean())/a[:,0].mean()),estimated_extra_J_auxiliary=float(a[:,4].mean()),predicted_range_cost_with_estimated_auxiliary=float((a[:,2]+a[:,4]).mean())))
   if obj in ['equal','mixed']:
    for name,v in [('predicted_minus_true',a[:,2]-a[:,1]),('predicted_minus_single',a[:,2]-a[:,0])]:
     lo,hi=ci(cases,v);intervals.append(dict(dataset=group,objective=obj,contrast=name,mean=float(v.mean()),ci95_low=lo,ci95_high=hi))
  print('VERIFIED',group,'maxerr',maxerr,'pureerr',pureerr,flush=True)
 assert maxerr<1e-10, maxerr
 assert pureerr<1e-10, pureerr
 # Published experiment scripts have portable paths; verify unchanged core/model inputs.
 assert all(sha256(ROOT/Path(path))==value for path,value in report['provenance'].items() if not str(path).startswith('experiments/'))
 save_csv(OUT/'per_repeat_summary.csv',rows);save_csv(OUT/'per_repeat_ci.csv',intervals)
 ctx.save(OUT/'verification.json',dict(independent_cost_formula_max_error=maxerr,per_repeat_pure_objective_output_loss_max_error=pureerr,original_sources_and_models_unchanged=True,range_model_predictions_match_saved=True,range_model_sha256=sha256(OUT/'range_model.joblib'),verification_source_sha256=sha256(Path(__file__))))
 print('VERIFICATION COMPLETE',maxerr,pureerr,flush=True)
