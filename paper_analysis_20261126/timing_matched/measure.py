import sys,os,json,time,platform
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits,threadpool_info
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'work'))
from core import load_context,save_csv,sha256
import subset_complete as sub
OUT=Path(__file__).resolve().parent;ctx=load_context(ROOT/'configs/project.json');rf=ctx.artifact(1);art=joblib.load(ROOT/'models/subset_complete.joblib');weights=ctx.weights()
def rf_dec(x,w):return (ctx.predict(rf,x)@w).argmin(1)
def sub_dec(x,w):
 p=np.column_stack([np.maximum(np.expm1(m.predict(sub.features(x,w))),0) for m in art['models']]);return sub.choose(p)
# Compute shared feature transformation once per invocation, as deployment does.
def sub_dec(x,w):
 f=sub.features(x,w);p=np.column_stack([np.maximum(np.expm1(m.predict(f)),0) for m in art['models']]);return sub.choose(p)
raw=[];mapping=[];summary=[];counts=[]
with threadpool_limits(1):
 for group in ['qasm','transfer']:
  cases,x,z,t,extra=sub.data(ctx,group);ix=np.arange(len(cases));pred=ctx.predict(rf,x)
  for wi in range(4,len(weights)):
   w=weights[wi];a=(pred@w).argmin(1);b=sub_dec(x,w);seconds=sub.costs(z,t,w,extra)[2]
   for method,choice in [('rf32',(1<<a)-1),('subset_model',b)]:
    for i,c in enumerate(cases):mapping.append(dict(dataset=group,scale=c['scale'],instance=c['instance_id'],weight_id=wi,objective='equal' if wi==4 else 'mixed',method=method,mapping_s=float(seconds[i,choice[i]]),all_mappers_s=float(t[i].sum())))
  for _ in range(30):rf_dec(x[:1],weights[4]);sub_dec(x[:1],weights[4])
  for i,c in enumerate(cases):
   for rep in range(3):
    for wi in [4,5+(i+rep)%100]:
     funcs=[('rf32',rf_dec),('subset_model',sub_dec)]
     if rep%2:funcs.reverse()
     for method,fn in funcs:
      one=x[i:i+1];w=weights[wi];st=time.perf_counter_ns();fn(one,w);elapsed=(time.perf_counter_ns()-st)/1e9
      raw.append(dict(dataset=group,scale=c['scale'],instance=c['instance_id'],backend=c['backend'],file=c['file'],repeat=rep,weight_id=wi,objective='equal' if wi==4 else 'mixed',method=method,decision_s=elapsed))
  for scale in ['small','medium','large']:
   cs=[c for c in cases if c['scale']==scale];counts.append(dict(dataset=group,scale=scale,circuits=len(set(c['sha256'] for c in cs)),instances=len(cs)))
  print('DONE',group,flush=True)
 for group in ['qasm','transfer']:
  for scale in ['small','medium','large','all']:
   for objective in ['equal','mixed']:
    for method in ['rf32','subset_model']:
     filt=lambda r:r['dataset']==group and (scale=='all' or r['scale']==scale) and r['objective']==objective and r['method']==method
     d=np.array([r['decision_s'] for r in raw if filt(r)]);m=[r for r in mapping if filt(r)]
     if not len(d):continue
     mt=np.mean([r['mapping_s'] for r in m]);at=np.mean([r['all_mappers_s'] for r in m])
     summary.append(dict(dataset=group,scale=scale,objective=objective,method=method,calls=len(d),decision_ms=d.mean()*1000,median_ms=np.median(d)*1000,p95_ms=np.quantile(d,.95)*1000,mapping_s=mt,all_mappers_s=at,decision_over_mapping_pct=100*d.mean()/mt,decision_over_total_pct=100*d.mean()/(mt+d.mean()),mapping_over_all_pct=100*mt/at))
 save_csv(OUT/'decision_raw.csv',raw);save_csv(OUT/'mapping_cached.csv',mapping);save_csv(OUT/'summary.csv',summary);save_csv(OUT/'counts.csv',counts)
 meta=dict(affinity=sorted(os.sched_getaffinity(0)),python=platform.python_version(),threads=[{k:v for k,v in t.items() if k!='filepath'} for t in threadpool_info()],env={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE']},rf_sha256=sha256(ctx.path('model')),subset_sha256=sha256(ROOT/'models/subset_complete.joblib'),notes='2 CPU,8G allocation matching mapper configuration; numeric threads1,Rayon2. RF prediction n_jobs1. No mapper rerun. Historical mapper means: equal and all100 mixed weights. Inference: 3 repeats per instance, equal and rotating mixed weights; warm single-instance, preprocessing included; feature extraction/loading/IO excluded. Ratio of means, not mean per-instance ratios. Same resource limits, not necessarily same physical CPU as historical cache.',filter=sub.FILTER_AUDIT)
 (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
print('COMPLETE',flush=True)
