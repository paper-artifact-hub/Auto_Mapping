import sys,json,time,platform,os,csv
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits,threadpool_info
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'work'))
from core import load_context,save_csv,sha256
import subset_complete as sub
OUT=Path(__file__).resolve().parent
ctx=load_context(ROOT/'configs/project.json');rf=ctx.artifact(1)
t0=time.perf_counter();art=joblib.load(ROOT/'models/subset_complete.joblib');subset_load=time.perf_counter()-t0
weights=ctx.weights();rows=[];timings=[];features=[];winners=[]
def decide_rf(x,w):return (ctx.predict(rf,x)@w).argmin(1)
def decide_sub(x,w):
 f=sub.features(x,w);p=np.column_stack([np.maximum(np.expm1(m.predict(f)),0) for m in art['models']]);return sub.choose(p)
with threadpool_limits(1):
 for group in ['synthetic','qasm','transfer']:
  cases,x,z,t,extra=sub.data(ctx,group);n=len(cases);ix=np.arange(n);pred=ctx.predict(rf,x)
  backs=np.array([c['backend'] for c in cases]);sets=[('all',np.ones(n,dtype=bool))]+[(b,backs==b) for b in sorted(set(backs))]
  for wi,w in enumerate(weights):
   a=(pred@w).argmin(1);idx=decide_sub(x,w);cost,quality,seconds=sub.costs(z,t,w,extra);oracle=cost.min(1);orig=z@w
   choices={'rf32':(1<<a)-1,'subset_model':idx}
   for k,m in enumerate(ctx.mappers):choices[m]=np.full(n,(1<<k)-1)
   choices['oracle']=sub.choose(cost)
   for b,mask in sets:
    for name,k in choices.items():
     rows.append(dict(dataset=group,backend=b,weight_id=wi,objective='equal' if wi==4 else 'mixed' if wi>4 else 'single',method=name,n=int(mask.sum()),cost=float(cost[ix,k][mask].mean()),regret=float((cost[ix,k]-oracle)[mask].mean()),quality=float(quality[ix,k][mask].mean()),mapping_s=float(seconds[ix,k][mask].mean()),all_mappers_s=float(t.sum(1)[mask].mean()),mean_mappers=float(sub.MASKS[k].sum(1)[mask].mean())))
    share=np.bincount(orig[mask].argmin(1),minlength=4)/mask.sum()
    for k,m in enumerate(ctx.mappers):winners.append(dict(dataset=group,backend=b,weight_id=wi,objective='equal' if wi==4 else 'mixed' if wi>4 else 'single',mapper=m,win_share=float(share[k])))
  # Existing feature component timings: retain exact boundaries and provenance.
  with ctx.database() as db:
   for c in cases:
    d=json.loads(db.execute('select data from cases where id=?',(c['instance_id'],)).fetchone()[0]);e=db.execute('select parse_s,feature_s from extra where id=?',(c['instance_id'],)).fetchone();s=db.execute('select parse_s,feature_s from sequence where id=?',(c['instance_id'],)).fetchone()
    features.append(dict(dataset=group,backend=c['backend'],instance=c['instance_id'],base_feature_s=d.get('feature_s'),path_feature_s=e[1],sequence_feature_s=s[1],base_parse_s=d.get('parse_s'),path_parse_s=e[0],sequence_parse_s=s[0],historical_cpu='not recorded in public export'))
  print('DONE',group,flush=True)
 save_csv(OUT/'per_weight_backend.csv',rows);save_csv(OUT/'oracle_winners.csv',winners);save_csv(OUT/'historical_feature_latency.csv',features)
 meta=dict(cpu=platform.processor(),python=platform.python_version(),cpu_affinity=sorted(os.sched_getaffinity(0)),threads=[{k:v for k,v in t.items() if k!='filepath'} for t in threadpool_info()],subset_load_s=subset_load,model_sha256=sha256(ROOT/'models/subset_complete.joblib'),rf_sha256=sha256(ctx.path('model')),filter=sub.FILTER_AUDIT,notes='Cached performance and historical feature statistics only. Decision latency is measured by timing_matched/measure.py under matched resource limits.')
 (OUT/'metadata.json').write_text(json.dumps(meta,indent=2));print('COMPLETE',flush=True)
