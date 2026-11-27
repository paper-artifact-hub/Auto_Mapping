"""Cache-only ranking ablation; no training or mapper execution."""
import sys,json,time,platform,argparse
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('root',nargs='?',default=str(Path(__file__).resolve().parents[2]))
parser.add_argument('--output',default='results/reproduced_topk')
args=parser.parse_args()
ROOT=Path(args.root).resolve();OUT=(ROOT/args.output).resolve()
OUT.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(ROOT/'work'))
from core import load_context,save_csv,sha256
import subset_complete as sub
ctx=load_context(ROOT/'configs/project.json');rf=ctx.artifact(1)
art=joblib.load(ROOT/'models/subset_complete.joblib');rows=[];checks=[]
start=time.perf_counter()
with threadpool_limits(1):
 for group in ['synthetic','qasm','transfer']:
  cases,x,z,t,extra=sub.data(ctx,group);n=len(cases);ii=np.arange(n)
  assert not (set(c['sha256'] for c in cases)&set(art['training_circuit_sha256']))
  pred=ctx.predict(rf,x)
  for wi,w in enumerate(ctx.weights()):
   if wi<4:continue
   order=np.argsort(pred@w,axis=1,kind='stable')
   est=np.column_stack([np.maximum(np.expm1(m.predict(sub.features(x,w))),0) for m in art['models']])
   multi=sub.choose(est);counts=sub.MASKS[multi].sum(1)
   prefix=np.cumsum(1<<order,axis=1)-1
   choices={'SingleMapper':prefix[:,0],'Top-2':prefix[:,1],'Top-3':prefix[:,2],
    'Matched Top-k':prefix[ii,counts-1],'MultiMapper':multi}
   assert np.array_equal(sub.MASKS[choices['Matched Top-k']].sum(1),counts)
   actual,quality,seconds=sub.costs(z,t,w,extra)
   original=z@w
   assert np.allclose(actual[:,sub.SINGLES],original,rtol=0,atol=1e-12)
   assert np.allclose(actual.min(1),original.min(1),rtol=0,atol=1e-12)
   # Aggregate fixed baseline is chosen after averaging costs over weights.
   fixed=original.mean(0);oracle=original.min(1).mean()
   for name,idx in choices.items():
    rows.append(dict(dataset=group,objective='equal' if wi==4 else 'mixed',weight_id=wi,
      weights=json.dumps(w.tolist()),method=name,n=n,cost=float(actual[ii,idx].mean()),
      oracle_cost=float(oracle),regret=float((actual[ii,idx]-original.min(1)).mean()),
      quality_cost=float(quality[ii,idx].mean()),mapping_s=float(seconds[ii,idx].mean()),
      mean_mappers=float(sub.MASKS[idx].sum(1).mean()),
      same_subset_as_multi=float((idx==multi).mean()),
      **{f'fixed_{m}':float(fixed[j]) for j,m in enumerate(ctx.mappers)}))
   if wi%25==0:print('PROGRESS',group,wi,flush=True)
  checks.append(dict(dataset=group,n=n,matched_count_equal_on_every_instance_and_weight=True))
  save_csv(OUT/'per_weight.csv',rows)
 summaries=[]
 for group in ['synthetic','qasm','transfer']:
  for objective in ['equal','mixed']:
   for method in ['SingleMapper','Top-2','Top-3','Matched Top-k','MultiMapper']:
    rr=[r for r in rows if r['dataset']==group and r['objective']==objective and r['method']==method]
    assert len(rr)==(1 if objective=='equal' else 100)
    keys=['cost','oracle_cost','regret','quality_cost','mapping_s','mean_mappers','same_subset_as_multi']
    avg={k:float(np.mean([r[k] for r in rr])) for k in keys}
    fixed=[np.mean([r['fixed_'+m] for r in rr]) for m in ctx.mappers];best=int(np.argmin(fixed))
    gap=float(fixed[best]-avg['oracle_cost'])
    summaries.append(dict(dataset=group,objective=objective,method=method,n=rr[0]['n'],weights=len(rr),
       **avg,best_fixed=ctx.mappers[best],best_fixed_cost=float(fixed[best]),oracle_gap=gap,
       closure_percent=100*(fixed[best]-avg['cost'])/gap))
 save_csv(OUT/'summary.csv',summaries)
 # Enforce agreement with previously published baseline results.
 import csv
 refpath=ROOT/'paper_analysis_20261126/performance_summary.csv'
 if refpath.exists():
  ref=list(csv.DictReader(open(refpath)))
  for row in summaries:
   if row['method'] not in ['SingleMapper','MultiMapper']:continue
   name={'SingleMapper':'rf32','MultiMapper':'subset_model'}[row['method']]
   old=next(r for r in ref if r['dataset']==row['dataset'] and r['objective']==row['objective'] and r['method']==name and r['backend']=='all')
   for k in ['cost','regret','mapping_s','closure_percent']:
    assert abs(row[k]-float(old[k]))<1e-8,(row['dataset'],row['method'],k,row[k],old[k])
  print('BASELINES MATCH published results',flush=True)
 (OUT/'metadata.json').write_text(json.dumps(dict(checks=checks,filter=sub.FILTER_AUDIT,
   rf_sha256=sha256(ctx.path('model')),multi_sha256=sha256(ROOT/'models/subset_complete.joblib'),
   elapsed_s=time.perf_counter()-start,python=platform.python_version(),
   rule='Stable ascending RF predicted weighted cost; ties follow mapper order. Matched Top-k borrows only MultiMapper selected cardinality per instance. All costs use original subset_complete.costs and unchanged normalization. Equal instance weights; mixed aggregate averages 100 objective vectors. No retraining or mapper reruns.',
   mappers=ctx.mappers),indent=2))
 print('COMPLETE',time.perf_counter()-start,flush=True)
