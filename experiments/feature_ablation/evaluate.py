import sys,time,json,csv
from pathlib import Path
import numpy as np,joblib
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
ROOT=Path(sys.argv[1]);OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work'))
from core import load_context,sample_weights,save_csv,sha256
import subset_complete as sub
ctx=load_context(ROOT/'configs/project.json');start=time.time()
variants={'base24':list(range(24)),'base_path28':list(range(28)),'base_sequence28':list(range(24))+list(range(28,32)),'full32':list(range(32))}
rows=[];trainlog=[]
with threadpool_limits(2):
 rc,rx,rz,_=ctx.dataset('train')
 mc,mx,mz,mt,me=sub.data(ctx,'train')
 assert rx.shape[1]==mx.shape[1]==32
 datasets={g:sub.data(ctx,g) for g in ['synthetic','qasm','transfer']}
 for g,(cases,*_) in datasets.items():assert not(set(c['sha256'] for c in cases)&set(c['sha256'] for c in rc))
 rf=ctx.artifact(2);origmulti=joblib.load(ROOT/'models/subset_complete.joblib')
 rw=sample_weights(rc,ctx.cfg['train']['domain_weights']);mw=sample_weights(mc,ctx.cfg['train']['domain_weights'])
 tw=np.vstack([np.eye(4),np.ones((1,4))*.25,np.random.default_rng(20261124).dirichlet(np.ones(4),11)])
 targets=np.concatenate([sub.costs(mz,mt,w,me)[0] for w in tw]);sw=np.tile(mw,len(tw));sw*=len(sw)/sw.sum()
 for variant,cols in variants.items():
  begin=time.time();sc=StandardScaler().fit(np.log1p(rx[:,cols]),sample_weight=rw)
  model=RandomForestRegressor(**rf['model'].get_params(deep=False))
  model.fit(sc.transform(np.log1p(rx[:,cols])).astype('float32'),rz.astype('float32').reshape(-1,16),sample_weight=rw*len(rc))
  xx=np.concatenate([np.column_stack([np.log1p(mx[:,cols]),np.broadcast_to(w,(len(mx),4))]).astype('float32') for w in tw])
  models=[]
  for j,old in enumerate(origmulti['models']):
   m=HistGradientBoostingRegressor(**old.get_params(deep=False));m.fit(xx,np.log1p(targets[:,j]),sample_weight=sw);models.append(m)
  joblib.dump(dict(columns=cols,rf=model,scaler=sc,multi=models),OUT/(variant+'.joblib'),compress=3)
  trainlog.append(dict(variant=variant,seconds=time.time()-begin,rf_train=len(rc),multi_train=len(mc)))
  print('TRAINED',variant,time.time()-begin,flush=True)
  for g,(cases,x,z,t,extra) in datasets.items():
   p=model.predict(sc.transform(np.log1p(x[:,cols])).astype('float32')).reshape(-1,4,4);ii=np.arange(len(x))
   for wi,w in enumerate(ctx.weights()):
    if wi<4:continue
    f=np.column_stack([np.log1p(x[:,cols]),np.broadcast_to(w,(len(x),4))]).astype('float32')
    est=np.column_stack([np.maximum(np.expm1(m.predict(f)),0) for m in models])
    actual,q,seconds=sub.costs(z,t,w,extra);orig=z@w
    for name,idx in [('SingleMapper',(1<<(p@w).argmin(1))-1),('MultiMapper',sub.choose(est))]:
     rows.append(dict(variant=variant,model=name,dataset=g,objective='equal' if wi==4 else 'mixed',weight_id=wi,cost=float(actual[ii,idx].mean()),regret=float((actual[ii,idx]-orig.min(1)).mean()),oracle=float(orig.min(1).mean()),mapping_s=float(seconds[ii,idx].mean()),mean_count=float(sub.MASKS[idx].sum(1).mean()),**{'fixed_'+m:float(orig[:,j].mean()) for j,m in enumerate(ctx.mappers)}))
   print('EVALUATED',variant,g,flush=True)
  save_csv(OUT/'per_weight.csv',rows)
 summary=[]
 for v in variants:
  for model in ['SingleMapper','MultiMapper']:
   for g in datasets:
    for obj in ['equal','mixed']:
     rr=[r for r in rows if (r['variant'],r['model'],r['dataset'],r['objective'])==(v,model,g,obj)]
     assert len(rr)==(1 if obj=='equal' else 100)
     avg={k:float(np.mean([r[k] for r in rr])) for k in ['cost','regret','oracle','mapping_s','mean_count']}
     fixed=min(np.mean([r['fixed_'+m] for r in rr]) for m in ctx.mappers)
     summary.append(dict(variant=v,model=model,dataset=g,objective=obj,**avg,closure=100*(fixed-avg['cost'])/(fixed-avg['oracle'])))
 save_csv(OUT/'summary.csv',summary)
 ref=list(csv.DictReader(open(ROOT/'paper_analysis_20261126/performance_summary.csv')))
 checks=[]
 for r in summary:
  if r['variant']!='full32':continue
  old=next(a for a in ref if a['dataset']==r['dataset'] and a['objective']==r['objective'] and a['backend']=='all' and a['method']=={'SingleMapper':'rf32','MultiMapper':'subset_model'}[r['model']])
  checks.append(dict(model=r['model'],dataset=r['dataset'],objective=r['objective'],cost_delta=r['cost']-float(old['cost']),closure_delta=r['closure']-float(old['closure_percent'])))
 (OUT/'metadata.json').write_text(json.dumps(dict(variants=variants,training=trainlog,full32_reproduction=checks,elapsed=time.time()-start,rf_hash=sha256(ctx.path('model')),multi_hash=sha256(ROOT/'models/subset_complete.joblib'),protocol='Each model family retains its own original training population and hyperparameters; same seed, domain weights, targets and evaluation. Only feature columns change. Full32 retrained as control. No mapper reruns.'),indent=2))
 print('COMPLETE',time.time()-start,checks,flush=True)
