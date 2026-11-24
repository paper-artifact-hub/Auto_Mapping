"""Predict costs of all 15 nonempty mapper subsets; cache-only training/evaluation.
Run from project root: python work/subset_complete.py train|evaluate --jobs 8.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from core import load_context, query, budget_mask, sample_weights, sha256, save_csv

MASKS=np.array([[(s>>j)&1 for j in range(4)] for s in range(1,16)],dtype=bool)
SINGLES=np.flatnonzero(MASKS.sum(1)==1)

FILTER_AUDIT={}

def data(ctx,group):
    all_cases=ctx.cases(group);bad=set();failures=[]
    with ctx.database() as db:
        for c in all_cases:
            d=ctx.record(db,c)
            for r in range(ctx.repeats(c)):
                for m in ctx.mappers:
                    v=d['results'][f'{m}/{r}']
                    if v['status']!='ok':
                        bad.add(c['sha256'])
                        failures.append(dict(circuit_id=c['circuit_id'],sha256=c['sha256'],backend=c['backend'],repeat=r,mapper=m,status=v['status']))
    cases=[c for c in all_cases if c['sha256'] not in bad]
    FILTER_AUDIT[group]=dict(original_instances=len(all_cases),kept_instances=len(cases),excluded_instances=len(all_cases)-len(cases),original_circuits=len(set(c['sha256'] for c in all_cases)),kept_circuits=len(set(c['sha256'] for c in cases)),excluded_circuit_sha256=sorted(bad),failures=failures)
    print('FILTER',group,'instances',len(all_cases),'->',len(cases),'excluded circuits',len(bad),flush=True)
    xx=[];zz=[];tt=[];ee=[];floor_count=0
    with ctx.database() as db:
        for c in cases:
            d=ctx.record(db,c);xx.append(d['features']);z,_=ctx.normalized(c,d);zz.append(z)
            times=[];extras=[]
            for r in range(ctx.repeats(c)):
                records=[d['results'][f'{m}/{r}'] for m in ctx.mappers]
                ok=[v for v in records if v['status']=='ok']
                valid=np.array([v['metrics'][3] for v in ok])
                denom=max(float(valid.max()-valid.min()),ctx.cfg['cache']['normalization_floor'])
                floor_count+=int(valid.max()-valid.min()<=ctx.cfg['cache']['normalization_floor'])
                # Use the original cached time metric for successful calls.
                times.append([v['metrics'][3] if v['status']=='ok' else (v.get('pipeline_s') if v.get('pipeline_s') is not None else v['worker_wall_s']) for v in records])
                extras.append(np.asarray(times[-1])/denom)
            tt.append(np.mean(times,axis=0));ee.append(np.mean(extras,axis=0))
    FILTER_AUDIT[group]['normalization_floor_repeats']=floor_count
    print('LOAD',group,'normalization-floor repeats',floor_count,flush=True)
    return cases,np.asarray(xx),np.asarray(zz),np.asarray(tt),np.asarray(ee)

def features(x,w):
    return np.column_stack([np.log1p(x),np.broadcast_to(w,(len(x),4))]).astype('float32')

def costs(z,t,w,extra):
    # Preserve original four-metric score and failure penalties exactly.
    # Returning mapper j pays its old time score, plus raw time/range for
    # every OTHER executed mapper. For successful calls this equals
    # (sum(executed time)-old_min)/old_range, subtracting old_min only once.
    original=z@w;ii=np.arange(len(z));values=[];qualities=[]
    for mask in MASKS:
        members=np.flatnonzero(mask)
        added=np.column_stack([extra[:,members[members!=j]].sum(1) for j in members])
        candidate=original[:,members]+float(w[3])*added
        pos=candidate.argmin(1);chosen=members[pos]
        values.append(candidate[ii,pos]);qualities.append(z[ii,chosen,:3]@w[:3])
    return np.column_stack(values),np.column_stack(qualities),t@MASKS.T

def choose(pred):
    # Prefer smaller sets in numerical ties.
    order=np.lexsort((np.arange(15),MASKS.sum(1)))
    return order[pred[:,order].argmin(1)]

def train(ctx,path,jobs):
    if path.exists():raise FileExistsError(path)
    start=time.perf_counter();cases,x,z,t,extra=data(ctx,'train')
    mass=sample_weights(cases,ctx.cfg['train']['domain_weights'])
    rng=np.random.default_rng(20261124)
    weights=np.vstack([np.eye(4),np.ones((1,4))*.25,rng.dirichlet(np.ones(4),11)])
    xx=np.concatenate([features(x,w) for w in weights]);yy=np.concatenate([costs(z,t,w,extra)[0] for w in weights])
    sw=np.tile(mass,len(weights));sw*=len(sw)/sw.sum()
    models=[]
    print('TRAIN',xx.shape,'targets',yy.shape,flush=True)
    for j,mask in enumerate(MASKS):
        model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.05,l2_regularization=1,early_stopping=False,random_state=20261124)
        model.fit(xx,np.log1p(yy[:,j]),sample_weight=sw);models.append(model)
        print('FIT SUBSET',j+1,mask.astype(int).tolist(),'elapsed',round(time.perf_counter()-start,1),flush=True)
    artifact=dict(models=models,masks=MASKS.tolist(),mappers=ctx.mappers,metrics=ctx.metrics,input='log1p32 + user weights4',target='log1p(min over returned mapper j in subset: original normalized score_j + w_time * mean(sum(other executed runtime)/original repeat time range))',normalization='unchanged core.Context.normalized; original failure penalty and floor',filter_audit=FILTER_AUDIT.copy(),training_instances=len(cases),training_weights=weights.tolist(),training_circuit_sha256=sorted(set(c['sha256'] for c in cases)),training_s=time.perf_counter()-start,seed=20261124)
    path.parent.mkdir(parents=True,exist_ok=True);joblib.dump(artifact,path,compress=3)
    ctx.save(path.with_suffix('.json'),{k:v for k,v in artifact.items() if k not in ('models','training_circuit_sha256')})
    print('TRAIN COMPLETE',artifact['training_s'],flush=True)

def evaluate(ctx,path,out,jobs):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);art=joblib.load(path);rf=ctx.artifact(jobs);gate=joblib.load(ctx.path('gate_model'))
    assert gate['rf_sha256']==sha256(ctx.path('model'))
    ctx.cfg['data']['addon']['validation_prefix']=10**12
    rows=[];summary=[];selections=[]
    for group in ('val','synthetic','qasm','transfer'):
        cases,x,z,t,extra=data(ctx,group);assert not(set(c['sha256'] for c in cases)&set(art['training_circuit_sha256']))
        pred=ctx.predict(rf,x);n=len(cases);ii=np.arange(n)
        mass=sample_weights(cases,ctx.cfg['train']['domain_weights']) if group=='val' else np.ones(n)/n
        for wi,w in enumerate(ctx.weights(validation=group=='val')):
            f,a,b,_=query(x,pred,w);rank=np.maximum(np.expm1(gate['model'].predict(f)),0);trigger=budget_mask(rank,.25,True)
            rfidx=(1<<a)-1;gateidx=((1<<a)+trigger*(1<<b))-1
            est=np.column_stack([np.maximum(np.expm1(m.predict(features(x,w))),0) for m in art['models']])
            actual,qual,seconds=costs(z,t,w,extra)
            assert np.allclose(actual[:,SINGLES],z@w,rtol=0,atol=1e-12)
            assert np.allclose(actual.min(1),(z@w).min(1),rtol=0,atol=1e-12)
            choices={'rf32':rfidx,'aligned25':gateidx,'subset_model':choose(est),'new_single_only':SINGLES[est[:,SINGLES].argmin(1)],'sabre':np.full(n,(1<<ctx.mappers.index('sabre'))-1),'oracle_subset':choose(actual)}
            rf_cost=float(mass@actual[ii,rfidx]);rfq=float(mass@qual[ii,rfidx]);rft=float(mass@seconds[ii,rfidx]);oracle=actual.min(1)
            for method,idx in choices.items():
                value=float(mass@actual[ii,idx]);qvalue=float(mass@qual[ii,idx]);runtime=float(mass@seconds[ii,idx]);cnt=MASKS[idx].sum(1)
                rows.append(dict(dataset=group,objective='single' if wi<4 else 'equal' if wi==4 else 'mixed',weight_id=wi,weights=json.dumps(w.tolist()),method=method,cost=value,regret=float(mass@(actual[ii,idx]-oracle)),quality_cost=qvalue,pipeline_s=runtime,rf32_cost=rf_cost,rf32_quality_cost=rfq,rf32_pipeline_s=rft,mean_mapper_count=float(mass@cnt),multi_mapper_rate=float(mass@(cnt>1)),all_mappers_s=float(mass@t.sum(1))))
                if method=='subset_model':
                    for j,mask in enumerate(MASKS):
                        selections.append(dict(dataset=group,weight_id=wi,subset_id=j+1,mappers='+'.join(np.asarray(ctx.mappers)[mask]),share=float(mass@(idx==j))))
            if wi%25==0:print('EVAL',group,wi,flush=True)
        for obj in ('single','equal','mixed'):
            for method in choices:
                rr=[r for r in rows if r['dataset']==group and r['objective']==obj and r['method']==method]
                avg={k:float(np.mean([r[k] for r in rr])) for k in ['cost','regret','quality_cost','pipeline_s','rf32_cost','rf32_quality_cost','rf32_pipeline_s','mean_mapper_count','multi_mapper_rate','all_mappers_s']}
                def ratio(a,b):return 100*a/b if abs(b)>1e-12 else None
                avg.update(cost_reduction_percent=ratio(avg['rf32_cost']-avg['cost'],avg['rf32_cost']),quality_improvement_percent=ratio(avg['rf32_quality_cost']-avg['quality_cost'],avg['rf32_quality_cost']),runtime_change_percent=ratio(avg['pipeline_s']-avg['rf32_pipeline_s'],avg['rf32_pipeline_s']),runtime_fraction_all_percent=ratio(avg['pipeline_s'],avg['all_mappers_s']))
                summary.append(dict(dataset=group,objective=obj,method=method,**avg))
        print('EVALUATED',group,n,flush=True)
    save_csv(out/'summary.csv',summary);save_csv(out/'weights.csv',rows);save_csv(out/'selections.csv',selections)
    ctx.save(out/'report.json',dict(note='Original core normalization and failure penalties unchanged. Returned mapper retains original score; every other executed mapper adds runtime/original repeat time range. Singletons and oracle exactly match original objective. Failure runtime fallback worker wall; selected failed mapper retains original penalty. No clipping of original normalization floor. Cached repeats, feature/inference overhead excluded. No test tuning; test sets exploratory. Entire circuit SHA excluded within each split/group if any mapper/repeat/backend fails. Same retained cases for all methods. Filter changes evaluation population; old aggregate baseline values need not match. RF32 remains frozen.',model_sha256=sha256(path),rf_sha256=sha256(ctx.path('model')),gate_sha256=sha256(ctx.path('gate_model')),normalization=art['normalization'],filter_audit=FILTER_AUDIT,training_filter_audit=art['filter_audit'],summaries=summary))
    ctx.save(out/'filter_audit.json',dict(training=art['filter_audit'],evaluation=FILTER_AUDIT))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['train','evaluate']);p.add_argument('--model',default='models/subset_complete.joblib');p.add_argument('--output',default='results/subset_complete');p.add_argument('--jobs',type=int,default=8);a=p.parse_args();ctx=load_context()
    with threadpool_limits(limits=a.jobs):
        if a.action=='train':train(ctx,ctx.root/a.model,a.jobs)
        else:evaluate(ctx,ctx.root/a.model,ctx.root/a.output,a.jobs)
