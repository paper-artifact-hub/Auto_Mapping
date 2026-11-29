"""Frozen selectors + train-only range regression; cache-only deployment assessment."""
import argparse,sys,json,time,platform,csv
from pathlib import Path
import numpy as np,joblib,sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--jobs',type=int,default=8);a=p.parse_args()
ROOT=Path(a.root).resolve();OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work'))
from core import load_context,sample_weights,sha256,save_csv
import subset_complete as sub
ctx=load_context(ROOT/'configs/project.json');floor=ctx.cfg['cache']['normalization_floor']
ctx.cfg['data']['addon']['validation_prefix']=10**12
MODEL=ROOT/'models/subset_complete.joblib';RF=ctx.path('model')
source_files=[MODEL,RF,ROOT/'work/core.py',ROOT/'work/subset_complete.py',ROOT/'configs/project.json',Path(__file__).resolve()]
provenance={str(f):sha256(f) for f in source_files}

def raw_data(cases):
    raw=[]
    with ctx.database() as db:
        for c in cases:
            d=ctx.record(db,c)
            raw.append([[d['results'][f'{m}/{r}']['metrics'] for m in ctx.mappers] for r in range(ctx.repeats(c))])
    return np.asarray(raw,dtype=float)

def predict_ranges(models,x):
    xx=np.log1p(x).astype('float32')
    return np.maximum(np.expm1(np.column_stack([m.predict(xx) for m in models])),floor)

def retain(observed,ranges,w):
    """Deployment interface: only executed mapper -> raw three quality metrics."""
    names=list(observed)
    scores=np.array([observed[n] for n in names])/ranges
    return names[int((scores@w[:3]).argmin())]

def ci_cluster(cases,values):
    ids=np.array([c['sha256'] for c in cases]);keys=np.unique(ids)
    totals=np.array([values[ids==k].sum() for k in keys]);counts=np.array([(ids==k).sum() for k in keys])
    rng=np.random.default_rng(20261128);boots=[]
    for _ in range(2000):
        pick=rng.integers(len(keys),size=len(keys));boots.append(totals[pick].sum()/counts[pick].sum())
    return np.quantile(boots,[.025,.975]).tolist()

with threadpool_limits(limits=a.jobs):
    start=time.perf_counter();train,x,z,t,extra=sub.data(ctx,'train');raw=raw_data(train)
    y=np.maximum(np.ptp(raw[:,:,:,:3],axis=2),floor).mean(1)
    mass=sample_weights(train,ctx.cfg['train']['domain_weights']);mass*=len(train)/mass.sum()
    models=[];fit_start=time.perf_counter()
    for j in range(3):
        m=HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=31,min_samples_leaf=50,learning_rate=.05,l2_regularization=1,early_stopping=False,random_state=20261128)
        m.fit(np.log1p(x).astype('float32'),np.log1p(y[:,j]),sample_weight=mass);models.append(m)
        print('FIT RANGE',j,'elapsed',time.perf_counter()-fit_start,flush=True)
    fit_s=time.perf_counter()-fit_start
    train_sha=set(c['sha256'] for c in train)
    art=dict(models=models,metrics=ctx.metrics[:3],mappers=ctx.mappers,input='log1p(existing 32 pre-mapping features)',target='log1p(max over four mappers - min over four mappers), training repeat only',floor=floor,training_circuit_sha256=sorted(train_sha),training_instances=len(train),fit_s=fit_s,seed=20261128,hyperparameter_selection='single preset; no validation or test tuning')
    joblib.dump(art,OUT/'range_model.joblib',compress=3)
    subset=joblib.load(MODEL);rf=ctx.artifact(a.jobs)
    assert train_sha==set(subset['training_circuit_sha256'])
    rows=[];summary=[];errors=[];cluster=[];repeat_rows=[];checks=0;baseline_max_error=0.;saved={}
    with (ROOT/'results/subset_complete/weights.csv').open() as f:
        old={(r['dataset'],int(r['weight_id']),r['method']):float(r['cost']) for r in csv.DictReader(f)}
    for group in ['val','synthetic','qasm','transfer']:
        cases,x,z,t,extra=sub.data(ctx,group);raw=raw_data(cases);n=len(cases);ii=np.arange(n)
        assert not (train_sha & set(c['sha256'] for c in cases))
        ranges=predict_ranges(models,x);actual_ranges=np.maximum(np.ptp(raw[:,:,:,:3],axis=2),floor)
        assert np.isfinite(ranges).all() and (ranges>0).all()
        mean_raw=raw[:,:,:,:3].mean(1);pred=ctx.predict(rf,x)
        rmass=sample_weights(cases,ctx.cfg['train']['domain_weights']) if group=='val' else np.ones(n)/n
        for j in range(3):
            target=actual_ranges[:,:,j].mean(1);pos=target>floor
            logerr=np.log1p(ranges[:,j])-np.log1p(target)
            factor=np.exp(np.abs(np.log(ranges[pos,j]/target[pos])))
            errors.append(dict(dataset=group,metric=ctx.metrics[j],instances=n,zero_range_instances=int((~pos).sum()),log1p_rmse=float(np.sqrt(np.mean(logerr**2))),median_absolute_error=float(np.median(np.abs(ranges[:,j]-target))),median_multiplicative_error_positive=float(np.median(factor)),p90_multiplicative_error_positive=float(np.quantile(factor,.9))))
        # Cache original-repeat normalization for a deployment-per-execution sensitivity check.
        rmin=raw.min(2,keepdims=True);rrange=np.maximum(raw.max(2,keepdims=True)-rmin,floor);rz=(raw-rmin)/rrange
        assert np.allclose(rz.mean(1),z,rtol=0,atol=1e-12)
        accum={};save_rows=[]
        for wi,w in enumerate(ctx.weights(validation=group=='val')):
            obj='single' if wi<4 else 'equal' if wi==4 else 'mixed'
            est=np.column_stack([np.maximum(np.expm1(m.predict(sub.features(x,w))),0) for m in subset['models']]);idx=sub.choose(est);mask=sub.MASKS[idx]
            actual,quality,seconds=sub.costs(z,t,w,extra);oracle=(z@w).min(1)
            scores=(mean_raw/ranges[:,None,:])@w[:3]
            chosen=np.where(mask,scores,np.inf).argmin(1)
            true_chosen=np.where(mask,z[:,:,:3]@w[:3],np.inf).argmin(1)
            runtime=w[3]*(extra*mask).sum(1)+w[3]*(z[:,0,3]-extra[:,0])
            deploy=z[ii,chosen,:3]@w[:3]+runtime
            original=actual[ii,idx]
            assert np.allclose(original,z[ii,true_chosen,:3]@w[:3]+runtime,rtol=1e-10,atol=1e-10)
            assert np.all(deploy-original>=-1e-10)
            rfi=(pred@w).argmin(1);rfvalue=(z@w)[ii,rfi];sabre=(z@w)[:,ctx.mappers.index('sabre')]
            baseline_max_error=max(baseline_max_error,abs(float(rmass@original)-old[group,wi,'subset_model']),abs(float(rmass@rfvalue)-old[group,wi,'rf32']))
            assert baseline_max_error<1e-9
            cnt=mask.sum(1);changed=chosen!=true_chosen;loss=deploy-original
            values={'singlemapper':rfvalue,'multimapper_true_range':original,'multimapper_predicted_range':deploy,'sabre':sabre,'oracle':oracle}
            for method,v in values.items():
                rows.append(dict(dataset=group,objective=obj,weight_id=wi,weights=json.dumps(w.tolist()),method=method,cost=float(rmass@v),regret=float(rmass@(v-oracle))))
            diag=dict(dataset=group,objective=obj,weight_id=wi,mean_mapper_count=float(rmass@cnt),multi_mapper_rate=float(rmass@(cnt>1)),output_change_rate=float(rmass@changed),harmful_change_rate=float(rmass@(loss>1e-10)),added_regret=float(rmass@loss),pipeline_s=float(rmass@seconds[ii,idx]))
            save_rows.append(diag)
            if obj in ['equal','mixed']:
                accum.setdefault(obj,[]).append(np.column_stack([rfvalue,original,deploy,sabre,oracle,loss,changed,cnt>1,loss>1e-10]))
            # Only selected records are supplied to the actual deployment function.
            if wi in [0,1,2,3,4,5,10]:
                for i in range(n):
                    observed={ctx.mappers[j]:mean_raw[i,j] for j in np.flatnonzero(mask[i])}
                    assert retain(observed,ranges[i],w)==ctx.mappers[chosen[i]]
                    checks+=1
            # Single-execution selector: choose output independently for each cached repeat.
            rscore=(raw[:,:,:,:3]/ranges[:,None,None,:])@w[:3]
            rchosen=np.where(mask[:,None,:],rscore,np.inf).argmin(2)
            rtrue=np.where(mask[:,None,:],rz[:,:,:,:3]@w[:3],np.inf).argmin(2)
            rt=w[3]*((raw[:,:,:,3]*mask[:,None,:]).sum(2)-rmin[:,:,0,3])/rrange[:,:,0,3]
            repii=np.arange(raw.shape[1])[None,:]
            rd=(rz[ii[:,None],repii,rchosen,:3]@w[:3]+rt).mean(1)
            ro=(rz[ii[:,None],repii,rtrue,:3]@w[:3]+rt).mean(1)
            repeat_rows.append(dict(dataset=group,objective=obj,weight_id=wi,true_range_cost=float(rmass@ro),predicted_range_cost=float(rmass@rd),added_regret=float(rmass@(rd-ro)),singlemapper_cost=float(rmass@rfvalue)))
            if wi%25==0: print('EVAL',group,wi,flush=True)
        for obj in ['single','equal','mixed']:
            ds=[r for r in save_rows if r['objective']==obj]
            for method in values:
                rs=[r for r in rows if r['dataset']==group and r['objective']==obj and r['method']==method]
                summary.append(dict(dataset=group,objective=obj,method=method,cost=float(np.mean([r['cost'] for r in rs])),regret=float(np.mean([r['regret'] for r in rs])),**{k:float(np.mean([r[k] for r in ds])) for k in ['mean_mapper_count','multi_mapper_rate','output_change_rate','harmful_change_rate','added_regret','pipeline_s']}))
        save_csv(OUT/f'{group}_selection.csv',save_rows)
        for obj,arrs in accum.items():
            arr=np.mean(arrs,axis=0);saved[group+'_'+obj]=arr
            if group!='val':
                for label,v in [('predicted_minus_true',arr[:,2]-arr[:,1]),('predicted_minus_single',arr[:,2]-arr[:,0])]:
                    ci=ci_cluster(cases,v);cluster.append(dict(dataset=group,objective=obj,contrast=label,mean=float(v.mean()),ci95_low=ci[0],ci95_high=ci[1],circuit_clusters=len(set(c['sha256'] for c in cases))))
        saved[group+'_circuit_sha256']=np.array([c['sha256'] for c in cases]);saved[group+'_instance_id']=np.array([c['instance_id'] for c in cases]);saved[group+'_ranges']=ranges;saved[group+'_true_ranges']=actual_ranges
        print('DONE',group,n,flush=True)
    # Warm one-instance inference on precomputed features, one CPU thread.
    with threadpool_limits(limits=1):
        timing=[]
        for i in range(250):
            j=i%len(x);st=time.perf_counter();predict_ranges(models,x[j:j+1]);dt=time.perf_counter()-st
            if i>=50:timing.append(dt)
    save_csv(OUT/'per_weight.csv',rows);save_csv(OUT/'summary.csv',summary);save_csv(OUT/'range_errors.csv',errors);save_csv(OUT/'cluster_ci.csv',cluster);save_csv(OUT/'per_repeat.csv',repeat_rows)
    np.savez_compressed(OUT/'case_results.npz',**saved)
    assert all(sha256(f)==provenance[str(f)] for f in source_files)
    report=dict(status='complete',note='Original selectors frozen; actual original per-instance normalization used only for scoring. Primary comparison preserves original mean-over-repeats output selection; deployed selector uses only selected mapper raw metrics averaged over repeats and predicted ranges. Independent per-repeat deployment sensitivity also reported. Cache-only, no mapper reruns. Existing previously inspected test sets, no test tuning. Warm auxiliary inference excluded from historical J and pipeline time.',training_instances=len(train),training_circuits=len(train_sha),fit_s=fit_s,model_bytes=(OUT/'range_model.joblib').stat().st_size,inference_median_ms=float(np.median(timing)*1000),inference_p95_ms=float(np.quantile(timing,.95)*1000),inference_note='three regressors together; precomputed features; one CPU thread; 50 warmup + 200 timed calls',baseline_max_absolute_error=baseline_max_error,selected_only_interface_checks=checks,filter_audit=sub.FILTER_AUDIT,provenance=provenance,python=platform.python_version(),sklearn=sklearn.__version__,elapsed_s=time.perf_counter()-start)
    ctx.save(OUT/'report.json',report)
    print('COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ['filter_audit','provenance']},ensure_ascii=False),flush=True)
