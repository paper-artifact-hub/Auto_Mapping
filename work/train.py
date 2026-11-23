"""Explicit training commands; never overwrite released model files."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from core import new_output, sha256, sample_weights, query, label


def train_rf(ctx, output, jobs):
    cases, raw, cost, _ = ctx.dataset('train')
    vc, vr, truth, _ = ctx.dataset('val')
    assert not ({c['sha256'] for c in cases} & {c['sha256'] for c in vc})
    assert raw.shape[1] == 32
    prob = sample_weights(cases, ctx.cfg['train']['domain_weights'])
    scaler = StandardScaler().fit(np.log1p(raw), sample_weight=prob)
    x = scaler.transform(np.log1p(raw)).astype('float32')
    vx = scaler.transform(np.log1p(vr)).astype('float32')
    cfg = ctx.cfg['train']
    params = {k: cfg[k] for k in ['n_estimators','max_depth','min_samples_leaf','max_features']}
    model = RandomForestRegressor(**params, random_state=cfg['seed'], n_jobs=jobs)
    start = time.perf_counter()
    print(f'TRAIN RF32 seed={cfg["seed"]}: {len(cases)} instances', flush=True)
    model.fit(x, cost.astype('float32').reshape(-1,16), sample_weight=prob*len(cases))
    pred = model.predict(vx).reshape(-1,4,4)
    weights = np.asarray(ctx.weights(validation=True))
    actual = np.einsum('nmk,wk->nwm',truth,weights)
    choice = np.einsum('nmk,wk->nwm',pred,weights).argmin(-1)
    regret = np.take_along_axis(actual,choice[...,None],-1)[...,0]-actual.min(-1)
    per = {d:float(regret[np.array([c['dataset']==d for c in vc])].mean()) for d in cfg['domain_weights']}
    artifact = dict(model=model, scaler=scaler, mappers=ctx.mappers, metrics=ctx.metrics,
                    seed=cfg['seed'], feature_count=32, output_shape=[4,4],
                    feature_transform='log1p_then_standardize', sequence_protocol=ctx.cfg['sequence'])
    joblib.dump(artifact, output, compress=3)
    ctx.save(output.with_suffix('.json'), dict(model_sha256=sha256(output), parameters=params,
             seed=cfg['seed'], training_instances=len(cases), validation_instances=len(vc),
             val_regret=float(np.mean(list(per.values()))), validation_by_domain=per,
             elapsed_s=time.perf_counter()-start))
    print('RF32 SAVED: '+str(output), flush=True)

def train_gate(ctx, output, jobs):
    opt = dict(ctx.cfg['gate'], jobs=jobs)
    art = ctx.artifact(jobs)
    if art['model'].n_features_in_ != 32:
        raise ValueError('Expected RF32')
    model_sha = sha256(ctx.path('model'))
    start=time.perf_counter(); print('LOAD TRAIN',flush=True)
    cases,x,cost,_=ctx.dataset('train');assert x.shape[1]==32
    mass=sample_weights(cases,ctx.cfg['train']['domain_weights'])
    ids=np.array([c['dataset']+'::'+c['circuit_id'] for c in cases]);unique=np.unique(ids)
    pred=np.empty_like(cost);folds=KFold(opt['folds'],shuffle=True,random_state=opt['seed'])
    params=art['model'].get_params(deep=False);params['n_jobs']=opt['jobs']
    for fi,(_,iv) in enumerate(folds.split(unique),1):
        va=np.isin(ids,unique[iv]);tr=~va
        sw=sample_weights([c for c,keep in zip(cases,tr) if keep],ctx.cfg['train']['domain_weights'])
        scaler=StandardScaler().fit(np.log1p(x[tr]),sample_weight=sw)
        rf=RandomForestRegressor(**params)
        print(f'OOF {fi}/{opt["folds"]}: train={tr.sum()}, holdout={va.sum()}',flush=True)
        rf.fit(scaler.transform(np.log1p(x[tr])).astype('float32'),cost[tr].astype('float32').reshape(tr.sum(),16),sample_weight=sw*tr.sum())
        pred[va]=rf.predict(scaler.transform(np.log1p(x[va])).astype('float32')).reshape(-1,4,4)
        del rf
    rng=np.random.default_rng(opt['seed'])
    weights=np.vstack([np.eye(4),np.full((1,4),.25),rng.dirichlet(np.ones(4),opt['training_weights']-5)])
    xx=[];yy=[]
    for w in weights:
        f,a,b,_=query(x,pred,w)
        xx.append(f);yy.append(label(cost,a,b,w))
    xx=np.concatenate(xx);yy=np.concatenate(yy)
    sw=np.tile(mass,len(weights));sw*=len(sw)/sw.sum()
    # Same model family, capacity and log1p target transform as the previous gate.
    model=HistGradientBoostingRegressor(max_iter=opt['iterations'],max_leaf_nodes=opt['leaves'],min_samples_leaf=opt['min_leaf'],learning_rate=.05,l2_regularization=1,early_stopping=False,random_state=opt['seed'])
    print(f'FIT ALIGNED: rows={len(xx)}, inputs={xx.shape[1]}',flush=True)
    model.fit(xx,np.log1p(yy),sample_weight=sw)
    elapsed=time.perf_counter()-start
    path=output
    joblib.dump({'model':model,'config':opt,'rf_sha256':model_sha,'input':'log1p32+weights4+RF16+top1/top2 onehot8','target':'max(0, original_weighted_cost_top1-original_weighted_cost_top2)','target_transform':'log1p','training_s':elapsed},path,compress=3)

    ctx.save(output.with_suffix('.json'), dict(config=opt, rf_sha256=model_sha,
             gate_sha256=sha256(output), training_s=elapsed))
    print('GATE25 SAVED: '+str(output), flush=True)


def main(ctx, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['rf', 'gate'])
    parser.add_argument('--output', required=True, help='New .joblib path, relative to project root')
    parser.add_argument('--rf-model', help='RF32 used for gate training (default: released RF32)')
    parser.add_argument('--jobs', type=int, default=ctx.cfg['gate']['jobs'])
    args = parser.parse_args(argv)
    output = new_output(ctx.root / args.output)
    if output.with_suffix('.json').exists():
        raise FileExistsError(output.with_suffix('.json'))
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.rf_model:
        ctx.cfg['paths']['model'] = args.rf_model
    with threadpool_limits(limits=args.jobs):
        if args.model == 'rf':
            train_rf(ctx, output, args.jobs)
        else:
            train_gate(ctx, output, args.jobs)
