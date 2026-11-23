#!/usr/bin/env python3
"""AutoMapping: data, cache, features, train, evaluate, predict, benchmark, check, submit."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from core import load_context


def check(ctx,argv):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    import hashlib
    from collections import Counter
    catalog=ctx.catalog();seen={};ids=set()
    for c in catalog:
        if c['circuit_id'] in ids:raise ValueError('重复 ID：'+c['circuit_id'])
        ids.add(c['circuit_id']);path=ctx.circuit_path(c)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=c['sha256']:raise ValueError('哈希不匹配：'+str(path))
        if c['sha256'] in seen and seen[c['sha256']]!=c['split']:raise ValueError('跨划分重复电路')
        seen[c['sha256']]=c['split']
    cache=ctx.module('cache');cache.configure(ctx);cache.audit()
    import numpy as np
    cases=ctx.cases();counts={g:len(ctx.cases(g)) for g in ['train','val','synthetic','qasm','transfer']}
    with ctx.database() as db:
        integrity=db.execute('PRAGMA integrity_check').fetchone()[0]
        if integrity!='ok':raise ValueError(integrity)
        for c in cases:
            d=ctx.record(db,c);ctx.normalized(c,d)
            x=np.asarray(d['features'])
            if x.shape!=(ctx.cfg['cache']['expected_feature_count'],) or not np.isfinite(x).all():raise ValueError('特征错误：'+c['instance_id'])
        feature=np.asarray([ctx.record(db,cases[0])['features']],dtype=float)
    artifact=ctx.artifact(1)
    prediction=ctx.predict(artifact,feature)
    if not np.isfinite(prediction).all():raise ValueError('模型预测非法')
    result={'circuits':len(catalog),'datasets':dict(Counter(c['dataset'] for c in catalog)),'instances':len(cases),'groups':counts,'sqlite_integrity':integrity,'all_circuit_hashes_verified':True,'all_cache_records_verified':True,'rf_seed':artifact['seed'],'model_sha256':hashlib.sha256(ctx.path('model').read_bytes()).hexdigest()}
    ctx.save(ctx.path('check'),result)
    print(json.dumps(result,indent=2),flush=True);print('CHECK COMPLETE',flush=True)

def benchmark(ctx,argv):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    import time, platform
    import numpy as np
    from threadpoolctl import threadpool_limits
    cfg=ctx.cfg['timing'];cases=ctx.cases('synthetic');rng=np.random.default_rng(cfg['seed'])
    selected=rng.choice(len(cases),size=min(cfg['instances'],len(cases)),replace=False)
    with ctx.database() as db:
        features=np.asarray([ctx.record(db,cases[i])['features'] for i in selected],dtype=np.float64)
    weights=rng.dirichlet(np.ones(len(ctx.metrics)),len(selected))
    ctx.save(ctx.path('queries'),{'instance_ids':[cases[i]['instance_id'] for i in selected],'weights':weights.tolist()})
    start=time.perf_counter();artifact=ctx.artifact(cfg['n_jobs']);load_ms=(time.perf_counter()-start)*1000
    def select(x,w):
        return int((ctx.predict(artifact,x[None,:])[0] @ (w/w.sum())).argmin())
    samples=[]
    with threadpool_limits(limits=1):
        for i in range(cfg['warmup']):
            j=i%len(features);select(features[j],weights[j])
        for _ in range(cfg['repeats']):
            for i in rng.permutation(len(features)):
                start=time.perf_counter_ns();select(features[i],weights[i]);samples.append((time.perf_counter_ns()-start)/1e6)
    result={'method':'rf','seed':artifact['seed'],'single_query_median_ms':float(np.median(samples)),'single_query_p95_ms':float(np.percentile(samples,95)),'artifact_load_and_init_ms':load_ms,'artifact_bytes':ctx.path('model').stat().st_size,'queries':len(samples)}
    ctx.save(ctx.path('timing'),{'node':platform.node(),'cpu':platform.processor(),'threads':1,'scope':'Preprocessing, weight normalization, RF prediction and selection. Excludes QASM parsing, feature extraction and mapping.','load_note':'Filesystem cache not controlled; not a cold-start benchmark.','results':[result]})
    print(result,flush=True);print('TIMING COMPLETE',flush=True)

def submit(ctx,argv):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    import shlex, subprocess
    cfg=dict(ctx.cfg['resources']['slurm']);shards=ctx.cfg['cache']['shards']
    local=ctx.config_file.parent/'slurm.local.json'
    if local.exists(): cfg.update(json.loads(local.read_text()))
    log=ctx.path('logs');log.mkdir(parents=True,exist_ok=True)
    prefix=[sys.executable,str(ctx.path('entry')),'cache','--config',str(ctx.config_file)]
    def command(action,extra=()):return shlex.join(prefix+['--action',action]+list(extra))
    def submit(name,body,time,dependency=None,array=None):
        args=['sbatch','--parsable','--job-name=am-'+name,'--chdir='+str(ctx.root),'--cpus-per-task='+str(cfg['cpus']),'--mem='+cfg['memory'],'--time='+time,'--output='+str(log/(name+'-%A_%a.out'))]
        if cfg.get('partition'):args+=['--partition='+cfg['partition']]
        if dependency:args+=['--dependency='+dependency]
        if array:args+=['--array='+array]
        args+=['--wrap',body]
        jid=subprocess.check_output(args,text=True).strip().split(';')[0]
        print(name,jid,flush=True);return jid
    prep=submit('prepare',command('prepare')+' && '+command('smoke'),cfg['prepare_time'])
    body=command('run',['--shards',str(shards)])+' --shard "$SLURM_ARRAY_TASK_ID"'
    run=submit('cache',body,cfg['time'],'afterok:'+prep,f'0-{shards-1}%{cfg["concurrent"]}')
    submit('audit',command('audit'),cfg['audit_time'],'afterany:'+run)
    print('提交完成；可断开连接。日志目录：'+str(log),flush=True)


def predict(ctx, argv):
    parser = argparse.ArgumentParser(description='Recommend RF32 top two from a cached 32-feature instance.')
    parser.add_argument('--instance', required=True)
    parser.add_argument('--weights', nargs=4, type=float, required=True)
    args = parser.parse_args(argv)
    import numpy as np
    w = np.asarray(args.weights)
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        parser.error('Weights must be finite, nonnegative and have a positive sum')
    w = w / w.sum()
    case = next((c for c in ctx.cases() if c['instance_id'] == args.instance), None)
    if case is None:
        parser.error('Instance not found')
    with ctx.database() as db:
        x = np.asarray([ctx.record(db,case)['features']], dtype=float)
    cost = ctx.predict(ctx.artifact(1),x)[0] @ w
    order = np.argsort(cost,kind='stable')
    print(json.dumps(dict(first=ctx.mappers[order[0]], second=ctx.mappers[order[1]],
                         predicted_cost=dict(zip(ctx.mappers,cost.tolist()))),indent=2))


def main():
    commands = ['data','cache','features','train','evaluate','predict','benchmark','check','submit']
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('command', choices=commands)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1]/'configs/project.json'))
    if len(sys.argv) == 1 or sys.argv[1] in ('-h','--help'):
        parser.print_help()
        print('Use: python work/run.py COMMAND --help')
        return
    args, rest = parser.parse_known_args()
    mutable = args.command in ('data','cache','features')
    ctx = load_context(args.config, raw=mutable, writable=mutable)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(ctx.cfg['resources']['threads'])
    os.environ['RAYON_NUM_THREADS'] = str(ctx.cfg['resources']['rayon_threads'])
    os.environ['QISKIT_NUM_PROCS'] = str(ctx.cfg['resources']['threads'])
    if args.command in ('data','cache','features','train','evaluate'):
        importlib.import_module(args.command).main(ctx,rest)
    else:
        {'predict':predict,'benchmark':benchmark,'check':check,'submit':submit}[args.command](ctx,rest)


if __name__ == '__main__':
    main()
