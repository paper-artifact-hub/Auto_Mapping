"""Compute the four calibration-path and four sequence features without mapper runs."""
import argparse
import hashlib
import json
import math
import os
import sqlite3
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from core import load_context

PATH_STATE = {}
SEQ_STATE = {}

def routes(snapshot, options):
    import numpy as np
    n = snapshot['n']; adj = [[] for _ in range(n)]
    native = snapshot['native_2q_gate']; costs = {}; times = {}
    for a,b in snapshot['edges']:
        adj[a].append(b); adj[b].append(a)
        key = ','.join(map(str,sorted((a,b))))
        error = snapshot['twoq_error'][key]
        costs[tuple(sorted((a,b)))] = -math.log(max(1-error,options['error_floor']))
        durations = [snapshot['gate_durations_s'].get(f'{native}:{x},{y}') for x,y in [(a,b),(b,a)]]
        durations = [d for d in durations if d is not None]
        if not durations or any(not math.isfinite(d) or d<0 for d in durations):
            raise ValueError(f'Missing/invalid native duration: {snapshot["name"]} {key}')
        times[tuple(sorted((a,b)))] = sum(durations)/len(durations)*options['duration_scale']
    for row in adj:row.sort()
    error_matrix=np.zeros((n,n));time_matrix=np.zeros((n,n))
    # Fixed canonical direction: route from lower physical index to higher index.
    # BFS with sorted neighbors selects one deterministic shortest path, without using errors to choose it.
    for source in range(n):
        parents={source:None}; queue=deque([source])
        while queue:
            a=queue.popleft()
            for b in adj[a]:
                if b not in parents:parents[b]=a;queue.append(b)
        if len(parents)!=n:raise ValueError('Disconnected backend')
        for target in range(source+1,n):
            cur=target; loss=duration=0.
            while cur!=source:
                prev=parents[cur];edge=tuple(sorted((cur,prev)))
                loss+=costs[edge];duration+=times[edge];cur=prev
            error_matrix[source,target]=error_matrix[target,source]=loss
            time_matrix[source,target]=time_matrix[target,source]=duration
    physical=sorted(range(n),key=lambda x:(-len(adj[x]),x))
    return physical,error_matrix,time_matrix

def path_initialize(root,config_file,cfg,backends):
    ctx=load_context(config_file, raw=True)
    module=ctx.module('cache');module.configure(ctx)
    PATH_STATE.update(ctx=ctx,parser=module.load_circuit,backends=backends)

def path_compute(item):
    import numpy as np
    circuit,needed=item;ctx=PATH_STATE['ctx'];path=ctx.circuit_path(circuit)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=circuit['sha256']:raise ValueError('Circuit hash changed: '+str(path))
    start=time.perf_counter();q=PATH_STATE['parser'](path);parse_s=time.perf_counter()-start
    start=time.perf_counter();weighted={};wd=np.zeros(q.num_qubits)
    for ins in q.data:
        if len(ins.qubits)!=2 or ins.operation.name=='barrier':continue
        a,b=sorted(q.find_bit(x).index for x in ins.qubits)
        weighted[a,b]=weighted.get((a,b),0)+1;wd[a]+=1;wd[b]+=1
    logical=sorted(range(q.num_qubits),key=lambda i:(-wd[i],i))
    shared_s=time.perf_counter()-start;out=[]
    for name,signature in needed:
        start=time.perf_counter();physical,errors,durations=PATH_STATE['backends'][name]
        placement=dict(zip(logical,physical));values=[];weights=[];lengths=[]
        for (a,b),count in weighted.items():
            x,y=placement[a],placement[b]
            values.append(errors[x,y]);lengths.append(durations[x,y]);weights.append(count)
        if not weights:features=[0.,0.,0.,0.]
        else:
            values=np.asarray(values);weights=np.asarray(weights,dtype=float);weights/=weights.sum()
            mean=float(values@weights);std=float(np.sqrt(((values-mean)**2)@weights))
            order=np.argsort(values,kind='stable');idx=min(np.searchsorted(np.cumsum(weights[order]),ctx.cfg['features']['quantile']),len(order)-1)
            features=[mean,std,float(values[order[idx]]),float(np.asarray(lengths)@weights)]
        if not np.isfinite(features).all() or min(features)<0:raise ValueError('Invalid features')
        out.append((circuit['circuit_id']+'__'+name,signature,json.dumps(features),parse_s,shared_s+time.perf_counter()-start))
    return out

def extract_path(ctx, workers=None, limit=None):
    config_file=ctx.config_file;cfg=ctx.cfg;root=ctx.root
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        import os
        os.environ[key]='1'
    snapshots={b:json.loads((root/path).read_text()) for b,path in cfg['paths']['snapshots'].items()}
    tables={b:routes(s,cfg['features']) for b,s in snapshots.items()}
    db=sqlite3.connect(root/cfg['paths']['database'],timeout=120)
    db.execute('CREATE TABLE IF NOT EXISTS extra (id TEXT PRIMARY KEY, signature TEXT NOT NULL, features TEXT NOT NULL, parse_s REAL, feature_s REAL)');db.commit()
    catalog={c['circuit_id']:c for c in json.loads((root/cfg['paths']['circuits']).read_text())}
    existing=dict(db.execute('SELECT id,signature FROM extra'));jobs={};expected={}
    protocol={'features':{k:v for k,v in cfg['features'].items() if k!='jobs'},'basis':cfg['cache']['basis'],'parse_seed':cfg['cache']['parse_seed'],'code':cfg['feature_cache_version']['path_code_sha256'],'parser':hashlib.sha256((root/cfg['scripts']['cache']).read_bytes()).hexdigest()}
    stamps={b:hashlib.sha256(json.dumps({'snapshot':snap,'protocol':protocol},sort_keys=True).encode()).hexdigest() for b,snap in snapshots.items()}
    for (info,) in db.execute('SELECT info FROM cases ORDER BY position'):
        c=json.loads(info);circ=catalog[c['circuit_id']]
        payload={'sha256':circ['sha256'],'protocol':stamps[c['backend']]}
        signature=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest();expected[c['instance_id']]=signature
        if existing.get(c['instance_id'])==signature:continue
        jobs.setdefault(c['circuit_id'],(circ,[]))[1].append((c['backend'],signature))
    work=list(jobs.values());total=len(work)
    if limit is not None:work=work[:limit]
    print(f'Need {total} circuits; this run {len(work)}; existing extra rows {len(existing)}',flush=True)
    count=0;start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers or cfg['features']['jobs'],initializer=path_initialize,initargs=(str(root),str(config_file),cfg,tables)) as pool:
        for rows in pool.map(path_compute,work,chunksize=1):
            with db:db.executemany('INSERT OR REPLACE INTO extra VALUES (?,?,?,?,?)',rows)
            count+=1
            if count%100==0 or count==len(work):print(f'FEATURES {count}/{len(work)} circuits; elapsed={time.perf_counter()-start:.1f}s',flush=True)
    actual=dict(db.execute('SELECT id,signature FROM extra'));complete=sum(actual.get(i)==s for i,s in expected.items());db.close()
    report={'instances':len(expected),'complete':complete,'missing':len(expected)-complete,'added_features':4,'feature_names':cfg['features']['names'],'protocol':cfg['features'],'elapsed_s':time.perf_counter()-start}
    output=root/cfg['paths']['feature_report'];output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    print('FEATURES COMPLETE' if complete==len(expected) else 'FEATURES PARTIAL',flush=True)

def topology(snapshot):
    import numpy as np
    n=snapshot['n'];adj=[set() for _ in range(n)]
    for a,b in snapshot['edges']:adj[a].add(b);adj[b].add(a)
    distance=np.full((n,n),np.inf)
    for start in range(n):
        distance[start,start]=0;queue=deque([start])
        while queue:
            u=queue.popleft()
            for v in adj[u]:
                if np.isinf(distance[start,v]):distance[start,v]=distance[start,u]+1;queue.append(v)
    if not np.isfinite(distance).all():raise ValueError('Disconnected backend')
    physical=sorted(range(n),key=lambda i:(-len(adj[i]),i))
    return physical,distance

def sequence_features(pairs,n,physical,distance,windows):
    import numpy as np
    pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
    if len(pairs)==0:return [0.,0.,0.,0.]
    pairs=np.sort(pairs,axis=1)
    if len(pairs)>1:
        shared=np.any(pairs[:-1,:,None]==pairs[1:,None,:],axis=(1,2)).mean()
        repeated=np.all(pairs[:-1]==pairs[1:],axis=1).mean()
    else:shared=repeated=0.
    wd=np.bincount(pairs.ravel(),minlength=n)
    logical=sorted(range(n),key=lambda i:(-wd[i],i))
    if n>len(physical):raise ValueError('Circuit too large for backend')
    placement=np.empty(n,dtype=int)
    for a,b in zip(logical,physical):placement[a]=b
    chunks=np.array_split(pairs,min(windows,len(pairs)))
    sets=[set(map(tuple,c.tolist())) for c in chunks]
    changes=[1-len(a&b)/len(a|b) for a,b in zip(sets[:-1],sets[1:])]
    means=[distance[placement[c[:,0]],placement[c[:,1]]].mean() for c in chunks]
    return [float(shared),float(repeated),float(np.mean(changes)) if changes else 0.,float(np.std(means))]

def seq_initialize(config,tables):
    ctx=load_context(config, raw=True);module=ctx.module('cache');module.configure(ctx)
    SEQ_STATE.update(ctx=ctx,parser=module.load_circuit,tables=tables)

def seq_compute(item):
    circuit,needed=item;ctx=SEQ_STATE['ctx'];p=ctx.circuit_path(circuit)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=circuit['sha256']:raise ValueError('Circuit hash mismatch: '+str(p))
    start=time.perf_counter();q=SEQ_STATE['parser'](p);parse_s=time.perf_counter()-start
    start=time.perf_counter()
    pairs=[tuple(q.find_bit(b).index for b in ins.qubits) for ins in q.data
           if len(ins.qubits)==2 and ins.operation.name!='barrier']
    shared_s=time.perf_counter()-start;rows=[]
    for backend,signature in needed:
        start=time.perf_counter();physical,distance=SEQ_STATE['tables'][backend]
        f=sequence_features(pairs,q.num_qubits,physical,distance,ctx.cfg['sequence']['windows'])
        rows.append((circuit['circuit_id']+'__'+backend,signature,json.dumps(f),parse_s,shared_s+time.perf_counter()-start))
    return rows

def signatures(ctx):
    snapshots={b:json.loads(ctx.path('snapshots',b).read_text()) for b in ctx.cfg['paths']['snapshots']}
    protocol={'windows':ctx.cfg['sequence']['windows'],'names':ctx.cfg['sequence']['names'],
        'code':ctx.cfg['feature_cache_version']['sequence_code_sha256'],
        'parser':hashlib.sha256((ctx.root/ctx.cfg['scripts']['cache']).read_bytes()).hexdigest(),
        'basis':ctx.cfg['cache']['basis'],'parse_seed':ctx.cfg['cache']['parse_seed']}
    stamps={b:hashlib.sha256(json.dumps([s,protocol],sort_keys=True).encode()).hexdigest() for b,s in snapshots.items()}
    expected={c['instance_id']:hashlib.sha256((c['sha256']+stamps[c['backend']]).encode()).hexdigest() for c in ctx.cases()}
    return snapshots,expected

def extract_sequence(ctx, workers=None):
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
    snapshots,expected=signatures(ctx);tables={b:topology(s) for b,s in snapshots.items()}
    db=sqlite3.connect(ctx.path('database'),timeout=120)
    db.execute('CREATE TABLE IF NOT EXISTS sequence (id TEXT PRIMARY KEY, signature TEXT NOT NULL, features TEXT NOT NULL, parse_s REAL, feature_s REAL)');db.commit()
    existing=dict(db.execute('SELECT id,signature FROM sequence'));jobs={}
    for c in ctx.cases():
        signature=expected[c['instance_id']]
        if existing.get(c['instance_id'])!=signature:jobs.setdefault(c['circuit_id'],(c,[]))[1].append((c['backend'],signature))
    print(f'Extract {len(jobs)} circuits; no mapper calls',flush=True);start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers or ctx.cfg['sequence']['jobs'],initializer=seq_initialize,initargs=(str(ctx.config_file),tables)) as pool:
        for i,rows in enumerate(pool.map(seq_compute,jobs.values(),chunksize=1),1):
            with db:db.executemany('INSERT OR REPLACE INTO sequence VALUES (?,?,?,?,?)',rows)
            if i%200==0 or i==len(jobs):print(f'FEATURES {i}/{len(jobs)}',flush=True)
    actual=dict(db.execute('SELECT id,signature FROM sequence'));db.close()
    missing=sum(actual.get(k)!=v for k,v in expected.items())
    ctx.save(ctx.path('sequence_features'),{'instances':len(expected),'missing':missing,'protocol':ctx.cfg['sequence'],'elapsed_s':time.perf_counter()-start})
    if missing:raise ValueError(f'Missing sequence rows: {missing}')
    print('SEQUENCE FEATURES COMPLETE',flush=True)


def main(ctx, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['all', 'path', 'sequence'], default='all')
    parser.add_argument('--jobs', type=int)
    parser.add_argument('--limit', type=int, help='Path-feature smoke test only; use --kind path')
    args = parser.parse_args(argv)
    if args.limit is not None and args.kind != 'path':
        parser.error('--limit requires --kind path')
    if args.kind in ('all', 'path'):
        extract_path(ctx, workers=args.jobs, limit=args.limit)
    if args.kind in ('all', 'sequence'):
        extract_sequence(ctx, workers=args.jobs)
