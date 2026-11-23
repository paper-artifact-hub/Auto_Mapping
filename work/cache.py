"""统一缓存生成器：准备、分片执行、审计；四种 mapper 的原始编译流程保持不变。"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

CTX = None
CFG = None
_BACKEND_CACHE = {}


def configure(ctx):
    global CTX, CFG
    CTX, CFG = ctx, ctx.cfg['cache']
    _BACKEND_CACHE.clear()


def atomic(path, data):
    CTX.save(Path(path), data)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_circuit(path):
    from qiskit import qasm2, transpile
    q = qasm2.load(str(path), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    q.remove_final_measurements(inplace=True)
    forbidden = {'measure','reset','if_else','while_loop','for_loop','switch_case'}
    if any(i.operation.name in forbidden or getattr(i.operation, 'condition', None) is not None for i in q.data):
        raise ValueError('Only static circuits with optional final measurements are in scope')
    if not CFG['min_qubits'] <= q.num_qubits <= CFG['max_qubits']: raise ValueError('Width outside configured scope')
    return transpile(q, basis_gates=CFG['basis'], optimization_level=0, seed_transpiler=CFG['parse_seed'])

def instantiate_backend(name):
    from qiskit_ibm_runtime import fake_provider
    return getattr(fake_provider, CTX.cfg['backends'][name]['class'])()

def snapshot_backend(name, backend):
    from importlib.metadata import version
    native = CTX.cfg['backends'][name]['native']
    errors = {}; durations = {}; paired = {}
    for operation in ['id','rz','sx','x',native]:
        if operation not in backend.target: continue
        for ids, info in backend.target[operation].items():
            if ids is None: continue
            key = operation + ':' + ','.join(map(str,ids))
            if info is None or info.error is None:
                raise RuntimeError(f'Missing calibrated error: {name}/{key}; no synthetic fallback allowed')
            error = float(info.error)
            if not 0 <= error <= 1: raise ValueError(f'Invalid error {name}/{key}: {error}')
            errors[key] = error
            durations[key] = None if info.duration is None else float(info.duration)
            if len(ids)==2:
                edge = ','.join(map(str,sorted(ids)))
                paired.setdefault(edge,[]).append(error)
    edges = sorted({tuple(sorted(e)) for e in backend.coupling_map.get_edges()})
    snapshot = {'name':name,'class':type(backend).__name__,'n':backend.num_qubits,
        'edges':edges,'directed_edges':sorted(map(list,backend.coupling_map.get_edges())),
        'native_2q_gate':native,'native_basis':[op for op in ['id','rz','sx','x',native] if op in backend.target],
        'gate_errors':errors,'gate_durations_s':durations,
        'twoq_error':{k:sum(v)/len(v) for k,v in paired.items()},
        'runtime_version':version('qiskit-ibm-runtime'),
        'survival_probability_floor_for_log_proxy':CFG['error_floor'],
        'noise_source':'Bundled IBM FakeBackend device calibration snapshot; offline estimate, not hardware execution'}
    snapshot['snapshot_sha256']=digest(json.dumps(snapshot,sort_keys=True))
    return snapshot

def backend_data(name):
    import networkx as nx
    if name not in _BACKEND_CACHE:
        b = json.loads(CTX.path('snapshots',name).read_text())
        backend = instantiate_backend(name)
        current = snapshot_backend(name,backend)
        if current['snapshot_sha256'] != b['snapshot_sha256']:
            raise RuntimeError('Backend snapshot changed; refusing to mix calibration data')
        g = nx.Graph(); g.add_nodes_from(range(b['n'])); g.add_edges_from(b['edges'])
        if not nx.is_connected(g): raise ValueError('Disconnected device needs an explicit placement policy')
        b['graph']=g; b['dist']=dict(nx.all_pairs_shortest_path_length(g))
        b['edgeset']={tuple(sorted(e)) for e in b['edges']}
        b['backend_object']=backend
        _BACKEND_CACHE[name]=b
    return _BACKEND_CACHE[name]

def features(q, name):
    import numpy as np
    import networkx as nx
    b = backend_data(name); n = q.num_qubits
    weighted = {}; n1 = 0; n2 = 0
    for ins in q.data:
        if ins.operation.name == 'barrier': continue
        ids = [q.find_bit(v).index for v in ins.qubits]
        if len(ids) == 1: n1 += 1
        elif len(ids) == 2:
            n2 += 1; edge = tuple(sorted(ids)); weighted[edge] = weighted.get(edge, 0) + 1
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(weighted)
    deg = np.array([g.degree(i) for i in range(n)], dtype=float)
    wd = np.zeros(n)
    for (a,c), count in weighted.items(): wd[a] += count; wd[c] += count
    probs = np.array(list(weighted.values()), dtype=float) / max(n2,1)
    entropy = float(-(probs*np.log(probs)).sum()) if len(probs) else 0.
    bd = np.array([b['graph'].degree(i) for i in range(b['n'])], dtype=float)
    logical = sorted(range(n), key=lambda i: (-wd[i],i))
    physical = sorted(range(b['n']), key=lambda i: (-bd[i],i))
    placement = dict(zip(logical, physical))
    distances = []
    for (a,c), count in weighted.items(): distances.extend([b['dist'][placement[a]][placement[c]]]*count)
    d = np.array(distances, dtype=float)
    error = np.array(list(b['twoq_error'].values()))
    f = [n,n1,n2,q.depth(),q.depth(filter_function=lambda ins: len(ins.qubits)==2),n2/max(n1+n2,1),
         len(weighted),nx.density(g),max(deg,default=0),float(deg.std()),max(wd,default=0),entropy,
         b['n'],len(b['edges']),float(bd.std()),max(max(v.values()) for v in b['dist'].values()),float(error.mean()),float(error.std()),
         n/b['n'],float(d.mean()) if len(d) else 0.,float(d.std()) if len(d) else 0.,
         float(np.percentile(d,90)) if len(d) else 0.,float(d.max()) if len(d) else 0.,float((d>1).mean()) if len(d) else 0.]
    return [float(v) for v in f]

def compile_mapper(q, name, mapper, seed):
    from qiskit import QuantumCircuit, transpile
    from qiskit.transpiler import CouplingMap, PassManager
    b = backend_data(name)
    edges = [(a,c) for a,c in b['edges']] + [(c,a) for a,c in b['edges']]
    cm = CouplingMap(edges)
    if mapper == 'basic':
        from qiskit.transpiler.passes import (SetLayout, FullAncillaAllocation, EnlargeWithAncilla, ApplyLayout, BasicSwap)
        from qiskit.transpiler import Layout
        layout = Layout({qubit:i for i,qubit in enumerate(q.qubits)})
        out = PassManager([SetLayout(layout),FullAncillaAllocation(cm),EnlargeWithAncilla(),ApplyLayout(),BasicSwap(cm)]).run(q.copy())
    elif mapper == 'sabre':
        from qiskit.transpiler.passes import SabreLayout
        out = PassManager([SabreLayout(cm, seed=seed, **CFG['sabre'])]).run(q.copy())
    elif mapper == 'tket':
        from pytket.architecture import Architecture
        from pytket.passes import DefaultMappingPass
        from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
        tc = qiskit_to_tk(q.copy()); DefaultMappingPass(Architecture(edges)).apply(tc)
        converted = tk_to_qiskit(tc)
        ids = []
        for v in converted.qubits:
            regs = converted.find_bit(v).registers
            if len(regs)!=1 or regs[0][0].name != 'node':
                raise ValueError('Unexpected TKET physical register: refusing ambiguous remapping')
            ids.append(regs[0][1])
        out = QuantumCircuit(b['n']); out.compose(converted, qubits=ids, inplace=True)
    elif mapper == 'ai':
        if len(q.qregs) != 1 or q.qregs[0].name != 'q':
            normalized = QuantumCircuit(q.num_qubits, q.num_clbits)
            normalized.compose(q, qubits=list(range(q.num_qubits)),
                               clbits=list(range(q.num_clbits)), inplace=True)
            q = normalized
        import torch
        torch.set_num_threads(1)
        from qiskit_ibm_transpiler.ai import AIRouting
        random.seed(seed)
        import numpy as np
        np.random.seed(seed); torch.manual_seed(seed)
        out = PassManager([AIRouting(coupling_map=cm, **CFG['ai'])]).run(q.copy())
    else: raise ValueError(mapper)
    # Preserve physical wire indices; translate to this backend's actual native ISA.
    # routing_method='none' prohibits adding another routing algorithm here.
    out = transpile(out, backend=b['backend_object'],
                    initial_layout=list(range(out.num_qubits)),
                    routing_method='none', optimization_level=0, seed_transpiler=seed)
    for ins in out.data:
        if ins.operation.name == 'barrier': continue
        ids = tuple(out.find_bit(v).index for v in ins.qubits)
        if not b['backend_object'].target.instruction_supported(
                operation_name=ins.operation.name, qargs=ids, parameters=ins.operation.params):
            raise ValueError(f'Invalid native instruction: {ins.operation.name} {ids}')
    for ins in out.data:
        if len(ins.qubits)==2:
            ids = tuple(sorted(out.find_bit(v).index for v in ins.qubits))
            if ids not in b['edgeset']: raise ValueError(f'Illegal physical edge {ids}')
    return out

def metrics(out, name):
    b=backend_data(name); n2=0; loss=0.
    for ins in out.data:
        if ins.operation.name=='barrier': continue
        ids=tuple(out.find_bit(v).index for v in ins.qubits)
        if len(ids)==2: n2+=1
        key=ins.operation.name+':'+','.join(map(str,ids))
        if key not in b['gate_errors']: raise ValueError(f'Missing exact gate calibration: {key}')
        loss -= math.log(max(1.-b['gate_errors'][key],CFG['error_floor']))
    return [float(n2),float(out.depth()),loss]

def worker(args):
    # Imports and library initialization are excluded from pipeline_s, but included in worker_wall_s by parent.
    import numpy as np
    from qiskit import transpile
    b=backend_data(args.backend)
    if args.mapper=='ai': from qiskit_ibm_transpiler.ai import AIRouting
    if args.mapper=='tket': from pytket.extensions.qiskit import qiskit_to_tk
    t=time.perf_counter()
    q=load_circuit(args.input)
    out=compile_mapper(q,args.backend,args.mapper,args.seed)
    elapsed=time.perf_counter()-t
    atomic(args.output,{'status':'ok','metrics':metrics(out,args.backend)+[elapsed], 'pipeline_s':elapsed})


def child(action, *args):
    return [sys.executable,str(CTX.path('entry')),'cache','--config',str(CTX.config_file),'--action',action,*map(str,args)]


def execute_one(case, mapper, seed):
    with tempfile.TemporaryDirectory(prefix='am_',dir=os.environ.get('TMPDIR')) as td:
        out=Path(td)/'result.json'; start=time.perf_counter()
        cmd=child('worker','--input',case['path'],'--backend',case['backend'],'--mapper',mapper,'--seed',seed,'--output',out)
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=CFG['mapper_timeout_s'])
            wall=time.perf_counter()-start
            if p.returncode or not out.exists():
                return {'status':'error','worker_wall_s':wall,'returncode':p.returncode,'error':p.stderr[-6000:]}
            result=json.loads(out.read_text());result['worker_wall_s']=wall
            if p.stderr:result['warnings']=p.stderr[-2000:]
            return result
        except subprocess.TimeoutExpired:
            return {'status':'timeout','worker_wall_s':time.perf_counter()-start}


def guard():
    with CTX.database() as db:
        row=db.execute('SELECT value FROM meta WHERE key=?',('protocol',)).fetchone()
        stamp=CTX.protocol()
        if row and row[0]!=stamp:
            raise ValueError('缓存数值协议已改变。请在配置中指定新的 database 文件后重新 prepare，不可混用已有标签。')
        db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('protocol',stamp))


def prepare():
    guard()
    for name in CTX.cfg['backends']:
        current=snapshot_backend(name,instantiate_backend(name));path=CTX.path('snapshots',name)
        if path.exists():
            if json.loads(path.read_text())['snapshot_sha256']!=current['snapshot_sha256']:
                raise ValueError('后端快照不同：'+name+'；请使用原版本依赖，或创建全新缓存及快照路径。')
        else:atomic(path,current)
    catalog=CTX.catalog(); rows=[]
    # Preserve historical training order: base -> first 600 addon -> remaining addon.
    for dataset in CTX.cfg['paths']['datasets']:
        for c in catalog:
            if c['dataset']!=dataset:continue
            if hashlib.sha256(CTX.circuit_path(c).read_bytes()).hexdigest()!=c['sha256']:
                raise ValueError('电路哈希变化：'+c['circuit_id'])
            backends=list(CTX.cfg['groups']['train'])
            if dataset=='qasm':backends+=CTX.cfg['groups']['transfer']
            for b in backends:
                rows.append({'circuit_id':c['circuit_id'],'backend':b,'instance_id':c['circuit_id']+'__'+b})
    with CTX.database() as db:
        old={x[0] for x in db.execute('SELECT id FROM cases')}; new={c['instance_id'] for c in rows}
        if old-new:raise ValueError('配置删除了已有缓存实例；请指定新 database，避免静默丢失实验记录。')
        pos=db.execute('SELECT COALESCE(MAX(position),-1)+1 FROM cases').fetchone()[0]
        for c in rows:
            if c['instance_id'] not in old:
                db.execute('INSERT INTO cases VALUES (?,?,?,NULL)',(c['instance_id'],pos,json.dumps(c)));pos+=1
    print(f'PREPARED {len(rows)} instances',flush=True)


def feature_worker(args):
    start=time.perf_counter();q=load_circuit(args.input);parse_s=time.perf_counter()-start
    start=time.perf_counter();backend_data(args.backend);backend_s=time.perf_counter()-start
    start=time.perf_counter();f=features(q,args.backend);feature_s=time.perf_counter()-start
    atomic(args.output,{'features':f,'parse_s':parse_s,'backend_setup_s':backend_s,'feature_s':feature_s,'node':platform.node(),'cpu':platform.processor()})


def run(shard, shards):
    guard()
    if not 0<=shard<shards:raise ValueError('shard 必须位于 [0, shards)')
    cases=CTX.cases()
    if not cases:raise ValueError('请先执行 cache --action prepare')
    with CTX.database() as db:
        for c in cases[shard::shards]:
            row=db.execute('SELECT data FROM cases WHERE id=?',(c['instance_id'],)).fetchone()
            d=json.loads(row[0]) if row[0] else {'instance_id':c['instance_id'],'results':{}}
            required={f'{m}/{r}' for m in CTX.mappers for r in range(CTX.repeats(c))}
            if 'features' in d and required<=d['results'].keys():continue
            path=CTX.circuit_path(c)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=c['sha256']:raise ValueError('电路已修改：'+str(path))
            if 'features' not in d:
                with tempfile.TemporaryDirectory(prefix='am_') as td:
                    out=Path(td)/'features.json'
                    p=subprocess.run(child('features','--input',path,'--backend',c['backend'],'--output',out),capture_output=True,text=True,timeout=CFG['parse_timeout_s'])
                    if p.returncode or not out.exists():raise RuntimeError(c['instance_id']+': '+p.stderr[-3000:])
                    d.update(json.loads(out.read_text()));CTX.put(db,c,d)
            for m in CTX.mappers:
                for repeat in range(CTX.repeats(c)):
                    key=f'{m}/{repeat}'
                    if key in d['results']:continue
                    seed=CFG['seed']+repeat
                    result=execute_one({'path':str(path),'backend':c['backend']},m,seed);result['seed']=seed
                    d['results'][key]=result;CTX.put(db,c,d)
            print('CACHED',c['instance_id'],flush=True)


def audit():
    cases=CTX.cases();counts=Counter();incomplete=[];planned=0
    with CTX.database() as db:
        for c in cases:
            expected={f'{m}/{r}' for m in CTX.mappers for r in range(CTX.repeats(c))};planned+=len(expected)
            row=db.execute('SELECT data FROM cases WHERE id=?',(c['instance_id'],)).fetchone()
            if not row[0]:incomplete.append(c['instance_id']);continue
            d=json.loads(row[0])
            if 'features' not in d or not expected<=d['results'].keys():incomplete.append(c['instance_id'])
            counts.update(r['status'] for key,r in d['results'].items() if key in expected)
    report={'instances':len(cases),'incomplete_instances':len(incomplete),'planned_mapper_runs':planned,'recorded_mapper_runs':sum(counts.values()),'statuses':dict(counts),'incomplete':incomplete}
    atomic(CTX.path('audit'),report);print(json.dumps(report,indent=2),flush=True)
    if incomplete:raise RuntimeError('缓存未完成；重跑缺失分片即可，不需要重跑已记录调用。')


def smoke():
    from qiskit import QuantumCircuit,qasm2
    with tempfile.TemporaryDirectory(prefix='am_') as td:
        path=Path(td)/'probe.qasm';q=QuantumCircuit(6)
        for i in range(6):q.h(i)
        for a,b in [(0,5),(1,4),(2,5),(0,3),(1,5)]:q.cx(a,b)
        path.write_text(qasm2.dumps(q))
        failures=[]
        for name in CTX.cfg['backends']:
            for mapper in CTX.mappers:
                result=execute_one({'path':str(path),'backend':name},mapper,CFG['parse_seed'])
                print(name,mapper,result['status'],flush=True)
                if result['status']!='ok':failures.append((name,mapper,result))
        if failures:raise RuntimeError(json.dumps(failures))


def main(ctx, argv):
    configure(ctx)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action',choices=['prepare','run','audit','smoke','worker','features'],default='audit')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--input');p.add_argument('--output');p.add_argument('--backend');p.add_argument('--mapper');p.add_argument('--seed',type=int,default=CFG['seed'])
    a=p.parse_args(argv)
    if a.action=='prepare':prepare()
    elif a.action=='run':run(a.shard,a.shards)
    elif a.action=='audit':audit()
    elif a.action=='smoke':smoke()
    elif a.action=='features':feature_worker(a)
    else:worker(a)
