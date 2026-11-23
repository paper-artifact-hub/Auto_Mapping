"""重建两批独立合成电路；不读取 QASMBench 模板。"""
import argparse
import hashlib
import math
import random
from pathlib import Path

OPTIONS = {}

def synth_qasm(n, rounds, pattern, seed):
    rng = random.Random(seed)
    lines = ['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];']
    for _ in range(rounds):
        for a in range(n):
            lines += [f'ry({rng.uniform(-math.pi,math.pi):.12g}) q[{a}];',f'rz({rng.uniform(-math.pi,math.pi):.12g}) q[{a}];']
        for _ in range(max(1,n//2)):
            if pattern=='line': a=rng.randrange(n-1); c=a+1
            elif pattern=='ring': a=rng.randrange(n); c=(a+1)%n
            elif pattern=='star': a=0; c=rng.randrange(1,n)
            elif pattern=='community':
                groups=[list(range(n//2)),list(range(n//2,n))]
                if rng.random()<.15: a=rng.choice(groups[0]); c=rng.choice(groups[1])
                else: a,c=rng.sample(rng.choice([g for g in groups if len(g)>1]),2)
            elif pattern=='local':
                a=rng.randrange(n); c=(a+rng.randint(1,min(4,n-1)))%n
            else: a,c=rng.sample(range(n),2)
            if rng.random()<.5: a,c=c,a
            lines.append(f'cx q[{a}],q[{c}];')
    return '\n'.join(lines)+'\n'

def pair(rng, n, pattern):
    if pattern == 'line':
        a = rng.randrange(n-1); b = a+1
    elif pattern == 'ring':
        a = rng.randrange(n); b = (a+1) % n
    elif pattern == 'star':
        a = 0; b = rng.randrange(1, n)
    elif pattern == 'local':
        a = rng.randrange(n); b = (a+rng.randint(1, min(4, n-1))) % n
    elif pattern == 'community':
        groups = [list(range(n//2)), list(range(n//2, n))]
        if rng.random() < .15:
            a, b = rng.choice(groups[0]), rng.choice(groups[1])
        else:
            a, b = rng.sample(rng.choice([g for g in groups if len(g)>1]), 2)
    else:
        a, b = rng.sample(range(n), 2)
    return (a,b) if rng.random() < .5 else (b,a)

def generate(index, seed):
    rng = random.Random(seed + 1000003*index)
    scale = rng.choice(['small', 'medium', 'large'])
    lo, hi = OPTIONS['qubit_ranges'][scale]
    n = rng.randint(lo, hi)
    pattern = rng.choice(OPTIONS['patterns'])
    ratio = rng.choice(OPTIONS['ratios'])
    gates = rng.choice(OPTIONS['budgets'])
    repeat_probability = rng.choice(OPTIONS['repeat'])
    hotspot_probability = rng.choice(OPTIONS['hotspot'])
    # Exactly controlled native-basis gate mix, not pre-decomposition ry counts.
    n2 = round(gates*ratio)
    kinds = [2]*n2 + [1]*(gates-n2)
    rng.shuffle(kinds)
    labels = list(range(n)); rng.shuffle(labels)
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];']
    depth = [0]*n; two_depth = [0]*n; weighted_degree = [0]*n
    last_pair = None
    previous_cx = None
    for kind in kinds:
        if kind == 2:
            if last_pair is not None and rng.random() < repeat_probability:
                a,b = last_pair
            else:
                a,b = pair(rng, n, pattern)
            last_pair = a,b
            a,b = labels[a], labels[b]
            if previous_cx == (a,b):
                a,b = b,a
            previous_cx = (a,b)
            lines.append(f'cx q[{a}],q[{b}];')
            depth[a] = depth[b] = max(depth[a],depth[b])+1
            two_depth[a] = two_depth[b] = max(two_depth[a],two_depth[b])+1
            weighted_degree[a] += 1; weighted_degree[b] += 1
        else:
            previous_cx = None
            a = labels[0] if rng.random() < hotspot_probability else rng.randrange(n)
            op = rng.choice(['x','sx','rz'])
            if op == 'rz':
                op += f'({rng.uniform(-math.pi,math.pi):.12g})'
            lines.append(f'{op} q[{a}];')
            depth[a] += 1
    text = '\n'.join(lines)+'\n'
    # Split assignment is independent of structural generation and stable on extension.
    bucket = int(hashlib.sha256(f'{seed}/{index}/split'.encode()).hexdigest(),16)%10
    split = 'train' if bucket < 8 else 'val' if bucket == 8 else 'test'
    row = dict(circuit_id=f'add_{index:05d}', scale=scale, split=split,
               pattern=pattern, num_qubits=n, oneq_gates=gates-n2, twoq_gates=n2,
               twoq_fraction=n2/gates, depth=max(depth), twoq_depth=max(two_depth),
               max_weighted_degree=max(weighted_degree),
               repeat_probability=repeat_probability, hotspot_probability=hotspot_probability,
               seed=seed+1000003*index,
               sha256=hashlib.sha256(text.encode()).hexdigest())
    return text, row


def base_rows(cfg):
    order=list(range(cfg['count']));random.Random(cfg['seed']).shuffle(order)
    nt=int(cfg['count']*cfg['train_fraction']);nv=int(cfg['count']*cfg['val_fraction'])
    splits={i:'train' if rank<nt else 'val' if rank<nt+nv else 'test' for rank,i in enumerate(order)}
    for i in range(cfg['count']):
        seed=cfg['seed']+i;rng=random.Random(seed);scale=['small','medium','large'][i%3]
        n=rng.randint(*cfg['qubit_ranges'][i%3]);rounds=rng.choice(cfg['rounds'])
        pattern=cfg['patterns'][(i//3)%len(cfg['patterns'])];text=synth_qasm(n,rounds,pattern,seed)
        yield text,{'circuit_id':f'ind_{i:05d}','scale':scale,'split':splits[i],'pattern':pattern,'sha256':hashlib.sha256(text.encode()).hexdigest()}


def main(ctx,argv):
    global OPTIONS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--set',choices=['all','base','addon'],default='all');args=p.parse_args(argv)
    catalog=ctx.catalog() if ctx.path('circuits').exists() else []
    for name in (['base','addon'] if args.set=='all' else [args.set]):
        cfg=ctx.cfg['data'][name];OPTIONS=cfg
        iterator=base_rows(cfg) if name=='base' else (generate(i,cfg['seed']) for i in range(cfg['count']))
        rows=[];hashes=set();existing_by_id={c['circuit_id']:c for c in catalog}
        for i,(text,r) in enumerate(iterator):
            if r['sha256'] in hashes:raise ValueError('重复电路：'+r['circuit_id'])
            hashes.add(r['sha256'])
            # Preserve any user-configured circuit filename, otherwise use the short default.
            existing=existing_by_id.get(r['circuit_id'])
            rel=existing['file'] if existing else str(Path(r['scale'])/(r['circuit_id']+'.qasm'))
            dest=ctx.path('datasets',name)/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists() and dest.read_text()!=text:
                raise ValueError('已有电路与生成参数不同，请在配置中选择新的 dataset 路径：'+str(dest))
            if ctx.cfg['data']['verify_qiskit']:
                module=ctx.module('cache');module.configure(ctx)
                # Use the exact parser and normalization used by cache creation.
                from qiskit import qasm2,transpile
                q=qasm2.loads(text,custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
                q=transpile(q,basis_gates=ctx.cfg['cache']['basis'],optimization_level=0,seed_transpiler=ctx.cfg['cache']['parse_seed'])
                if name=='addon':
                    if q.depth()!=r['depth'] or q.count_ops().get('cx',0)!=r['twoq_gates'] or q.size()!=r['oneq_gates']+r['twoq_gates'] or q.depth(filter_function=lambda ins:len(ins.qubits)==2)!=r['twoq_depth']:
                        raise ValueError('Qiskit 指标不匹配：'+r['circuit_id'])
            dest.write_text(text)
            rows.append({'circuit_id':r['circuit_id'],'family':r['pattern'],'scale':r['scale'],'split':r['split'],'sha256':r['sha256'],'dataset':name,'file':rel})
            if (i+1)%100==0:print(f'{name}: {i+1}/{cfg["count"]}',flush=True)
        catalog=[c for c in catalog if c['dataset']!=name]+rows
        ctx.save(ctx.path('circuits'),catalog)
    print('DATA COMPLETE',flush=True)
