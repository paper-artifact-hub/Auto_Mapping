"""Regression checks against the released models, cache and reference results."""
import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'work'))
import numpy as np
import joblib
from core import load_context, sha256, query, budget_mask


def compare_rows(reference, actual, keys):
    def index(rows):
        result = {tuple(r[k] for k in keys): r for r in rows}
        assert len(result) == len(rows), 'Duplicate result keys'
        return result
    ref, got = index(reference), index(actual)
    assert ref.keys() == got.keys(), (ref.keys() - got.keys(), got.keys() - ref.keys())
    worst = 0.
    for key in ref:
        for col, value in ref[key].items():
            if col in keys:
                continue
            other = got[key][col]
            if isinstance(value, dict):
                np.testing.assert_allclose(list(value.values()), list(other.values()), rtol=0, atol=1e-12)
            else:
                try:
                    a, b = float(value), float(other)
                except (ValueError, TypeError):
                    assert value == other, (key,col,value,other)
                else:
                    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12,err_msg=str((key,col)))
                    worst = max(worst,abs(a-b))
    return worst


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--reference', default='results')
    parser.add_argument('--reproduced', help='Compare this evaluation directory to released results')
    parser.add_argument('--features', action='store_true', help='Recompute six representative 32-feature vectors; no mapper runs')
    args=parser.parse_args()
    ctx=load_context(args.config)
    ref=(ctx.root/args.reference).resolve()
    released=json.loads((ref/'models.json').read_text())
    for rel,digest in released['sha256'].items():
        assert sha256(ctx.root/rel)==digest, 'Released model modified: '+rel
    rf=ctx.artifact(1); gate=joblib.load(ctx.path('gate_model'))
    assert rf['seed']==22 and rf['model'].n_features_in_==32
    assert gate['model'].n_features_in_==60
    assert gate['rf_sha256']==sha256(ctx.path('model'))
    for key in ['n_estimators','max_depth','min_samples_leaf','max_features']:
        assert rf['model'].get_params()[key]==ctx.cfg['train'][key], key
    for key in ['folds','training_weights','iterations','leaves','min_leaf','seed','budget']:
        assert gate['config'][key]==ctx.cfg['gate'][key], key
    # Includes equal-cost handling, failed mapper penalty, and averaging repeats.
    case={'split':'train'}
    records={f'{m}/0':{'status':'ok','metrics':[10,20,30,40]} for m in ctx.mappers}
    records[f'{ctx.mappers[-1]}/0']['status']='error'
    z,fail=ctx.normalized(case,dict(results=records))
    np.testing.assert_array_equal(z[:3],0)
    np.testing.assert_array_equal(z[3],ctx.cfg['cache']['failure_cost'])
    assert fail[-1]==1
    p=np.zeros((5,4,4));p[:,1]=1;p[:,2]=2;p[:,3]=3
    f,a,b,gap=query(np.ones((5,32)),p,np.ones(4)/4)
    assert f.shape==(5,60) and np.all(a==0) and np.all(b==1)
    assert budget_mask(np.zeros(5),.25,True).tolist()==[True,False,False,False,False]
    with ctx.database() as db:
        protocol=db.execute("SELECT value FROM meta WHERE key='protocol'").fetchone()[0]
        assert protocol==ctx.protocol(), 'Mapper-cache protocol changed'
        try:
            db.execute('CREATE TABLE must_not_write (id INTEGER)')
        except sqlite3.OperationalError:
            pass
        else:
            raise AssertionError('Evaluation cache connection is writable')
    counts={g:len(ctx.cases(g)) for g in ['train','val','synthetic','qasm','transfer']}
    assert counts=={'train':48081,'val':6045,'synthetic':5874,'qasm':261,'transfer':261},counts
    print('MODEL, SCORING, BUDGET, READ-ONLY CACHE AND SPLIT CHECKS PASSED',counts,flush=True)
    if args.features:
        import features
        raw=load_context(args.config,raw=True)
        snapshots,expected=features.signatures(raw)
        with ctx.database() as db:
            actual=dict(db.execute('SELECT id,signature FROM sequence'))
        assert all(actual.get(k)==v for k,v in expected.items()), 'Sequence signature mismatch'
        # Check historical path-feature signatures against the merged implementation.
        cfg=ctx.cfg
        protocol={'features':{k:v for k,v in cfg['features'].items() if k!='jobs'},
                  'basis':cfg['cache']['basis'],'parse_seed':cfg['cache']['parse_seed'],
                  'code':cfg['feature_cache_version']['path_code_sha256'],
                  'parser':sha256(ctx.root/cfg['scripts']['cache'])}
        stamps={b:hashlib.sha256(json.dumps({'snapshot':s,'protocol':protocol},sort_keys=True).encode()).hexdigest() for b,s in snapshots.items()}
        with ctx.database() as db:
            actual=dict(db.execute('SELECT id,signature FROM extra'))
        cases=ctx.cases()
        for c in cases:
            signature=hashlib.sha256(json.dumps({'sha256':c['sha256'],'protocol':stamps[c['backend']]},sort_keys=True).encode()).hexdigest()
            assert actual[c['instance_id']]==signature,c['instance_id']
        for backend in ctx.cfg['groups']['train']+ctx.cfg['groups']['transfer']:
            c=next(c for c in cases if c['backend']==backend)
            tables={backend:features.routes(snapshots[backend],ctx.cfg['features'])}
            features.path_initialize(str(ctx.root),str(ctx.config_file),ctx.cfg,tables)
            path_values=json.loads(features.path_compute((c,[(backend,'check')]))[0][2])
            tables={backend:features.topology(snapshots[backend])}
            features.seq_initialize(str(ctx.config_file),tables)
            seq_values=json.loads(features.seq_compute((c,[(backend,'check')]))[0][2])
            cache=raw.module('cache');cache.configure(raw)
            base=cache.features(cache.load_circuit(raw.circuit_path(c)),backend)
            with ctx.database() as db:
                saved=ctx.record(db,c)['features']
            np.testing.assert_allclose(base+path_values+seq_values,saved,rtol=0,atol=1e-12)
        print('ALL FEATURE SIGNATURES AND SIX RECOMPUTED VECTORS PASSED',flush=True)
    if args.reproduced:
        got=(ctx.root/args.reproduced).resolve();worst=0.
        for name,keys in [('gate25.csv',['dataset','objective','method']),
                          ('gate25_weights.csv',['dataset','weight_id','method'])]:
            worst=max(worst,compare_rows(read_csv(ref/name),read_csv(got/name),keys))
        for group in ['synthetic','qasm','transfer']:
            name=f'rf32_{group}_summary.json'
            worst=max(worst,compare_rows(json.loads((ref/name).read_text()),json.loads((got/name).read_text()),['backend','weight_group','method']))
        print(f'ALL RELEASED RF32 AND GATE25 RESULTS MATCH: max_abs_difference={worst:.3g}',flush=True)
    print('VERIFICATION PASSED',flush=True)


if __name__=='__main__':main()
