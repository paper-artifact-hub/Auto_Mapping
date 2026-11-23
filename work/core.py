"""Shared cache access, original scoring, RF32 prediction and gate inputs."""
import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path


class Context:
    def __init__(self, root, config_file, cfg, raw=False, writable=False):
        self.root, self.config_file, self.cfg = root, config_file, cfg
        self.mappers, self.metrics = cfg['mappers'], cfg['metrics']
        self.raw, self.writable = raw, writable

    def path(self, *keys):
        value = self.cfg['paths']
        for key in keys:
            value = value[key]
        return (self.root / value).resolve()

    def module(self, task):
        path = self.root / self.cfg['scripts'][task]
        name = 'am_' + task
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    def save(self, path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replacement, not a backup.
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        temp.replace(path)

    def database(self):
        path = self.path('database')
        if not self.writable:
            if not path.is_file():
                raise FileNotFoundError('Cache missing: ' + str(path))
            return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=120)
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=120)
        # DELETE journal works across GPFS nodes; do not enable shared-memory WAL.
        db.execute('PRAGMA busy_timeout=120000')
        db.executescript('CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, position INTEGER, info TEXT NOT NULL, data TEXT); CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT);')
        return db

    def catalog(self):
        return json.loads(self.path('circuits').read_text())

    def cases(self, group=None):
        catalog = {x['circuit_id']: x for x in self.catalog()}
        with self.database() as db:
            rows = db.execute('SELECT info FROM cases ORDER BY position').fetchall()
        cases = []
        for (raw,) in rows:
            info = json.loads(raw)
            c = dict(catalog[info['circuit_id']], **info)
            if group is None or self.belongs(c, group):
                cases.append(c)
        return cases

    def belongs(self, c, group):
        seen = c['backend'] in self.cfg['groups']['train']
        if group == 'train':
            return seen and c['dataset'] in self.cfg['train']['domain_weights'] and c['split'] == 'train'
        if group == 'val':
            eligible = c['dataset'] != 'addon' or int(c['circuit_id'].split('_')[-1]) < self.cfg['data']['addon']['validation_prefix']
            return seen and c['dataset'] in self.cfg['train']['domain_weights'] and c['split'] == 'val' and eligible
        if group == 'synthetic':
            return seen and c['dataset'] in self.cfg['train']['domain_weights'] and c['split'] == 'test'
        if group == 'qasm':
            return seen and c['dataset'] == 'qasm'
        if group == 'transfer':
            return c['dataset'] == 'qasm' and c['backend'] in self.cfg['groups']['transfer']
        raise ValueError(group)

    def circuit_path(self, c):
        return self.path('datasets', c['dataset']) / c['file']

    def repeats(self, c):
        key = 'training_repeats' if c['split'] == 'train' else 'evaluation_repeats'
        return self.cfg['cache'][key]

    def record(self, db, case):
        row = db.execute('SELECT data FROM cases WHERE id=?', (case['instance_id'],)).fetchone()
        if not row or row[0] is None:
            raise ValueError('缓存缺失：' + case['instance_id'])
        data = json.loads(row[0])
        if not self.raw:
            for table in ('extra', 'sequence'):
                row = db.execute(f'SELECT features FROM {table} WHERE id=?', (case['instance_id'],)).fetchone()
                if row is None:
                    raise ValueError(f'Missing {table} features: {case["instance_id"]}')
                data['features'] += json.loads(row[0])
        return data

    def put(self, db, case, data):
        with db:
            db.execute('UPDATE cases SET data=? WHERE id=?', (json.dumps(data, separators=(',', ':'), allow_nan=False), case['instance_id']))

    def normalized(self, c, d):
        import numpy as np
        costs, failures = [], []
        for repeat in range(self.repeats(c)):
            records = [d['results'][f'{m}/{repeat}'] for m in self.mappers]
            ok = np.array([r['status'] == 'ok' for r in records])
            if not ok.any():
                raise ValueError('所有候选均失败：' + c['instance_id'])
            v = np.asarray([r['metrics'] for r in records if r['status'] == 'ok'])
            if not np.isfinite(v).all() or (v < 0).any():
                raise ValueError('非法指标：' + c['instance_id'])
            z = np.full((len(self.mappers), len(self.metrics)), self.cfg['cache']['failure_cost'])
            z[ok] = (v-v.min(0)) / np.maximum(v.max(0)-v.min(0), self.cfg['cache']['normalization_floor'])
            costs.append(z)
            failures.append(~ok)
        return np.mean(costs, axis=0), np.mean(failures, axis=0)

    def dataset(self, group):
        import numpy as np
        cases = self.cases(group)
        if not cases:
            raise ValueError('没有匹配实例：' + group)
        features, costs, failures = [], [], []
        with self.database() as db:
            for c in cases:
                d = self.record(db, c)
                z, f = self.normalized(c, d)
                features.append(d['features']); costs.append(z); failures.append(f)
        x = np.asarray(features, dtype=np.float64)
        if x.shape[1] != (24 if self.raw else 32) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('特征格式不匹配')
        return cases, x, np.asarray(costs), np.asarray(failures)

    def weights(self, validation=False):
        import numpy as np
        k = len(self.metrics)
        if not validation:
            cfg = self.cfg['test']; rng = np.random.default_rng(cfg['seed'])
            return np.vstack([np.eye(k), np.full((1,k), 1/k), rng.dirichlet(np.ones(k), cfg['random_weights'])]).astype('float32')
        cfg = self.cfg['train']; rng = np.random.default_rng(cfg['validation_seed']); n = cfg['validation_random']
        w = rng.dirichlet(np.ones(k), n).astype('float32')
        w[rng.random((n,k)) < .25] = 0
        w[w.sum(1) == 0] = 1/k
        w /= w.sum(1, keepdims=True)
        t = n//5
        w[:t] = np.eye(k,dtype='float32')[rng.integers(k,size=t)]
        w[t:2*t] = 1/k
        return np.vstack([np.eye(k,dtype='float32'),np.full((1,k),1/k,dtype='float32'),w])

    def artifact(self, jobs=None):
        import joblib
        artifact = joblib.load(self.path('model'))
        if artifact['mappers'] != self.mappers or artifact['metrics'] != self.metrics:
            raise ValueError('模型输出顺序与配置不一致')
        if jobs is not None:
            artifact['model'].n_jobs = jobs
        return artifact

    def predict(self, artifact, features):
        import numpy as np
        x = artifact['scaler'].transform(np.log1p(features)).astype('float32')
        return artifact['model'].predict(x).reshape(-1, len(self.mappers), len(self.metrics))

    def protocol(self):
        # Paths and resource limits outside the numerical cache protocol can change freely.
        values = {'cache':{k:v for k,v in self.cfg['cache'].items() if k != 'shards'},'mappers':self.mappers,'metrics':self.metrics,'backends':self.cfg['backends']}
        # Mapper cache contains 24 raw features; the other eight live in separate tables.
        values['cache']['expected_feature_count'] = 24
        return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def load_context(config=None, *, raw=False, writable=False):
    path = Path(config) if config else Path(__file__).resolve().parents[1] / 'configs/project.json'
    path = path.resolve()
    cfg = json.loads(path.read_text())
    return Context((path.parent / cfg['root']).resolve(), path, cfg, raw=raw, writable=writable)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def new_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError('Choose a new output path; refusing to overwrite: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def query(x, pred, w):
    import numpy as np
    score=np.einsum('nmk,k->nm',pred,w)
    order=np.argsort(score,axis=1,kind='stable'); a,b=order[:,0],order[:,1]
    eye=np.eye(4,dtype=np.float32)
    f=np.column_stack([np.log1p(x),np.tile(w,(len(x),1)),pred.reshape(len(x),-1),eye[a],eye[b]])
    return f.astype('float32'),a,b,score[np.arange(len(x)),b]-score[np.arange(len(x)),a]

def budget_mask(score,rate,largest):
    import numpy as np
    n=len(score); mask=np.zeros(n,bool)
    order=np.argsort(-score if largest else score,kind='stable')
    mask[order[:int(n*rate)]]=True
    return mask

def sample_weights(cases,domains):
    import numpy as np
    d=np.array([c['dataset'] for c in cases]); out=np.zeros(len(cases))
    for name,w in domains.items():
        mask=d==name
        if not mask.any(): raise ValueError('Missing domain '+name)
        out[mask]=w/mask.sum()
    return out/out.sum()

def label(cost,a,b,w):
    import numpy as np
    score=np.einsum('nmk,k->nm',cost,w);ii=np.arange(len(cost))
    return np.maximum(score[ii,a]-score[ii,b],0)

def save_csv(path,rows):
    import csv
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
