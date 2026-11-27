import csv,json,statistics,collections
from pathlib import Path
D=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
 with p.open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
r=read(D/'per_weight_backend.csv');g=collections.defaultdict(list)
for a in r:
 if a['objective'] in ('equal','mixed'):g[a['dataset'],a['backend'],a['objective'],a['method']].append(a)
agg={k:{j:statistics.mean(float(a[j]) for a in v) for j in ['cost','regret','quality','mapping_s','all_mappers_s','mean_mappers']} for k,v in g.items()}
rows=[]
for (ds,b,o,m),v in agg.items():
 best=min(['basic','sabre','tket','ai'],key=lambda k:agg[ds,b,o,k]['cost']);bc=agg[ds,b,o,best]['cost'];oc=agg[ds,b,o,'oracle']['cost'];gap=bc-oc
 rows.append(dict(dataset=ds,backend=b,objective=o,method=m,best_fixed=best,best_fixed_cost=bc,oracle_cost=oc,oracle_gap=gap,closure_percent=100*(bc-v['cost'])/gap if gap>0 else '',**v))
save(D/'performance_summary.csv',rows)
