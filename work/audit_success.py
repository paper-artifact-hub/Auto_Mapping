import sys,json,collections
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'work'))
from core import load_context
ctx=load_context();stats={};reasons=collections.Counter();single=[];errors=[]
with ctx.database() as db:
 for c in ctx.cases():
  d=ctx.record(db,c)
  groups=['all']+[g for g in ['train','val','synthetic','qasm','transfer'] if ctx.belongs(c,g)]
  for r in range(ctx.repeats(c)):
   records=[]
   for m in ctx.mappers:
    v=d['results'][f'{m}/{r}'];status=v['status'];records.append((m,v))
    for g in groups:
     counts=stats.setdefault(g,{}).setdefault(m,collections.Counter());counts[status]+=1
    if status!='ok':
     # Only diagnostic fields; omit worker host/path metadata.
     detail={k:v[k] for k in ['error','message','reason','exception','stderr','returncode'] if k in v}
     reason=json.dumps(detail,ensure_ascii=False)
     reasons[(m,status,reason)]+=1
     if len(errors)<5:errors.append({'mapper':m,'status':status,'keys':list(v)})
   if sum(v['status']=='ok' for m,v in records)==1:
    single.append(dict(dataset=c['dataset'],split=c['split'],circuit=c['circuit_id'],backend=c['backend'],repeat=r,results={m:{'status':v['status'],**{k:v[k] for k in ['error','message','reason','exception','returncode'] if k in v}} for m,v in records}))
report=dict(stats=stats,failure_reasons=[dict(mapper=m,status=s,detail=json.loads(e),count=n) for (m,s,e),n in reasons.most_common()],single_success=single,error_keys=errors)
out=Path('results/mapper_success')
out.mkdir(parents=True,exist_ok=True)
ctx.save(out/'audit.json',report)
from core import save_csv
rows=[]
for group,by_mapper in stats.items():
    for mapper,counts in by_mapper.items():
        total=sum(counts.values())
        rows.append(dict(dataset=group,mapper=mapper,runs=total,ok=counts.get('ok',0),timeout=counts.get('timeout',0),error=counts.get('error',0),success_percent=100*counts.get('ok',0)/total))
save_csv(out/'summary.csv',rows)
print('Saved mapper success audit:',out)
