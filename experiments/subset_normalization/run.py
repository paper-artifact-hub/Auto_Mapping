"""Cache-only frozen-selector evaluation. No fitting or mapper execution."""
import argparse,csv,gzip,json,sys,hashlib
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--cache',required=True);p.add_argument('--rf',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.repo).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(root/'work'))
from core import load_context,sha256
import subset_complete as sub
ctx=load_context(root/'configs/project.json');ctx.cfg['paths']['database']=str(Path(a.cache).resolve());ctx.cfg['paths']['model']=str(Path(a.rf).resolve())
floor=ctx.cfg['cache']['normalization_floor'];weights=ctx.weights();provenance={str(p):sha256(p) for p in [Path(a.cache),Path(a.rf),root/'models/subset_complete.joblib',root/'work/core.py',root/'work/subset_complete.py',root/'configs/project.json']}
old={(r['dataset'],int(r['weight_id']),r['method']):float(r['cost']) for r in csv.DictReader(open(root/'results/subset_complete/weights.csv'))}

def choose_subset_only(observed,w):
    # observed shape N,R,K,3 includes EXECUTED mappers only, in fixed order.
    norm=(observed-observed.min(2,keepdims=True))/np.maximum(np.ptp(observed,axis=2,keepdims=True),floor)
    score=norm@w[:3]
    return score.mean(1).argmin(1),score.argmin(2)

def save(name,rows):
    with open(out/name,'w',newline='') as f:
        d=csv.DictWriter(f,fieldnames=list(rows[0]));d.writeheader();d.writerows(rows)

rows=[];maxerr=0.;checks={'same_subsets':True,'same_runtime':True,'singleton_equal':True,'subset_ge_full':True,'selected_only_checks':0};details=[]
with threadpool_limits(limits=2):
 rf=ctx.artifact(2);multi=joblib.load(root/'models/subset_complete.joblib')
 for group in ['synthetic','qasm','transfer']:
    cases,x,z,t,extra=sub.data(ctx,group);n=len(cases);ii=np.arange(n)
    with ctx.database() as db:
        raw=np.array([[[ctx.record(db,c)['results'][f'{m}/{r}']['metrics'] for m in ctx.mappers] for r in range(ctx.repeats(c))] for c in cases])
    lo=raw.min(2,keepdims=True);den=np.maximum(np.ptp(raw,axis=2,keepdims=True),floor);rz=(raw-lo)/den
    assert np.allclose(rz.mean(1),z,atol=1e-12,rtol=0)
    pred=ctx.predict(rf,x);nr=raw.shape[1];ri=np.arange(nr)[None,:]
    f=gzip.open(out/f'{group}_instances.csv.gz','wt',newline='');writer=None
    for wi in range(4,105):
        w=weights[wi];obj='equal' if wi==4 else 'mixed'
        est=np.column_stack([np.maximum(np.expm1(m.predict(sub.features(x,w))),0) for m in multi['models']]);idx=sub.choose(est);mask=sub.MASKS[idx];count=mask.sum(1)
        actual,_,seconds=sub.costs(z,t,w,extra);full=actual[ii,idx]
        rfi=(pred@w).argmin(1);single=(z@w)[ii,rfi];sabre=(z@w)[:,1];oracle=(z@w).min(1)
        fullchoice=np.zeros(n,dtype=int)
        for si in np.unique(idx):
            ix=np.flatnonzero(idx==si);members=np.flatnonzero(sub.MASKS[si])
            added=np.column_stack([extra[ix][:,members[members!=j]].sum(1) for j in members])
            candidate=(z[ix]@w)[:,members]+float(w[3])*added
            fullchoice[ix]=members[candidate.argmin(1)]
        repeatfull=np.where(mask[:,None,:],rz[:,:,:,:3]@w[:3],np.inf).argmin(2)
        subsetchoice=np.zeros(n,dtype=int);repeatsub=np.zeros((n,nr),dtype=int)
        for si in np.unique(idx):
            ix=np.flatnonzero(idx==si);members=np.flatnonzero(sub.MASKS[si]);observed=raw[ix,:,:,:3][:,:,members,:].copy()
            cm,cr=choose_subset_only(observed,w);subsetchoice[ix]=members[cm];repeatsub[ix]=members[cr]
            # Perturb all unexecuted metrics; deployment interface stays identical.
            altered=raw[ix,:,:,:3].copy();altered[:,:,~sub.MASKS[si],:]=1e99
            cm2,cr2=choose_subset_only(altered[:,:,members,:],w)
            assert np.array_equal(cm,cm2) and np.array_equal(cr,cr2)
            checks['selected_only_checks']+=len(ix)*nr
        rt=w[3]*((raw[:,:,:,3]*mask[:,None,:]).sum(2)-lo[:,:,0,3])/den[:,:,0,3]
        cum=(raw[:,:,:,3]*mask[:,None,:]).sum(2)
        full_byrepeat=rz[ii[:,None],ri,fullchoice[:,None],:3]@w[:3]+rt
        sub_byrepeat=rz[ii[:,None],ri,subsetchoice[:,None],:3]@w[:3]+rt
        rf_byrepeat=(rz@w)[ii[:,None],ri,rfi[:,None]]
        repfullcost=rz[ii[:,None],ri,repeatfull,:3]@w[:3]+rt
        repsubcost=rz[ii[:,None],ri,repeatsub,:3]@w[:3]+rt
        assert np.allclose(full,full_byrepeat.mean(1),atol=1e-10,rtol=0)
        assert np.allclose(seconds[ii,idx],cum.mean(1),atol=1e-10,rtol=0)
        maxerr=max(maxerr,abs(single.mean()-old[group,wi,'rf32']),abs(full.mean()-old[group,wi,'subset_model']))
        assert maxerr<1e-9,('baseline mismatch',group,wi,maxerr)
        for protocol,fc,sc,fchoice,schoice in [('original_mean_first',full_byrepeat,sub_byrepeat,np.broadcast_to(fullchoice[:,None],(n,nr)),np.broadcast_to(subsetchoice[:,None],(n,nr))),('repeat_first',repfullcost,repsubcost,repeatfull,repeatsub)]:
            assert np.all(sc.mean(1)>=fc.mean(1)-1e-10)
            if protocol=='repeat_first':assert np.all(sc>=fc-1e-10)
            assert np.allclose(sc[count==1],fc[count==1],atol=1e-12,rtol=0)
            same=fchoice==schoice
            for method,v in [('SingleMapper',single),('MultiMapper (Full)',fc.mean(1)),('MultiMapper (Subset)',sc.mean(1)),('SABRE',sabre),('Oracle',oracle)]:
                rows.append(dict(protocol=protocol,dataset=group,objective=obj,weight_id=wi,method=method,cost=float(v.mean()),oracle=float(oracle.mean()),sabre=float(sabre.mean()),agreement_all=float(same.mean()),agreement_multi=float(same[count>1].mean()) if (count>1).any() else None,agree_multi_count=int(same[count>1].sum()),multi_count=int((count>1).sum()*nr)))
            for i,c in enumerate(cases):
                for r in range(nr):
                    d=dict(protocol=protocol,instance_id=c['instance_id'],circuit_id=c['circuit_id'],backend=c['backend'],weight_id=wi,repeat=r,subset_mask=int(idx[i]+1),mapper_count=int(count[i]),single_mapper=ctx.mappers[rfi[i]],full_mapper=ctx.mappers[fchoice[i,r]],subset_mapper=ctx.mappers[schoice[i,r]],single_cost=float(rf_byrepeat[i,r]),full_cost=float(fc[i,r]),subset_cost=float(sc[i,r]),cumulative_runtime_s=float(cum[i,r]))
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(d));writer.writeheader()
                    writer.writerow(d)
        if wi%25==0 or wi==4:print(group,wi,'baseline error',maxerr,flush=True)
    f.close()
    save('per_weight.csv',rows)
summary=[];diagnostics=[]
for protocol in ['original_mean_first','repeat_first']:
 for group in ['synthetic','qasm','transfer']:
  for obj in ['equal','mixed']:
   base=[r for r in rows if r['protocol']==protocol and r['dataset']==group and r['objective']==obj];costs={}
   for method in ['SingleMapper','MultiMapper (Full)','MultiMapper (Subset)','SABRE','Oracle']:
    rs=[r for r in base if r['method']==method];cost=float(np.mean([r['cost'] for r in rs]));oracle=float(np.mean([r['oracle'] for r in rs]));sabre=float(np.mean([r['sabre'] for r in rs]));closure=100*(sabre-cost)/(sabre-oracle);costs[method]=cost
    summary.append(dict(protocol=protocol,dataset=group,objective=obj,method=method,cost=cost,regret=cost-oracle,closure_percent=closure))
   rs=[r for r in base if r['method']=='MultiMapper (Subset)'];full=costs['MultiMapper (Full)'];ss=costs['MultiMapper (Subset)']
   diagnostics.append(dict(protocol=protocol,dataset=group,objective=obj,subset_cost_increase_percent=100*(ss/full-1),closure_drop_pp=100*(ss-full)/(sabre-oracle),reduction_vs_single_percent=100*(1-ss/costs['SingleMapper']),reduction_vs_sabre_percent=100*(1-ss/sabre),agreement_all_percent=100*np.mean([r['agreement_all'] for r in rs]),agreement_multi_percent=100*sum(r['agree_multi_count'] for r in rs)/sum(r['multi_count'] for r in rs)))
save('summary.csv',summary);save('diagnostics.csv',diagnostics);save('weights.csv',[dict(weight_id=i,**dict(zip(ctx.metrics,w))) for i,w in enumerate(weights) if i>=4])
assert all(sha256(Path(p))==h for p,h in provenance.items())
(out/'audit.json').write_text(json.dumps(dict(baseline_max_absolute_error=maxerr,checks=checks,filter_audit=sub.FILTER_AUDIT,provenance=provenance,protocol_difference='Original chooses after averaging per-repeat normalized metrics. repeat_first chooses independently each repeat. Oracle retained unchanged in both; repeat_first Full is NOT the original evaluation.',floor=floor,mappers=ctx.mappers),indent=2))
for protocol in ['original_mean_first','repeat_first']:
 for metric,title in [('cost','Mean objective cost'),('closure_percent','Oracle-gap closure')]:
  lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{'+title+'.}',r'\small',r'\setlength{\tabcolsep}{2pt}',r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrr@{}}',r'\toprule',r'Weights & Method & Synthetic & QASMBench & Held-out \\',r'\midrule']
  for obj in ['equal','mixed']:
   for mi,method in enumerate(['SingleMapper','MultiMapper (Full)','MultiMapper (Subset)']):
    vals=[next(r[metric] for r in summary if r['protocol']==protocol and r['dataset']==g and r['objective']==obj and r['method']==method) for g in ['synthetic','qasm','transfer']]
    fmt=[f'{v:.5f}' if metric=='cost' else f'{v:.2f}'+r'\%' for v in vals];lines.append(' & '.join([obj.title() if mi==0 else '',method]+fmt)+r' \\')
   if obj=='equal':lines.append(r'\midrule')
  lines += [r'\bottomrule',r'\end{tabular*}',r'\end{table}']
  (out/f'{protocol}_{metric}.tex').write_text('\n'.join(lines)+'\n')
print(json.dumps(diagnostics,indent=2),flush=True)
