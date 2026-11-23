"""Read-only cached evaluation of released RF32 and the fixed 25% gate."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from core import new_output, sha256, query, label, sample_weights, save_csv

def evaluate_rf(ctx, group):
    import numpy as np
    cases, features, costs, failures = ctx.dataset(group)
    artifact = ctx.artifact(ctx.cfg['test']['n_jobs'])
    estimate = ctx.predict(artifact,features)
    weights = ctx.weights(); nmetrics = len(ctx.metrics)
    path = lambda key:ctx.path('evaluations',group,key)
    for key in ['summary','report','weights','predictions']:
        path(key).parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(path('weights'),weights,delimiter=',',header=','.join(ctx.metrics),comments='')
    groups = {'single_objective':list(range(nmetrics)), 'equal_weight':[nmetrics], 'mixed_weights':list(range(nmetrics+1,len(weights)))}
    backends = np.array([c['backend'] for c in cases]); ids = np.arange(len(cases)); methods = ctx.mappers+['rf']
    values = {m:[] for m in methods}; fieldnames = ['instance_id','circuit_id','backend','weight_id','method','selected_mapper','cost','oracle_cost','regret','failure_rate']
    output = path('predictions').open('w',newline='') if ctx.cfg['test']['write_predictions'] else None
    writer = csv.DictWriter(output,fieldnames=fieldnames) if output else None
    if writer:writer.writeheader()
    try:
        for wi,w in enumerate(weights):
            actual = (costs*w[None,None,:]).sum(2); oracle = actual.min(1)
            chosen = {m:np.full(len(cases),i,dtype=int) for i,m in enumerate(ctx.mappers)}
            chosen['rf'] = (estimate*w[None,None,:]).sum(2).argmin(1)
            for method,pred in chosen.items():
                selected = actual[ids,pred]; fail = failures[ids,pred]
                values[method].append((selected,selected-oracle,fail,pred))
                if writer:
                    writer.writerows({'instance_id':c['instance_id'],'circuit_id':c['circuit_id'],'backend':c['backend'],'weight_id':wi,'method':method,'selected_mapper':ctx.mappers[pred[i]],'cost':float(selected[i]),'oracle_cost':float(oracle[i]),'regret':float(selected[i]-oracle[i]),'failure_rate':float(fail[i])} for i,c in enumerate(cases))
    finally:
        if output:output.close()
    summary=[]
    for backend in ['all']+sorted(set(backends)):
        mask = np.ones(len(cases),dtype=bool) if backend=='all' else backends==backend
        for label,wids in groups.items():
            for method in methods:
                rows = [values[method][i] for i in wids]
                if not rows:continue
                chosen = np.concatenate([r[3][mask] for r in rows])
                shares = np.bincount(chosen,minlength=len(ctx.mappers))/len(chosen)
                summary.append({'backend':backend,'weight_group':label,'method':method,'mean_regret':float(np.mean([r[1][mask] for r in rows])),'mean_cost':float(np.mean([r[0][mask] for r in rows])),'selected_failure_rate':float(np.mean([r[2][mask] for r in rows])),'selection_share':dict(zip(ctx.mappers,shares.tolist()))})
    ctx.save(path('summary'),summary)
    text=[f'{group}: {len(set(c["circuit_id"] for c in cases))} circuits, {len(cases)} circuit/backend instances',f'RF seed={artifact["seed"]}; {len(weights)} weights', 'Regret 包含失败惩罚，不代表原始物理指标的百分比。']
    for label in groups:
        text.append('\n'+label)
        for r in summary:
            if r['backend']=='all' and r['weight_group']==label:
                text.append(f'{r["method"]:10s} regret={r["mean_regret"]:.6f} failure={r["selected_failure_rate"]:.2%}')
    report='\n'.join(text)+'\n';path('report').write_text(report)
    print(report,flush=True);print(group.upper()+' TEST COMPLETE',flush=True)


def top(score, k):
    mask = np.zeros(len(score), bool)
    mask[np.argsort(-score, kind='stable')[:k]] = True
    return mask


def evaluate_gate(ctx, groups, prefix, jobs):
    opt = dict(ctx.cfg['gate'], groups=groups)
    ctx.cfg['data']['addon']['validation_prefix'] = 10**12
    art = ctx.artifact(jobs)
    bundle = joblib.load(ctx.path('gate_model'))
    model_sha = sha256(ctx.path('model'))
    if bundle['rf_sha256'] != model_sha:
        raise ValueError('Gate was trained for a different RF32 file')
    model = bundle['model']
    if model.n_features_in_ != 60 or art['model'].n_features_in_ != 32:
        raise ValueError('Expected RF32 and 60-input gate')
    expected = 'max(0, original_weighted_cost_top1-original_weighted_cost_top2)'
    if bundle.get('target') != expected or bundle.get('target_transform') != 'log1p':
        raise ValueError('Expected the original-objective aligned gate')
    if opt['budget'] != .25:
        raise ValueError('The released experiment uses a fixed 25% budget')
    note=('Original per-instance normalization and failure penalties, frozen RF32, fixed predicted top2, fixed budget. '
          'Aligned gate trained only on circuit-grouped OOF training predictions. Same gate capacity/target transform as previous gate. '
          'Evaluation uses the ORIGINAL regret. No test-driven threshold selection. '
          'true_best is hindsight and not deployable. Extra compilation time is NOT charged; '
          'original costs still include selected-mapper pipeline time. All-four-mapper normalization remains an offline limitation. '
          'Validation uses all base/addon validation circuits, equal domain weighting. Test results are exploratory after repeated development.')
    lines=[note];summaries=[];detail=[]
    for group in opt['groups']:
        print('EVALUATE '+group,flush=True)
        cases,x,cost,_=ctx.dataset(group);pred=ctx.predict(art,x)
        n=len(cases);k=int(n*opt['budget']);ii=np.arange(n)
        mass=sample_weights(cases,ctx.cfg['train']['domain_weights']) if group=='val' else np.ones(n)/n
        weights=ctx.weights(validation=group=='val');rows=[]
        for wi,w in enumerate(weights):
            f,a,b,gap=query(x,pred,w)
            estimate=np.maximum(np.expm1(model.predict(f)),0)
            score=np.einsum('nmk,k->nm',cost,w);oracle=score.min(1)
            one=score[ii,a]-oracle;gain=label(cost,a,b,w)
            sb=float(mass@(score[:,ctx.mappers.index('sabre')]-oracle))
            masks={'rf32':np.zeros(n,bool),'rule25':top(-gap,k),'aligned25':top(estimate,k),
                   'random25':np.full(n,k/n),'true_best25':top(mass*gain,k),'always_two':np.ones(n,bool)}
            ideal=float(mass@(gain*masks['true_best25']))
            for name,mask in masks.items():
                captured=float(mass@(gain*mask))
                row=dict(dataset=group,objective='single' if wi<4 else 'equal' if wi==4 else 'mixed',weight_id=wi,method=name,
                         regret=float(mass@one)-captured,sabre_regret=sb,captured_gain=captured,ideal_gain=ideal,trigger=float(np.mean(mask)))
                rows.append(row);detail.append(row)
            if wi%25==0:print(f'{group}: weight {wi+1}/{len(weights)}',flush=True)
        for obj in ['single','equal','mixed']:
            header=f'\n{group} / {obj} / budget={opt["budget"]:.0%}'
            lines.append(header);print(header,flush=True)
            for name in masks:
                rr=[r for r in rows if r['objective']==obj and r['method']==name]
                avg={key:float(np.mean([r[key] for r in rr])) for key in ['regret','sabre_regret','captured_gain','ideal_gain','trigger']}
                cl=100*(1-avg['regret']/avg['sabre_regret']) if avg['sabre_regret']>1e-12 else None
                capture=100*avg['captured_gain']/avg['ideal_gain'] if avg['ideal_gain']>1e-12 else None
                summaries.append(dict(dataset=group,objective=obj,method=name,**avg,closure_percent=cl,budget_gain_capture_percent=capture))
                line=f'{name:14s} regret={avg["regret"]:.6f} closure={cl:.2f}% trigger={avg["trigger"]:.2%} capture={capture:.2f}%' if cl is not None and capture is not None else f'{name}: {avg}'
                lines.append(line);print(line,flush=True)
    save_csv(Path(str(prefix)+'.csv'),summaries);save_csv(Path(str(prefix)+'_weights.csv'),detail)
    Path(str(prefix)+'.txt').write_text('\n'.join(lines)+'\n')

    ctx.save(Path(str(prefix)+'.json'), dict(note=note, config=opt,
             rf_sha256=model_sha, gate_sha256=sha256(ctx.path('gate_model')), summaries=summaries))
    print('GATE25 EVALUATION COMPLETE', flush=True)


def main(ctx, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['both','rf','gate'], default='both')
    parser.add_argument('--set', choices=['all','val','synthetic','qasm','transfer'], default='all')
    parser.add_argument('--output', default='results/reproduced', help='New output directory')
    parser.add_argument('--rf-model')
    parser.add_argument('--gate-model')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args(argv)
    if args.set == 'val' and args.kind != 'gate':
        parser.error('Validation reporting is available with --kind gate')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.rf_model: ctx.cfg['paths']['model'] = args.rf_model
    if args.gate_model: ctx.cfg['paths']['gate_model'] = args.gate_model
    output = new_output(ctx.root / args.output)
    output.mkdir()
    groups = ['val','synthetic','qasm','transfer'] if args.set == 'all' else [args.set]
    ctx.cfg['test']['n_jobs'] = args.jobs
    ctx.cfg['paths']['evaluations'] = {
        g:{k:str(output/f'rf32_{g}_{suffix}') for k,suffix in
           [('summary','summary.json'),('report','report.txt'),('predictions','predictions.csv'),('weights','weights.csv')]}
        for g in groups}
    with threadpool_limits(limits=args.jobs):
        if args.kind in ('both','rf'):
            for group in groups:
                if group != 'val': evaluate_rf(ctx,group)
        if args.kind in ('both','gate'):
            evaluate_gate(ctx,groups,output/'gate25',args.jobs)
