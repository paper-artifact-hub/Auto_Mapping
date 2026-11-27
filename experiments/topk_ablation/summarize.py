from pathlib import Path
import csv,json
p=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(p/'summary.csv')))
methods=['SingleMapper','Top-2','Top-3','Matched Top-k','MultiMapper']
def get(d,o,m):return next(r for r in rows if r['dataset']==d and r['objective']==o and r['method']==m)
names={'synthetic':'Synthetic','qasm':'QASMBench','transfer':'Held-out backends'}
lines=['Top-k ablation: cache-only evaluation','', 'Oracle-gap closure (%)','Dataset | Weights | '+' | '.join(methods)]
for d in names:
 for o in ['equal','mixed']:
  lines.append(names[d]+' | '+o+' | '+' | '.join(f'{float(get(d,o,m)["closure_percent"]):.2f}' for m in methods))
lines+=['','QASMBench details','Weights | Method | Regret | Mapping(s) | Mean mapper count']
for o in ['equal','mixed']:
 for m in methods:
  r=get('qasm',o,m);lines.append(f'{o} | {m} | {float(r["regret"]):.5f} | {float(r["mapping_s"]):.4f} | {float(r["mean_mappers"]):.3f}')
lines+=['','Matched-count comparison (MultiMapper relative to Matched Top-k):']
for d in names:
 for o in ['equal','mixed']:
  a=get(d,o,'Matched Top-k');b=get(d,o,'MultiMapper');lines.append(f'{names[d]} / {o}: cost reduction {100*(1-float(b["cost"])/float(a["cost"])):.2f}%; runtime change {100*(float(b["mapping_s"])/float(a["mapping_s"])-1):+.2f}%; identical subsets {100*float(a["same_subset_as_multi"]):.2f}%')
(p/'report.txt').write_text('\n'.join(lines)+'\n')
tex=r'''\begin{table*}[t]
\centering
\caption{Oracle-gap closure (\%) for ranking-based and learned subset selection. Matched Top-$k$ uses the same per-instance mapper count as MultiMapper.}
\label{tab:topk_ablation}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrr}
\toprule
Dataset & Weights & SingleMapper & Top-2 & Top-3 & Matched Top-$k$ & MultiMapper \\
\midrule
'''
for d in names:
 for o in ['equal','mixed']:
  tex+=names[d]+' & '+o.title()+' & '+' & '.join(f'{float(get(d,o,m)["closure_percent"]):.2f}' for m in methods)+r' \\'+'\n'
tex+=r'\bottomrule\end{tabular}\end{table*}'+'\n'
(p/'topk_table.tex').write_text(tex)
print('\n'.join(lines))
