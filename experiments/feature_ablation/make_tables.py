from pathlib import Path
import csv
p=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(p/'summary.csv')))
b=chr(92); tables=[]
variants=['base24','base_path28','base_sequence28','full32']
names=['Base (24)','+ Path (28)','+ Sequence (28)','Full (32)']
for model in ['SingleMapper','MultiMapper']:
 lines=[b+'begin{table}[htbp]',b+'centering',b+'caption{Feature ablation for '+model+' (closure, '+b+'%).}',b+'label{tab:features_'+model.lower()+'}',b+'small',b+'setlength{'+b+'tabcolsep}{2pt}',b+'begin{tabular*}{'+b+'columnwidth}{@{'+b+'extracolsep{'+b+'fill}}lrrr@{}}',b+'toprule','Features & Synthetic & QASMBench & Held-out '+b*2]
 for obj in ['equal','mixed']:
  lines += [b+'midrule',b+'multicolumn{4}{c}{'+obj.title()+' weights} '+b*2,b+'midrule']
  for v,n in zip(variants,names):
   vals=[next(float(r['closure']) for r in rows if (r['variant'],r['model'],r['dataset'],r['objective'])==(v,model,d,obj)) for d in ['synthetic','qasm','transfer']]
   lines.append(n+' & '+' & '.join(f'{x:.2f}' for x in vals)+' '+b*2)
 lines += [b+'bottomrule',b+'end{tabular*}',b+'end{table}']
 tables.append('\n'.join(lines))
(p/'feature_tables.tex').write_text('\n\n'.join(tables)+'\n')
