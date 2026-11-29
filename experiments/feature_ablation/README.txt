Feature ablation
Four variants: base24, base+path28, base+sequence28, full32.
Results cover both model families, three datasets, equal and 100 mixed weights.
Full32 reproduces original mean costs within 3e-17. More features do not
uniformly improve performance; consult all variants in summary.csv.
Run from the repository root with release models/cache installed:
  python experiments/feature_ablation/evaluate.py .
  python experiments/feature_ablation/make_tables.py
Training writes ablation artifacts in this experiment directory.
Historical metadata hashes describe the original run, before publication-path cleanup.
