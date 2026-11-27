Top-k ablation

Methods:
SingleMapper: lowest RF32 predicted weighted cost.
Top-2 / Top-3: execute the first 2 / 3 mappers in the same ranking.
Matched Top-k: use MultiMapper's per-instance subset cardinality, but select the top k members of SingleMapper's ranking. This is a diagnostic baseline, not an independently deployed policy; its inference overhead is not included in cached mapper runtimes.
MultiMapper: unchanged trained 15-subset cost model.

Protocol: identical complete-success filtering, 3 cached repetitions, original normalization, best retained output, all selected mapper execution time charged. Equal weights plus the same 100 mixed vectors. No retraining or mapper reruns. Synthetic n=5826; QASMBench n=255; held-out n=255.

Validation: SingleMapper and MultiMapper costs, regret, runtimes and closure match published aggregates to 1e-8. Per-instance counts match for Matched Top-k and MultiMapper. Closure uses aggregate best fixed mapper (SABRE) and aggregate oracle, not mean per-weight closure. Negative closure means worse aggregate cost than SABRE.

Files: summary.csv (aggregate results), per_weight.csv (per-weight results), metadata.json (models and audit), evaluate_topk.py (reproduction), summarize.py, report.txt, topk_table.tex.
Run evaluate_topk.py with the project root as its positional argument, in the original model environment.

Reproduce from the repository root:

    python experiments/topk_ablation/evaluate_topk.py . --output results/reproduced_topk

Requires release cache and RF32 artifacts, plus the included MultiMapper model and original Python dependencies. The output directory must not already exist. Published results are not overwritten. See paper_topk.tex for the paper paragraph and table.
