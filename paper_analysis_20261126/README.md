# Paper evaluation statistics

These exports retain the original complete-success filtering and normalization. No mapper executions are repeated by these analysis scripts.

- `per_weight_backend.csv`: per-weight, per-backend costs, regret, quality and cumulative mapper time.
- `performance_summary.csv`: aggregated costs and oracle-gap closure relative to the best fixed mapper.
- `oracle_winners.csv`: mapper win frequencies.
- `historical_feature_latency.csv`: cached feature-stage timings.
- `metadata.json`: collection settings and model hashes.
- `timing_matched/`: current decision-time measurements, circuit-size counts and decision/mapping ratios. The obsolete one-CPU measurements have been removed.

Run from the repository environment after downloading the release artifacts:

```bash
python paper_analysis_20261126/collect.py
python paper_analysis_20261126/summarize.py
```

For decision timing, allocate **2 CPUs and 8 GB RAM** on a compute node, matching the mapper resource configuration:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=2
python paper_analysis_20261126/timing_matched/measure.py
```

The timing script measures warm single-instance inference including model preprocessing and decision selection. Feature extraction, model loading and file access are outside that boundary. Mapping times are historical cached measurements; ratios compare matched resource limits, not simultaneous measurements on an identical processor. Mixed mapping means cover all 100 evaluation weights; latency uses predetermined rotating weights. `summary.csv` reports ratios of means by QASMBench size and backend group.

Machine identifiers, absolute paths and completed job logs are omitted from this public export. The abandoned factorized experiment is not part of the released method.
