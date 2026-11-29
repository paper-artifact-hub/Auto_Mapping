Feature extraction and inference overhead experiment

Purpose
Measure new-circuit selector overhead using the original frozen models and test
population, and recompute the original offline J after charging that overhead.
No training, mapper rerun, normalization change, or paper modification.

Timing
All retained QASM and transfer test instances, three repetitions each.
Each request rereads and parses its QASM, computes the original 24 features and
the four calibration-path plus four sequence features, and then runs one-instance
inference. Parsing is shared within the selector, rather than repeating it for
each feature family. Features must match the original cached 32-vector within
rtol=1e-12, atol=1e-10. Both selectors are measured at equal weights and at three
rotating mixed weights, matching the original timing approach. The derived mixed
costs average all 100 original evaluation weights, using the measured mean mixed
inference overhead for each instance. Feature extraction is shared conceptually
between the two alternative methods; each is separately charged the full cost.
30 warmup inference calls, single numerical thread, RF n_jobs=1, Rayon threads=2,
Slurm 2CPU/8GB allocation. QASM feature values are freshly computed every request;
OS file caching and loaded libraries are warm, so this is not cold disk latency.

Reusable state
Backend construction/snapshot verification, shortest paths, calibration routes,
and sequence topology tables are initialized once per backend and timed separately.
The original RF and MultiMapper model loading are also timed separately. These
are not added anew to every warm request. Initial imports/interpreter startup,
scheduler/queueing, and worker launch overhead are outside this experiment.

Cost accounting
Keep original per-instance/per-repeat mapper ranges and original quality-output
choices. Let h_i be mean feature extraction + mean inference latency for instance
i and the appropriate objective group. Recompute:
 J_with_overhead = J_original + w_time * h_i * mean_r(1/runtime_range_ir).
Do not recompute normalization bounds from the methods' augmented runtime.
Do not subtract milliseconds from normalized objective percentages.
Original mapper pipeline_s already includes the mapper worker's own parsing.
Those parses remain charged; the additional selector parse is not removed.
Fixed SABRE has no learned feature/inference stage and keeps its cached cost.
The original oracle remains a theoretical mapping-only reference.

Interpretation limits
This is fresh feature/inference timing combined with historical cached mapper
outcomes. It is NOT an actual end-to-end deployed implementation or a solution
to the previously identified unknown normalization-scale problem. Actual mapper
execution, dispatch, and output retention are not rerun. CPU resources match the
historical allocation, but physical nodes and timings can differ. Statistical
intervals resample circuit SHA groups (all associated backends/weights together),
2000 paired bootstrap draws, and do not cover variability across machine runs.

Outputs
summary.csv: original/augmented costs, cost reductions and oracle-gap closure.
latency_summary.csv: mean,median,P95 feature and decision times, by circuit size.
*_timing_raw.csv and *_timing.npz: all raw measurements and original time scales.
per_weight.csv: results for every original equal/mixed weight configuration.
cluster_ci.csv: paired cost-difference uncertainty by circuit cluster.
case_costs.npz: instance-level aggregate values.
metadata.json: hashes, exact feature/baseline checks, machine and protocol.

Reproduction (Linux, existing release models and cache required)
  python experiments/feature_overhead/run.py
Rebuild QASM/transfer aggregates from saved timings:
  python experiments/feature_overhead/finalize_qasm.py
This release contains completed QASM/transfer measurements only.
Historical provenance hashes refer to scripts before publication-path cleanup.
