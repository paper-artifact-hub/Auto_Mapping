AutoMapping deployment range prediction experiment

Scope
Frozen original SingleMapper and MultiMapper. Three auxiliary gradient boosting
regressors predict the four-mapper ranges of native two-qubit count, depth and
negative-log error proxy from the existing 32 pre-mapping features. Training uses
only the original complete-success training split and original domain weights.
The auxiliary models have one preset configuration, with no validation/test search.
No global normalization replacement and no mapper reruns.

Deploy-time information
The subset is selected by the original MultiMapper. After running that subset,
retain the output minimizing sum_j weight_j * raw_metric_j / predicted_range_j.
Only executed mapper outcomes are inputs. Subtracting minima cancels in ranking;
subset runtime has already been incurred and is common to candidate outputs.
Predicted ranges are floored at the original 1e-12. Predictions are not clipped
using full-cache ranges. The full cache is used for evaluation labels only.

Evaluation
The original objective, true per-instance and per-repeat normalization, original
success filter, original test instances and original weights are retained.
per_weight.csv and summary.csv preserve the original paper's selection after
averaging normalized metrics across repeats. To rank with estimated ranges the
corresponding selected-only raw quality metrics are averaged across repeats.
per_repeat.csv separately evaluates retention independently for each repetition,
which corresponds to one execution at deployment. For that sensitivity comparison,
the ideal true-range output is also selected independently for each repetition.
These two reference protocols should not be mixed in reporting.

Metrics
Added regret = predicted-range MultiMapper cost minus true-range MultiMapper cost,
with subset selection held fixed. Final regret is measured relative to the same
original singleton oracle. Any predicted-range output loss is nonnegative.
cluster_ci.csv contains paired 95% bootstrap intervals, resampling whole circuit
SHA groups (all backend instances together), 2000 samples, fixed seed.
They reflect this fixed fitted model and filtered test population, not training
randomness, mapper reruns, or uncertainty across new circuit distributions.
Warm auxiliary inference latency is measured separately and is not added to the
historical normalized objective J. It excludes feature extraction and mapper work.

Reproduction
Use the original project and cache with its dependencies. Run on a compute node:
python run.py --root /path/to/AutoMapping --jobs 8
Outputs are written beside run.py. Preserve a previous run before rerunning.
All parent source/model SHA256 values, split checks, software version, cache filter
and exact original-baseline reproduction error appear in report.json.

Historical provenance hashes refer to the original run before publication-path cleanup. This auxiliary experiment does not replace the main models or main evaluation protocol.
