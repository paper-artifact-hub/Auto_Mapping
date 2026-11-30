Offline subset-normalization experiment

Frozen SingleMapper and MultiMapper; no training, feature extraction or mapper execution.
Inputs: original read-only SQLite cache, frozen sequence22.joblib, frozen subset_complete.joblib,
original project configuration/catalog and subset_complete/weights.csv reference results.
Python dependencies exactly match repository configs/requirements.txt.

Run from repository root (after downloading original release cache and RF32 model):
python experiments/subset_normalization/run.py --repo . --cache cache/data.db --rf models/sequence22.joblib --out experiments/subset_normalization/reproduced

Install dependencies from configs/requirements.txt. The output directory must not already exist.
Original inputs are hashed before and after. Published summaries are in results/.
Instance-level results (compressed CSV, about117 MB total) are available at:
https://github.com/paper-artifact-hub/Auto_Mapping/releases/download/v1.0.0/subset-normalization-instance-results-20261130.zip
The attachment supplements the existing release; its original assets are unchanged.
Extract instance files alongside the summaries if needed. They are omitted from Git to keep it compact.

IMPORTANT PROTOCOL DIFFERENCE
core.Context.normalized normalizes each repetition over all four mappers, then averages the three repetitions.
subset_complete.costs chooses the returned mapper AFTER this average. It does not choose separately each repetition.
Accordingly two clearly separated protocols are calculated:
1. original_mean_first: reproduces published Full and Single costs. Subset normalizes each repetition within
   executed members, averages these normalized quality scores, then chooses one output in fixed mapper order.
2. repeat_first: selects Full and Subset outputs independently in each repetition, scores each locked output
   and only then averages. Full in this protocol is a sensitivity analysis, NOT the published Full result.
Both retain the original SingleMapper choice, subset prediction, weights, filtering and original oracle baseline.
Do not combine original_mean_first Full with repeat_first Subset to claim the latter is always worse.

Subset selection function receives only selected raw quality metrics (N x repeats x selected_members x 3).
Its denominator is max(selected_max-selected_min,1e-12); weights are not renormalized.
Mapper order: basic, sabre, tket, ai. np.argmin resolves exact ties by this order.
Single-member subsets necessarily return that mapper.
Original-protocol Full reconstructs the exact time-inclusive candidate scores and argmin of subset_complete.costs. Repeat-first Full minimizes the per-repeat full-normalized quality score.

Scoring, independently each repetition:
quality = sum_j w_j*(raw_quality_j - full_min_j)/max(full_range_j,1e-12)
runtime = w_t*(SUM(selected raw pipeline_s) - full_min_time)/max(full_range_time,1e-12)
The retained output is locked before scoring. No reselection during scoring.
This subtracts the full minimum time ONCE, not once per mapper.
All successful-mapper filtering excludes a circuit SHA from the group if any mapper/repeat/backend fails.
Evaluation weights: original equal index4, original100 Dirichlet vectors indices5..104.
Mixed summary is mean cost across weights and instances; closure is ratio of aggregate gaps, not mean closure.
Oracle and SABRE are original averaged-repeat costs.

Files in results/:
summary.csv: cost/regret/closure for all methods, two protocols, three groups, equal/mixed.
per_weight.csv: each of the101 weight vectors separately.
diagnostics.csv: cost increases, closure loss, improvement vs Single/SABRE, agreement rates.
*_instances.csv.gz: per-instance, per-weight, per-repeat locked choices and scored costs.
weights.csv: unchanged weights.
*_cost.tex and *_closure_percent.tex: single-column htbp paper tables.
audit.json: reproduction error, assertions, filters, hashes, fixed order and normalization floor.
Agreement_multi pools decisions with subset size>1, rather than averaging per-weight conditional rates.
For original_mean_first the same retained mapper is used in all three repeats, so repeating its agreement
three times leaves the rate unchanged. For repeat_first each repetition is an independent output decision.
