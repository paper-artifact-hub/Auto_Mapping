# Subset model: original normalization, complete-success circuits

This supersedes the fixed-training-median subset experiment. Quality normalization, time normalization, failure penalty and normalization floor are taken directly from core.Context.normalized and remain unchanged.

For returning mapper j from executed subset S, the objective is:

    original_weighted_score(j)
    + w_time * mean_over_repeats(sum(runtime(k) for k in S except j) / original_time_range)

Choose the returned mapper with smallest resulting objective. Successful execution runtime uses the original fourth cached metric. Failed executions use pipeline time where present, otherwise worker wall time. The returned mapper keeps its original failure penalty. Each original time range is computed from the successful four-mapper records in the same repeat and uses the original 1e-12 floor.

For successful calls this is exactly (sum(executed runtime)-original minimum runtime)/original range, plus the unchanged weighted quality. The minimum is subtracted once. Singleton scores and oracle scores are asserted identical to the original scoring, for every evaluation weight and instance. Extra costs are nonnegative, so an oracle singleton still attains the best possible result. No median scales or bounded quality transforms are used.

The original normalized scores are averaged across repeats before choosing the returned mapper, matching the old evaluation convention. The old fixed25 trigger mask is retained, but its reported total cost now includes extra execution time. Therefore its new charged score is not expected to equal its previous uncharged score; RF32 and Sabre are expected to match exactly.

Same 32 features and 4 weights, 15 independent small regressors, 16 training weight vectors, fixed parameters. Only original training circuits are used. No test-based selection. Test sets previously inspected, hence exploratory. Mapping-time replay excludes features, inference and scheduling overhead. No new mapper executions.

    python work/subset_complete.py train --jobs 8
    python work/subset_complete.py evaluate --jobs 8

Outputs: models/subset_complete.joblib and results/subset_complete/. The earlier results/subset/ uses a different normalization and must not be used for this requested comparison.

## Complete-success circuit filter

Before training or evaluation, examine all cached mapper executions for the requested group. If any mapper fails or times out in any repeat/backend, exclude every case with the same circuit SHA256 within that group. Train, val, synthetic, QASM and transfer are filtered independently. Both RF32 and all new/baseline models are evaluated on exactly the same retained cases. Recompute the fixed25 trigger count on that population. RF32 and released25 models are never retrained or modified.

filter_audit.json records the original/retained counts, excluded hashes and failing runs. Aggregate metrics are conditional on all mappers succeeding; they do not measure robustness to failure and may differ from previously published aggregates due to changed population. Existing singletons and oracle equality assertions remain active for every retained instance and weight.
