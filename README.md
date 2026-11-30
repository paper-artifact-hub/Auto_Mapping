# AutoMapping

Reproduce a frozen 32-feature random forest (RF32) and a learned gate that allocates a second mapper call to 25% of a batch. The mapper candidates are `basic`, `sabre`, `tket`, and `ai`. The released RF32 is seed 22; the gate is trained for that exact RF32 artifact.

## Project layout

The original workflow uses one entry point and one configuration; the subset experiment and success audit have standalone commands:

```text
work/
  run.py        Command-line entry: dispatch, prediction, timing, checks, Slurm submission
  core.py       Cache access, original cost normalization, RF prediction, gate inputs
  data.py       Deterministic synthetic circuit generation
  cache.py      Original four mapper implementations and raw 24-feature cache
  features.py   Four calibration-path + four sequence features
  train.py      Separate RF32 and gate training commands
  evaluate.py   Cached RF32 and gate evaluation; never trains
  subset_complete.py  Train/evaluate the complete-success subset model
  audit_success.py    Regenerate mapper success statistics
configs/
  project.json  Experiment parameters and relative paths
  circuits.json, qasm.json, excluded.csv, backends/  Data and calibration provenance
  requirements.txt, mapper.txt, environment.json   Recorded software environment
models/
  sequence22.joblib  Released RF32 (filename retained for provenance)
  align.joblib       Released original-objective 25% gate
  subset_complete.joblib  Current subset cost model (included in Git)
results/
  rf32_*        RF32 and fixed-mapper test results
  gate25*       Gate results and same-budget reference policies
  models.json   Released model hashes and selection provenance
  rf32_train.json  Seed22/32-feature validation training record
  features.json, sequence_features.json, cache.json, check.json  Data audits
cache/data.db   Cached mapper outcomes and all 32 features
dataset/       Synthetic circuits and the selected QASMBench circuits
tests/verify.py  Released-artifact and result regression checks
```

Only `configs/project.json` controls the active experiment. The subset experiment records its parameters separately in models/subset_complete.json.

## Download reproduction artifacts

The repository contains source code, configuration, summary results and the selected QASMBench circuits (with their original license). Large artifacts are in the `v1.0.0` release of this repository. Authenticate with an account that can access this private repository:

```bash
gh release download v1.0.0 --repo paper-artifact-hub/Auto_Mapping --pattern '*.tar.gz' --pattern SHA256SUMS
shasum -a 256 -c SHA256SUMS
tar -xzf models-cache.tar.gz
tar -xzf circuits-details.tar.gz
python tests/verify.py
```

Extract from the repository root. `models-cache.tar.gz` contains both released models and `cache/data.db`; `circuits-details.tar.gz` contains synthetic circuits and per-instance prediction tables. QASMBench files are already in `dataset/qasm/`. The archives preserve relative project paths. Archives are excluded from Git.

## Environment and required artifacts

The recorded environment uses Python 3.11.16. `configs/environment.json` records the library versions actually used. Cached evaluation/training needs the packages in `configs/requirements.txt`:

```bash
python -m pip install -r configs/requirements.txt
python work/run.py --help
```

Mapper regeneration and QASM feature extraction additionally need the recorded Qiskit, TKET, AI-routing and PyTorch dependencies listed in `configs/mapper.txt` and `configs/environment.json`. The full mapper package list is an environment snapshot, not a portable lockfile; platform-specific PyTorch wheels may require the corresponding package index. Do not silently update backend calibration snapshots or mapper versions when reproducing historical results.

Cached reproduction requires `cache/data.db`, `configs/circuits.json`, the backend snapshots, and both released model files. The code repository alone does not reconstruct historical wall-clock timings. These artifacts are provided as release attachments (see above). Load only trusted joblib artifacts.

For QASM feature checks or cache regeneration, supply the circuits at the paths in `configs/circuits.json`. QASMBench provenance and the fixed upstream commit are recorded in `configs/qasm.json`; excluded circuits are recorded in `configs/excluded.csv`. Retain upstream attribution/licensing when distributing third-party circuits. Project code is distributed under the MIT license; third-party circuits retain their original license.

## Reproduce the released results (no training or mapper runs)

From the project root:

```bash
python tests/verify.py
python work/run.py evaluate --output results/reproduced --jobs 8
python tests/verify.py --reproduced results/reproduced
```

Evaluation opens the SQLite cache read-only. The output directory must not already exist, so released reports cannot be overwritten accidentally. `--kind rf` or `--kind gate` evaluates one method family; `--set qasm`, `synthetic`, or `transfer` selects one test set. `--kind gate --set val` evaluates the gate on validation.

`tests/verify.py` checks released model hashes, RF/gate feature counts, parameters, original normalization behavior, fixed-budget tie handling, the cache protocol and split counts. With `--reproduced`, it compares every retained gate weight row and RF summary field to the released reports (absolute tolerance `1e-12`).

To also validate all stored feature signatures and recompute one representative 32-feature vector on each of the six evaluated backends, without running any mapper:

```bash
python tests/verify.py --features
```

## Train new copies explicitly

These commands write new files. They refuse to overwrite existing model paths. They do not update the released checkpoints.

```bash
python work/run.py train rf --output models/reproduced_rf32.joblib --jobs 8
python work/run.py train gate --output models/reproduced_gate25.joblib --jobs 8
```

The second command defaults to the **released** RF32, matching the original gate experiment. To train a gate for the newly trained RF instead:

```bash
python work/run.py train gate --rf-model models/reproduced_rf32.joblib --output models/reproduced_gate_for_rf32.joblib --jobs 8
python work/run.py evaluate --rf-model models/reproduced_rf32.joblib --gate-model models/reproduced_gate_for_rf32.joblib --output results/retrained --jobs 8
```

The evaluator verifies that the gate's stored RF hash matches the selected RF. Library versions, serialization and hardware can affect exact artifacts; a separately trained RF must be paired with its own gate. No full retraining was performed as part of this code-only refactor.

RF32 training retains the original seed22 branch, 32 inputs, RF hyperparameters, domain balancing and log1p/standardization. Gate training retains the original circuit-grouped three-fold OOF procedure, 16 training weights, 60 inputs and one `HistGradientBoostingRegressor`; its target is `log1p(max(C_first - C_second, 0))` under the original score. Training never uses test labels.

## Data and cache regeneration

Existing users should use the completed cache. From scratch, work in a fresh project copy with the released circuit catalog, QASM files and calibration snapshots:

```bash
python work/run.py data
python work/run.py cache --action prepare
python work/run.py cache --action smoke
python work/run.py cache --action run --shard 0 --shards 1
python work/run.py cache --action audit
python work/run.py features --jobs 8
python work/run.py check
```

The mapper run is expensive; on a cluster split it into jobs using `--shard`/`--shards`. `python work/run.py submit` submits the configured prepare/smoke/cache/audit chain to Slurm; feature extraction is a separate subsequent step. Scheduler resources are in `configs/project.json` and are site-specific.

The raw cache stores 24 features. The `extra` and `sequence` tables add four features each; the model-facing loader always assembles 32. Historical feature signature identities are explicitly retained in `feature_cache_version`, because the mathematical definitions are unchanged. If feature definitions change in future, update their version identities and use a separate cache.

Historical caches also contain Kyoto/Cusco cases. The current evaluation groups exclude these two backends, but their snapshots and cache records remain for provenance. Do not run `prepare` over that cache expecting to remove historical cases: the cache builder deliberately refuses to discard them. A fresh cache needs only the configured current groups.

## Score and budget definitions

All four metrics are costs: native two-qubit gate count, depth, negative-log error proxy, and `pipeline_s`. For each circuit/backend/repeat, successful mapper values are min–max normalized independently per metric, using the configured denominator floor. Failed mappers receive cost 2. Repeat-normalized costs are averaged, then weighted by the user's four weights.

Regret is the selected weighted cost minus the best of all four mapper costs. Closure relative to SABRE is `1 - regret_method / regret_SABRE`. Neither quantity is a percentage improvement in physical circuit metrics.

The RF predicts four metrics for each of four mappers; user weights are applied after RF prediction. The gate sees log1p of the 32 features, four weights, 16 RF predictions and two four-way candidate identity encodings (60 inputs). For each dataset and each weight, it selects the `floor(N * 0.25)` highest predicted gains, with stable ordering for ties. Thus the observed trigger rate can be slightly below 25%; this is an offline batch budget, not a calibrated independent online threshold.

Triggered queries choose the better cached **original weighted cost** of the first two RF candidates. The original score includes the selected mapper's time, but does **not** charge the losing mapper's already-spent time. It also uses all-four-mapper normalization. This is a cached selection-quality experiment, not a complete end-to-end runtime/deployment claim. Extra compilation time and model/feature overhead must be reported separately; the gate results do not supply a new full-runtime metric.

Reference policies in `gate25*`: `rule25` uses the RF prediction gap, `random25` is an analytic random-budget expectation, `true_best25` is the hindsight best 25% allocation, and `always_two` runs both candidates everywhere. No extra trained models are required for these controls.

## Data splits and interpretation

- Training: 16,027 circuits / 48,081 circuit-backend instances.
- Validation: 2,015 circuits / 6,045 instances; gate validation includes all base/addon validation cases.
- Synthetic test: 1,958 circuits / 5,874 instances.
- QASM: 87 circuits on Washington, Sherbrooke and Torino / 261 instances.
- Transfer: the same 87 circuits on Brisbane, Osaka and Quebec / 261 instances.
- Test weights: four single objectives, one equal weighting and 100 mixed weights. Validation uses 37 weights.

RF32 seed22 was selected using historical validation. The test sets have been inspected repeatedly during development and are not an untouched final holdout. Kyoto and Cusco were tested and excluded post hoc. The three retained transfer topologies were previously found isomorphic to Sherbrooke; these results do not demonstrate arbitrary-topology generalization. The old RF28 comparisons are archived locally rather than included in the active result tables.

## Other commands

```bash
python work/run.py predict --instance ind_00000__washington --weights 0.25 0.25 0.25 0.25
python work/run.py benchmark
```

`predict` recommends RF32's first two candidates from one cached instance; it does not decide a 25% batch allocation. `benchmark` measures RF loading and single-query prediction/selection, excluding QASM parsing, feature extraction and mapper execution. It writes `results/timing.json` and its query list. `check` scans circuit hashes, split overlap, cache completeness and RF input/output, writing audit reports.

On a Slurm cluster, run training, evaluation, feature checks and timing inside an allocated compute job, not on a login node. Example (after activating your environment):

```bash
sbatch --cpus-per-task=8 --mem=12G --time=00:30:00 --output=results/reproduce-%j.log --wrap='python work/run.py evaluate --output results/reproduced --jobs 8'
```

Use `tail -f results/reproduce-JOBID.log` to follow progress. Training needs a longer resource allocation than cached evaluation; wall time depends on the node and filesystem.

---

## Complete-success mapper subset model

The current additional model, `models/subset_complete.joblib` (about 1.95 MB, included in Git), predicts the costs of all 15 nonempty mapper subsets from the original 32 circuit/backend features and four user weights. It consists of 15 small gradient-boosted regressors. The original RF32 and fixed25 artifacts remain unchanged.

Before training or evaluation, exclude a circuit SHA256 within that data group if **any mapper, backend or repeat fails**. All compared methods use the same retained population. Train/validation/test groups are filtered independently. Training retains 15,910 circuits (47,730 instances); validation 1,988 (5,964); synthetic test 1,942 (5,826); QASM and transfer each 85 (255).

Normalization is unchanged: use the original per-instance, per-repeat min–max values and denominator floor. For an executed subset S returning mapper j, score = original weighted score(j) + time weight × mean over repeats of [sum of the other executed mappers' runtime / original time range]. Choose j minimizing that score. Thus all executed runtimes are charged, the time minimum is subtracted only once, and singleton scores and the oracle remain identical on the same instances. Four-mapper cache knowledge is still required for offline scoring. Earlier `gate25*` reports did **not** charge the extra execution time; do not mix those numbers with this comparison.

SABRE-relative oracle gap closure (%) on the filtered population:

| Dataset | Weights | RF32 | Fixed25 | Subset model |
|---|---|---:|---:|---:|
| Synthetic | Equal | 37.08 | 26.37 | 38.70 |
| Synthetic | Mixed | 40.78 | 38.38 | 59.20 |
| QASM | Equal | 21.75 | 31.78 | 42.34 |
| QASM | Mixed | 26.21 | 31.37 | 54.41 |
| Transfer | Equal | 27.52 | 37.24 | 42.80 |
| Transfer | Mixed | 28.69 | 36.38 | 55.89 |

Equal weights are 25% each; mixed test weights are the original 100 vectors. QASM mapping runtime increases by 58.51% (equal) and 125.86% (mixed) versus RF32. The model is not uniformly better: pure-time closure on QASM is −22.13% versus RF32's 0%. Pure-quality objectives have no time penalty, so near-100% single-objective aggregate closure is not evidence of efficiency. Results exclude failures and feature/inference/scheduling overhead; previously examined test sets remain exploratory.

Reproduce using the release cache and the original models:

```bash
python work/subset_complete.py evaluate --output results/reproduced_subset --jobs 8
python work/subset_complete.py train --model models/retrained_subset.joblib --jobs 8
python work/subset_complete.py evaluate --model models/retrained_subset.joblib --output results/retrained_subset --jobs 8
python work/audit_success.py
```

Training/evaluation refuse to overwrite their model/output targets. Parameters and training weights are recorded in `models/subset_complete.json`. Results, excluded-circuit audit, per-weight costs, selection shares and closure tables are in [`results/subset_complete`](results/subset_complete). Mapper success counts are in [`results/mapper_success`](results/mapper_success). Read the [experiment protocol](results/subset_complete/README.md) for details. Original model/cache downloads in release v1.0.0 remain valid; the new model is distributed directly with the code.

# 中文说明

本项目用于复现固定的32维特征随机森林（RF32），以及一个将第二次 mapper 调用分配给批次中25%实例的学习式门控小模型。候选 mapper 为 `basic`、`sabre`、`tket` 和 `ai`。发布的 RF32 使用随机种子22；小模型针对这一具体 RF32 模型文件训练。

## 项目结构

所有操作使用统一入口和主配置：

```text
work/
  run.py        命令行入口：任务分发、预测、计时、检查和 Slurm 提交
  core.py       缓存读取、原始成本归一化、RF预测及小模型输入构造
  data.py       确定性的合成电路生成
  cache.py      四种mapper原始实现及基础24维特征缓存
  features.py   4个路径校准特征和4个序列特征
  train.py      分别训练RF32与小模型
  evaluate.py   基于缓存评估RF32与小模型，不执行训练
configs/
  project.json  实验参数及相对路径
  circuits.json、qasm.json、excluded.csv、backends/  数据与校准来源
  requirements.txt、mapper.txt、environment.json   实际使用的软件环境
models/
  sequence22.joblib  发布的RF32，保留原文件名以便追溯
  align.joblib       原始评分下的25%预算小模型
results/
  rf32_*        RF32与固定mapper测试结果
  gate25*       小模型及同预算参考策略结果
  models.json   发布模型的哈希和选模记录
  rf32_train.json  seed22、32维特征模型的训练验证记录
  features.json、sequence_features.json、cache.json、check.json  数据检查记录
cache/data.db   mapper结果及全部32维特征的缓存
dataset/        合成电路和选定的QASMBench电路
tests/verify.py  发布文件及结果的一致性检查
backups/        本地历史备份，不包含在发布内容中
```

当前实验仅由 `configs/project.json` 控制。历史比较结果和废弃入口已经归档，不作为当前结果使用。

## 下载复现文件

仓库包含源码、配置、汇总结果，以及附带原许可证的QASMBench电路。较大的文件位于本仓库的 [v1.0.0 Release](https://github.com/paper-artifact-hub/Auto_Mapping/releases/tag/v1.0.0)。当前仓库为私有仓库，需要使用有访问权限的账号登录。

在仓库根目录执行：

```bash
gh release download v1.0.0 --repo paper-artifact-hub/Auto_Mapping --pattern '*.tar.gz' --pattern SHA256SUMS
shasum -a 256 -c SHA256SUMS
tar -xzf models-cache.tar.gz
tar -xzf circuits-details.tar.gz
python tests/verify.py
```

`models-cache.tar.gz` 包含两个发布模型和 `cache/data.db`；`circuits-details.tar.gz` 包含合成电路和逐实例预测结果。QASMBench文件已在仓库的 `dataset/qasm/` 下。压缩包保留项目相对路径，必须在仓库根目录解压；压缩包本身不纳入Git版本管理。

## 环境与必需文件

原实验使用 Python 3.11.16。`configs/environment.json` 记录实际使用的库版本。利用已有缓存进行训练和评估，需要安装 `configs/requirements.txt` 中的依赖：

```bash
python -m pip install -r configs/requirements.txt
python work/run.py --help
```

重新运行mapper或从QASM提取特征，还需要 `configs/mapper.txt` 和 `configs/environment.json` 中记录的Qiskit、TKET、AI-routing及PyTorch依赖。完整依赖列表是环境快照，并非跨平台锁定文件；特定平台的PyTorch安装包可能需要对应的软件源。复现历史结果时，不应擅自更新后端校准快照或mapper版本。

缓存复现需要 `cache/data.db`、`configs/circuits.json`、后端快照和两个发布模型。仅有代码不能重建历史实际运行时间。模型和缓存通过Release附件提供，配置随仓库提供。只加载可信来源的joblib文件。

进行QASM特征检查或重建缓存时，应按 `configs/circuits.json` 中的路径准备电路。QASMBench来源及固定上游提交记录在 `configs/qasm.json`，排除列表在 `configs/excluded.csv`。分发第三方电路时保留原署名及许可。本项目代码采用MIT许可证；第三方电路保留其原有许可证。

## 复现发布结果：不训练、不运行mapper

在项目根目录执行：

```bash
python tests/verify.py
python work/run.py evaluate --output results/reproduced --jobs 8
python tests/verify.py --reproduced results/reproduced
```

评估以只读方式打开SQLite缓存。输出目录必须尚不存在，以避免覆盖发布结果。`--kind rf` 或 `--kind gate` 可单独评估RF或小模型；`--set qasm`、`synthetic`、`transfer` 可指定测试集。使用 `--kind gate --set val` 评估小模型的验证集结果。

`tests/verify.py` 检查模型哈希、输入维数、参数、原始归一化规则、固定预算下的并列排序、缓存协议和数据划分数量。添加 `--reproduced` 后，会逐项比较小模型各权重结果和RF汇总指标，绝对容差为 `1e-12`。

如需检查全部已存特征签名，并在六个评估后端各重算一个代表性32维特征向量，执行：

```bash
python tests/verify.py --features
```

这一检查不会运行mapper。

## 显式训练新模型副本

以下命令写入新文件，拒绝覆盖已有模型路径，不会更新发布的模型：

```bash
python work/run.py train rf --output models/reproduced_rf32.joblib --jobs 8
python work/run.py train gate --output models/reproduced_gate25.joblib --jobs 8
```

第二条命令默认使用**发布的RF32**，与原小模型实验一致。如需针对刚训练的新RF训练配套小模型：

```bash
python work/run.py train gate --rf-model models/reproduced_rf32.joblib --output models/reproduced_gate_for_rf32.joblib --jobs 8
python work/run.py evaluate --rf-model models/reproduced_rf32.joblib --gate-model models/reproduced_gate_for_rf32.joblib --output results/retrained --jobs 8
```

评估器会检查小模型记录的RF哈希是否与选定RF一致。库版本、序列化和硬件可能影响模型文件；单独重训的RF应配套训练小模型。本次代码重构没有执行完整重训。

RF32训练保留原seed22分支、32维输入、RF超参数、数据域平衡以及log1p和标准化处理。小模型保留按电路分组的三折OOF训练流程、16组训练权重、60维输入，以及单个 `HistGradientBoostingRegressor`。其训练目标是原始评分下的 `log1p(max(C_first - C_second, 0))`，训练不使用测试标签。

## 重新生成数据与缓存

已有完整缓存时应直接使用。从零开始时，请在全新的项目副本中准备发布的电路目录、QASM文件和校准快照，然后执行：

```bash
python work/run.py data
python work/run.py cache --action prepare
python work/run.py cache --action smoke
python work/run.py cache --action run --shard 0 --shards 1
python work/run.py cache --action audit
python work/run.py features --jobs 8
python work/run.py check
```

运行mapper开销较大，在集群上可用 `--shard` 和 `--shards` 分片执行。`python work/run.py submit` 会向Slurm提交配置中的prepare、smoke、cache和audit任务链；特征提取需要随后单独执行。调度资源在 `configs/project.json` 中设置，需要根据具体集群调整。

基础缓存保存24维特征，`extra` 和 `sequence` 表分别补充4维，模型读取时统一组合为32维。由于特征数学定义未变，`feature_cache_version` 明确保留历史特征签名标识。未来如修改特征定义，应更新版本标识并使用独立缓存。

历史缓存还包含Kyoto和Cusco实例。当前评估排除这两个后端，但保留快照和缓存记录用于追溯。不要通过在旧缓存上运行 `prepare` 来删除历史实例：缓存构建器会拒绝丢弃它们。新建缓存仅需包含配置中的当前数据组。

## 评分与预算定义

四项指标均为越小越好的成本：原生双比特门数量、深度、负对数错误代理指标，以及 `pipeline_s`。对每个电路、后端和重复运行，分别对成功mapper的各指标进行min–max归一化，并使用配置中的分母下限。失败mapper的成本设为2。各次运行归一化后取平均，再按用户的四项权重加权。

Regret是选中mapper的加权成本与四个mapper中最低加权成本的差值。相对SABRE的gap closure为 `1 - regret_method / regret_SABRE`。这两个指标都不能直接解释为物理电路指标的百分比改善。

RF为四个mapper分别预测四项指标，用户权重在预测后应用。小模型接收32维特征的log1p变换、4个权重、16个RF预测，以及两个候选各自的四维身份编码，共60维输入。对每个数据集、每组权重，选择预测收益最高的 `floor(N * 0.25)` 个实例，并使用稳定排序处理并列分数。因此实际触发率可能略低于25%。这是离线批次调用数量预算，不是经过校准的逐查询在线阈值。

触发后，从RF前两名候选中选择缓存中**原始加权成本**较低的结果。原始评分包含最终选中mapper的时间，但**不累计未选中mapper已经消耗的时间**；归一化也依赖四个mapper的结果。因此，这些结果评估的是缓存中的选择质量，不能作为完整端到端耗时或部署效果的证明。额外编译时间、模型和特征开销应单独报告，小模型结果未提供完整运行时间指标。

`gate25*` 中的参考策略：`rule25` 按RF预测差距触发；`random25` 是同预算随机分配的解析期望；`true_best25` 是事后知道实际收益时的最佳25%分配；`always_two` 对所有实例运行两个候选。这些对照不需要额外训练模型。

## 数据划分与结果解释

- 训练集：16,027个电路，48,081个电路—后端实例。
- 验证集：2,015个电路，6,045个实例；小模型验证包含base和addon的全部验证实例。
- 合成测试集：1,958个电路，5,874个实例。
- QASM：87个电路，运行于Washington、Sherbrooke和Torino，共261个实例。
- 迁移测试：同样87个电路，运行于Brisbane、Osaka和Quebec，共261个实例。
- 测试权重：4组单目标、1组等权和100组混合权重；验证使用37组权重。

RF32 seed22通过历史验证结果选定。测试集在开发过程中被多次查看，不是完全未见的最终留出集。Kyoto和Cusco曾被测试，之后被排除。三个保留的迁移后端拓扑此前检查为与Sherbrooke同构，因此不能据此声称任意拓扑泛化。旧RF28对比不纳入当前结果表。

## 其他命令

```bash
python work/run.py predict --instance ind_00000__washington --weights 0.25 0.25 0.25 0.25
python work/run.py benchmark
```

`predict` 根据单个缓存实例推荐RF32的前两名候选，不执行25%批次预算分配。`benchmark` 测量RF加载和单查询预测、选择耗时，不包括QASM解析、特征提取和mapper运行；写入计时结果及查询列表。计时输出路径由 `configs/project.json` 的 `paths.timing` 指定。`check` 检查电路哈希、划分交叉、缓存完整性及RF输入输出，并写入检查报告。

在Slurm集群上，应在已分配的计算作业中进行训练、评估、特征检查和计时，不要在登录节点运行。激活环境后，可参考：

```bash
sbatch --cpus-per-task=8 --mem=12G --time=00:30:00 --output=results/reproduce-%j.log --wrap='python work/run.py evaluate --output results/reproduced --jobs 8'
```

使用 `tail -f results/reproduce-JOBID.log` 查看进度。训练通常需要比缓存评估更长的资源配额，实际耗时取决于计算节点和文件系统。

Local scheduler settings can be placed in `configs/slurm.local.json` (ignored by Git), using the same keys as `resources.slurm`. Without a partition setting, Slurm uses its default partition.

本地调度参数可写入 `configs/slurm.local.json`（Git忽略此文件），字段与 `resources.slurm` 相同。未指定分区时使用Slurm默认分区。

## 新增：全部mapper成功电路上的组合模型

当前新增模型为 `models/subset_complete.joblib`，约1.95 MB，直接包含在代码仓库中。输入为原32项电路／后端特征及4个用户权重，15个小型梯度提升回归器分别预测15种非空mapper组合的成本，选择预测成本最低的组合。原RF32和固定25%模型保持不变。

**筛选规则：** 在同一数据组内，只要某电路任一后端、任一次重复的任一mapper失败，就按电路SHA256排除该电路的全部实例。训练、验证、各测试组分别筛选；所有方法使用相同保留样本。训练保留15,910个电路／47,730个实例；验证1,988／5,964；合成测试1,942／5,826；QASM和迁移测试各85／255。完整排除清单见 `filter_audit.json`。

**评分规则：** 原逐电路、逐次重复min–max归一化及分母下限不变。返回mapper j时，得分为其原加权得分，再加上“时间权重 × 其他已执行mapper耗时／原时间极差”的重复均值。选择得分最低的返回结果。全部实际执行耗时计入目标，最短时间只减一次；同一实例的单mapper得分和oracle不变。原 `gate25*` 报告未累计额外耗时，不能与新表直接混用。离线归一化依然依赖四个mapper的缓存结果。

相对SABRE的oracle gap closure（%，越高越好）：

| 数据集 | 权重 | RF32 | 固定25% | 新组合模型 |
|---|---|---:|---:|---:|
| 合成测试 | 等权重 | 37.08 | 26.37 | 38.70 |
| 合成测试 | 混合权重 | 40.78 | 38.38 | 59.20 |
| QASM | 等权重 | 21.75 | 31.78 | 42.34 |
| QASM | 混合权重 | 26.21 | 31.37 | 54.41 |
| 迁移测试 | 等权重 | 27.52 | 37.24 | 42.80 |
| 迁移测试 | 混合权重 | 28.69 | 36.38 | 55.89 |

等权重为四项各25%；混合测试采用原100组权重。新模型在QASM等权重、混合权重下耗时分别比RF32增加58.51%、125.86%。并非所有目标都有改善：QASM纯时间目标closure为−22.13%，RF32为0%；纯质量目标不惩罚耗时，不能把单目标汇总接近100%解释为高效率。上述结果只适用于四个mapper均成功的电路，不包含特征提取、模型推理和调度开销；测试集被多次查看，结果仍属于探索性评估。

复现命令：

```bash
python work/subset_complete.py evaluate --output results/reproduced_subset --jobs 8
python work/subset_complete.py train --model models/retrained_subset.joblib --jobs 8
python work/subset_complete.py evaluate --model models/retrained_subset.joblib --output results/retrained_subset --jobs 8
python work/audit_success.py
```

需要先下载原release中的缓存和RF32、固定25%模型。训练和评估拒绝覆盖已有输出。模型训练配置保存在 `models/subset_complete.json`；结果、筛选清单、逐权重得分和closure位于 `results/subset_complete/`；mapper成功率位于 `results/mapper_success/`。新模型直接从当前代码仓库获取，原v1.0.0附件保持不变。

## Paper analysis and decision timing

Current paper statistics and reproducible analysis scripts are in [paper_analysis_20261126](paper_analysis_20261126/README.md). They include per-backend oracle-gap closure and decision-time ratios for small, medium and large QASMBench circuits. Current timing uses 2 CPUs and 8 GB RAM to match the mapper resource configuration; mapper runtimes are reused from the cache.

### 论文统计与决策耗时

当前论文统计与复现脚本见 [paper_analysis_20261126](paper_analysis_20261126/README.md)，包括分后端 oracle-gap closure，以及 QASMBench 小、中、大电路的决策耗时比例。计时使用与 mapper 相同的 2 CPU、8 GB 配置，映射耗时复用缓存。旧版 1 CPU 决策计时与已放弃的新方案不纳入发布内容。

## Additional reproducibility experiments

- [Subset-local output normalization](experiments/subset_normalization/README.txt): frozen-model, cache-only comparison of SingleMapper, MultiMapper (Full), and MultiMapper (Subset). Includes both the original mean-before-selection protocol and a separate per-repeat selection analysis. Under the original protocol, Subset closes 37.90%/52.20% of the QASMBench oracle gap and 38.63%/52.96% on held-out backends (equal/mixed weights). [Tables and CSV](experiments/subset_normalization/results/) · [Instance-level results](https://github.com/paper-artifact-hub/Auto_Mapping/releases/download/v1.0.0/subset-normalization-instance-results-20261130.zip).

- [Feature ablation](experiments/feature_ablation/README.txt): four feature variants for both selectors; full32 reproduces the main results. Additional features do not uniformly improve every setting.
- [Feature and inference overhead](experiments/feature_overhead/README.txt): complete QASMBench and held-out-backend measurements, including fresh parsing and feature extraction. With this overhead charged, MultiMapper closure is 34.90%/50.93% on QASMBench and 36.14%/52.50% on held-out backends (equal/mixed weights).
- [Predicted normalization ranges](experiments/range_predictor/README.txt): an auxiliary train-only range predictor for choosing among executed outputs. QASMBench closure is 33.29%/46.78%; this separate protocol does not replace the main results and is not combined with the overhead experiment.

Scripts and result files are provided in each directory. Download the existing release models and caches before reproduction. Main production models remain unchanged.

### 补充实验

- **子集内归一化**：[实验说明](experiments/subset_normalization/README.txt)与[完整报告](experiments/subset_normalization/REPORT.txt)。不训练模型、不重跑 mapper；分别报告原聚合协议和逐次独立选择，保留原 oracle。原协议下，Subset 在六组中五组优于 SingleMapper、六组均优于 SABRE；Synthetic 等权重下比 SingleMapper 的成本高2.80%。逐次选择的 Full 与原主结果不同，两套口径不可混用。实例级结果通过上方 Release 链接下载。

- **特征消融**：比较两种模型的四组特征；完整32维复现主结果，但并非所有设置下特征越多越好。
- **特征与推理开销**：包含 QASMBench 和未见后端的解析、特征提取与推理耗时，以及加入开销后的成本和 closure。
- **归一化范围预测**：使用训练数据预测指标范围，评估已执行结果的选择；与主结果及开销实验分别报告，不混合计算。

各目录提供脚本与结果，复现需先下载已有 release 中的模型和缓存，原生产模型保持不变。
