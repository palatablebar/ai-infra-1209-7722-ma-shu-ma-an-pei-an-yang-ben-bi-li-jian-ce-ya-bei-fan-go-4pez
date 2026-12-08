# `saddle_fit_ab` 契约与数学规格

## 1. 数据契约
- `FittingOrder`:
  - `rider_horse_id: str`, `club_code: str`
  - `discipline: str`（`DRESSAGE` | `SHOW_JUMPING` | `EVENTING` | `ENDURANCE`）
  - `wither_height_cm: float`（马体髻甲高度，常规 `142..182`）
  - `shoulder_angle_deg: float`（肩胛斜角，常规 `36..58`）
  - `gullet_width_mm: float`（鞍桥前叉开度，常规 `88..136`）
  - `loin_length_mm: float`（腰背可承载长度，常规 `400..540`）
  - `epoch_sec: int`, `raw_affinities: tuple[float, ...]`
- `ManifestVersion`:
  - `manifest_slug: str`, `version_seq: int >= 1`
  - `valid_from_sec: int < valid_until_sec: int`（半开有效区间 `[valid_from_sec, valid_until_sec)`）
  - `cfg_sha256: str`

## 2. 算法与容限
- **正交分桶**：使用 `hmac.new(secret, f"{layer_slug}|{rider_horse_id}", sha256)` 截取前 8 字节大端无符号整数对 `slot_modulus=10000` 取模，再通过 `bisect_right` 落入正交层区间。
- **G-test SRM 统计量**：$G = 2 \sum_{i} O_i \ln(O_i / E_i)$，与自由度 $k-1$ 分布比对判定 `ORTHO_SRM_DRIFT`。
- **锚点偏移方差**：以首样本 $x_0$ 为锚点，累计 $d_i = x_i - x_0$ 与 $d_i^2$，方差 $s^2 = \max(\frac{\sum d_i^2 - (\sum d_i)^2 / n}{n-1}, 0)$，标准差保护分母 $\sqrt{s^2 + \epsilon}$，$\epsilon = 10^{-9}$。
- **平移对数配分与校准**：$\log \sum_j \exp(z_j) = m + \log \text{fsum}(\exp(z_j - m))$，相对 80 位 `Decimal` 误差 `< 1e-6`。
- **缓存记忆键**：`sha256(f"{build_tag}::{cfg_sha256}::{input_fp}")`。

## 3. 诊断状态码
- `OK` / `MANIFEST_WINDOW_COLLISION` / `OPTIMISTIC_REVISION_CONFLICT` / `ORTHO_SRM_DRIFT` / `REWORK_CIRCUIT_OPEN` / `EQUINE_OOD_BLOCKED` / `COHORT_ZERO_POSITIVES` / `COHORT_ZERO_PRED_POS` / `CATALOG_DEGRADED` / `MEMO_INVALIDATED`
- 批量评估（`saddle_batch_eval`）追加：`BATCH_EVAL_OK` / `BATCH_EVAL_PARTIAL_FAILURE` / `CIRCUIT_WARMUP_LOW_N` / `HIGH_WITHER_WARMUP_LOW_N` / `HIGH_WITHER_EVIDENCE_INSUFFICIENT` / `HIGH_WITHER_EVIDENCE_ROLLBACK` / `BATCH_GROUP_EVAL_ERROR`。

## 4. 配鞍批量评估不变式（`saddle_batch_eval`）
- **单位常数**：`1 PSI = 6.894757293168 kPa`；压强仿射归一 `p_kpa = (raw - zero_offset) * kpa_scale(unit)`；方差为二次量 `var_kpa = var_raw * kpa_scale(unit)^2`。
- **单位/零点一致性**：同一批记录分别以 kPa、PSI、以及重设测压零点后的平移编码输入，无偏方差换算回 kPa 后须一致（容差 `rel 1e-9`）；校准风险排名（`(-calibrated_risk, group_slug)` 字典序兜底）与 `circuit_destinations`（回切去向）须完全一致。风险分量全部无量纲：返工率、故障率（`reworked or p_kpa > peak_wither_kpa_limit`）、`sigma_kpa/limit_kpa` 离散比、`max(0, peak_kpa-limit_kpa)/limit_kpa` 峰值超阈比；校准为 logit 空间单调 logistic（`temp=1, bias=0` 恒等），不改变排序。
- **流式与资源**：单趟扫描可迭代记录，每鞍型组仅保留 Welford `n/mean/m2/min/max` 与高鬐甲子集同构状态，状态复杂度 `O(组数)`，不保存记录列表；大批量（≥6 万）流式单趟耗时 ≤ 现版物化多趟基线的 `0.70`（`benchmark_batch_evaluation` 输出 `meets_70_percent_target`），`tracemalloc` 峰值在样本量 ×8 时增长比 `< 3`。
- **高鬐甲早停证据门**：高鬐甲阈值默认 `wither_height_cm >= 168`；小样本队列默认样本地板 `high_wither_min_samples=5`、置信度 `0.95`、精确单侧 Clopper-Pearson 下界（检查点前缀 screening 用 O(1) Wilson 下界）。仅当 `n >= 地板`、`k >= 1` 且置信下界 `> rework_rate_ceiling(0.08)` 时系统才定回切（`HIGH_WITHER_EVIDENCE_ROLLBACK`，去向 `safe_fallback_saddler`）；证据不足保持试配（`HIGH_WITHER_EVIDENCE_INSUFFICIENT` / `HIGH_WITHER_WARMUP_LOW_N`）。全组通道保留既有规则 `n >= min_circuit_sample_size(10) 且 fault_rate > 0.08`。报告逐组给出 `evidence`（k/n/观测率/下界/方法/门限）、`early_stop.high_withers.first_trigger_record_index` 与中文 `basis` 依据。
- **组级隔离**：同一试验中任一组的流迭代、评估或 CAS 持久化失败被捕获为 `isolated_failures` / 组 `status=error`，其余组照常产出排名与去向；报告总码为 `BATCH_EVAL_PARTIAL_FAILURE`（存在隔离故障）或 `BATCH_EVAL_OK`。
- **入口**：`evaluate_batch(payload) -> dict`（信封含 `records/pressure_unit/zero_offset/policy`）、`run_batch_evaluation(records) -> BatchTrialReport`（同时支持属性与 `report["..."]` 访问）、CLI `batch-eval` / `bench`、HTTP `POST /tack/v2/batch-eval`；`legacy_batch_evaluate` 为物化多趟现版基线，排名/去向须与流式实现一致。
