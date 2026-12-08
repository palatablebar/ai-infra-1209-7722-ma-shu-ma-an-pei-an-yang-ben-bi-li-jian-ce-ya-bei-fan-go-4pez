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
