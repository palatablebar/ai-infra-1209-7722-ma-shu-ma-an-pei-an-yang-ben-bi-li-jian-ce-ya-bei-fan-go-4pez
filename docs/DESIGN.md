# 马术马鞍配鞍师推荐正交实验分流与压背返工熔断引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（正交实验分流与质量护栏）
- 工程定位：面向马术俱乐部配鞍师与鞍桥填毛配方推荐，依托 SQLite WAL 实验目录实现 HMAC-SHA256 正交多层分流、G-test 比例监控与压背返工率熔断回切。
- 目标场景：俱乐部装备顾问在推行碳纤可调鞍桥、记忆羊毛衬垫等实验方案时，确保正交实验互不窜层，并在马匹髻甲峰值压强超标或压背返工率骤升时自动熔断并同步刷新下游缓存指纹。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `saddler_req_router` | 马匹背型规范化与 HMAC-SHA256 正交分桶 | `CLI assign` / `POST /tack/v2/assign` | `src/saddle_fit_ab/saddler_req_router/` | `tests/test_saddler_req_router.py` |
| `gullet_ortho_matrix` | 扫描线时间窗判重与排序无关正交冲突仲裁 | `POST /tack/v2/assign` | `src/saddle_fit_ab/gullet_ortho_matrix/` | `tests/test_gullet_ortho_matrix.py` |
| `withers_srm_watchdog` | G-test/卡方比例看门狗与锚点中心化方差 | `CLI watchdog` / `POST /tack/v2/watchdog` | `src/saddle_fit_ab/withers_srm_watchdog/` | `tests/test_withers_srm_watchdog.py` |
| `pressure_rework_breaker` | 压背返工熔断门控与乐观锁安全基线回切 | `POST /tack/v2/circuit` | `src/saddle_fit_ab/pressure_rework_breaker/` | `tests/test_pressure_rework_breaker.py` |
| `equine_uplift_eval` | 平移对数配分函数、温度校准与 OOD 阻断 | `POST /tack/v2/score` | `src/saddle_fit_ab/equine_uplift_eval/` | `tests/test_equine_uplift_eval.py` |
| `saddle_exp_registry` | 实验清单版本发布、时间窗扫描与 `cfg_sha256` 传播 | `CLI rollout` / `POST /tack/v2/manifests` | `src/saddle_fit_ab/saddle_exp_registry/` | `tests/test_saddle_exp_registry.py` |
| `saddler_ab_ledger` | Kahn 拓扑环检与配置哈希缓存失效账本 | `GET /tack/v2/journal` | `src/saddle_fit_ab/saddler_ab_ledger/` | `tests/test_saddler_ab_ledger.py` |
| `equine_ab_probe` | 偏斜与零正样本队列评测（PR-AUC/MCC/ECE） | `CLI guard-eval` / `POST /tack/v2/probe` | `src/saddle_fit_ab/equine_ab_probe/` | `tests/test_equine_ab_probe.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 同马匹匹配多条鞍桥约束规则 | 按规则顺序覆盖导致打乱输入后配鞍结果不一致 | 统一按 `(-precedence_rank, rule_slug)` 排序仲裁并保留冲突审计轨迹 | `src/saddle_fit_ab/gullet_ortho_matrix/service.py` | `tests/test_gullet_ortho_matrix.py::TestGulletOrthoMatrix::test_shuffled_rules_produce_identical_verdict` |
| 多代实验清单生效区间重叠 | 两代正交层同时生效引发跨组干扰 | 扫描线检查半开区间 `[valid_from_sec, valid_until_sec)` 交集并显式阻断或标记 | `src/saddle_fit_ab/saddle_exp_registry/service.py` | `tests/test_saddle_exp_registry.py::TestSaddleExpRegistry::test_sweepline_detects_manifest_overlap` |
| 陈旧版本并发提交覆盖熔断状态 | 延迟到达的旧请求覆盖已打开的返工熔断器 | SQLite WAL 事务校验 `version_seq` 乐观锁并抛出冲突异常 | `src/saddle_fit_ab/tack_catalog.py` | `tests/test_pressure_rework_breaker.py::TestPressureReworkBreaker::test_stale_circuit_version_rejected` |
| 极大正负亲和度打分 (±500) | 朴素 `exp()` 上溢 `inf` 或下溢 `0/0` | 通过局部最大值平移计算 `log_partition` 与温度缩放概率 | `src/saddle_fit_ab/equine_uplift_eval/service.py` | `tests/test_equine_uplift_eval.py::TestEquineUpliftEval::test_log_partition_extreme_logits_parity` |
| 高基准压强流方差与全常数流 | 直接平方差抵消为负并触发零方差除零 | 以首样本为锚点做偏移中心化归约并在 `sqrt(var + eps)` 注入下限 | `src/saddle_fit_ab/withers_srm_watchdog/service.py` | `tests/test_withers_srm_watchdog.py::TestWithersSrmWatchdog::test_anchor_shifted_variance_and_zero_std` |
| 零正样本或零预测正例队列 | 精确率/召回率/MCC 分母为零崩盘 | 显式输出队列退化状态码并安全返回零值指标与样本分布 | `src/saddle_fit_ab/equine_ab_probe/service.py` | `tests/test_equine_ab_probe.py::TestEquineAbProbe::test_zero_positive_cohort_returns_explicit_code` |
| 未校准高置信度与分布外体态 | 异常幼驹或极宽鞍桥样本以高置信度漏放 | 温度缩放压低 ECE 并结合马氏距离与自由能双门限阻断 | `src/saddle_fit_ab/equine_uplift_eval/service.py` | `tests/test_equine_uplift_eval.py::TestEquineUpliftEval::test_calibration_ece_and_equine_ood_block` |
| 上游清单变更或熔断后旧缓存复用 | 已切换回基线却继续命中过期实验方案缓存 | Kahn 拓扑环检配合 `(build_tag, cfg_sha256, input_fp)` 键拒绝陈旧缓存 | `src/saddle_fit_ab/saddler_ab_ledger/service.py` | `tests/test_saddler_ab_ledger.py::TestSaddlerAbLedger::test_cfg_sha256_rotation_invalidates_memo` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`saddle_exp_registry` 每次变更或 `pressure_rework_breaker` 熔断均推进 `version_seq` 并刷新 `cfg_sha256`，自动令 `gullet_ortho_matrix`、`pressure_rework_breaker` 与 `saddler_ab_ledger` 的旧缓存失效。
- **确定性与退化兜底**：相同 `rider_horse_id` 与有效密钥在多正交层下重放结果完全一致；只读路径故障时降级为内存状态并持续暴露诊断标记。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库自包含运行，不依赖任何第三方库或外部联网服务。
- 已知非目标范围：不包含马鞍压力垫传感器蓝牙串口实时采集驱动。
