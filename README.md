> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 马术马鞍配鞍师推荐正交实验分流与压背返工熔断引擎 (`saddle_fit_ab`)

基于 Python 3.11 纯标准库构建的马术俱乐部配鞍师推荐正交实验分流与马匹压背返工自动熔断服务，包含 HMAC-SHA256 正交层分流、扫描线时间窗判重与多规则仲裁、G-test/卡方 SRM 看门狗与锚点中心化方差归约、压背返工率熔断器、温度缩放校准与 OOD 阻断及版本台账传播失效。

## 快速运行

```bash
# 运行标准库全部单测
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行常规正交实验与极端退化自检
PYTHONPATH=src python3 -m saddle_fit_ab.cli demo
PYTHONPATH=src python3 -m saddle_fit_ab.cli degraded

# 配鞍批量评估（PSI/kPa 单位不变、零点平移不变的流式风险排名与熔断去向报告）
PYTHONPATH=src python3 -m saddle_fit_ab.cli batch-eval
PYTHONPATH=src python3 -m saddle_fit_ab.cli batch-eval --records-json sample_data/saddle_batch_zero_reset.json
# 大批量性能/内存基准：流式单趟 vs 现版物化多趟基线（目标耗时比 ≤ 0.70，峰值内存不随样本量增长）
PYTHONPATH=src python3 -m saddle_fit_ab.cli bench --samples 200000 --groups 6

# 启动 HTTP 服务（容器外映射 20222 端口）
PYTHONPATH=src python3 -m saddle_fit_ab.server --bind 0.0.0.0 --port 8000
```

## 容器运行

```bash
docker compose up --build -d
curl -s http://127.0.0.1:20222/healthz
curl -s http://127.0.0.1:20222/routes
```

## 子系统总览

- `saddler_req_router`: 骑手与马匹背部量测接入及 HMAC-SHA256 正交层二分映射
- `gullet_ortho_matrix`: 扫描线生效窗判重与排序无关正交/互斥冲突消解
- `withers_srm_watchdog`: G-test 流量比例失衡预警与锚点偏移中心化方差监控
- `pressure_rework_breaker`: 髻甲峰值压强与压背返工率超限熔断及乐观锁回切
- `equine_uplift_eval`: 平移对数配分函数、温度缩放校准与质心距离/能量 OOD 拦截
- `saddle_exp_registry`: SQLite WAL 持久化实验清单与 `cfg_sha256` 传播失效目录
- `saddler_ab_ledger`: Kahn 拓扑环检、三维指纹记忆化缓存与配鞍分流凭证账本
- `equine_ab_probe`: 零正样本与极度偏斜样本池安全评测（PR-AUC、MCC 与 ECE 降幅）
- `saddle_batch_eval`: 配鞍批量评估——PSI/kPa 单位与测压零点仿射归一、Welford 单趟流式无偏方差（O(鞍型组) 内存）、无量纲风险加权与单调校准排名、全组率门控 + 高鬐甲小样本 Clopper-Pearson/Wilson 证据早停回切、组级故障隔离与带依据的批量报告（CLI `batch-eval`/`bench`，HTTP `POST /tack/v2/batch-eval`）
