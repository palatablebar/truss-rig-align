# 系统设计文档 (`truss_rig_align`)

## 1. 业务背景与问题定义

大型演出舞台灯光桁架（前桥 `SPAN-FOH`、中桥 `SPAN-MID`、后桥 `SPAN-UPSTAGE` 等）通常挂载数十组电动葫芦吊点。受现场多路传感器分片上报、微批汇聚、网络乱序到达、检修禁挂槽位占位及安全荷载规则动态切换影响，传统浮点累乘与无序归约会产生以下风险：

1. **执行拓扑差异导致排序漂移**：同一批吊点配型候选在逐条流式、微批、全批、乱序及多分片合并下出现浮点尾数分歧，造成临界候选名次翻转。
2. **高基线自重引发精度抵消**：桁架主梁自重与挂点基准荷载数量级远大于单灯具微调增量，直接展开平方和计算方差容易出现严重有效数字抵消。
3. **无效槽位与未来数据污染**：检修禁挂点、填充槽位或越过当前因果水位的未来遥测如果混入统计量，将直接扭曲同跨度归一化基准。
4. **极端得分上下溢与换版污染**：排序打分幅度过大时指数权重计算容易上溢或下溢归零；安全荷载规则切换或回滚后，未提交的旧版本微批梯度与分片状态若未隔离清理，会污染新版本排序结果。

## 2. 模块划分与单向依赖图 (DAG)

每个领域子包均对外仅暴露 `__init__.py`、`schemas.py` 与 `facade.py` 三个公开入口，跨模块严禁越界导入内部实现：

```text
Layer 0: rigging_ver_wal             hoist_grid_intake
                                           |
Layer 1:                             rig_load_scaler
                                           |
Layer 2:                            span_rank_reducer
                                     /             \
Layer 3:                   truss_score_accum   overload_rank_gate
                                                    |
Layer 4:                                    truss_parity_probe
                                                    |
Orchestrator:                                 workflow.py
                                             /           \
Interfaces:                              cli.py       http_api.py
```

## 3. 核心数值对齐与并发控制机制

### 3.1 因果水位栅栏与零贡献槽位掩码 (`hoist_grid_intake`)
- 任何 `slot_status != "active"`、`is_padding = True`、额定承重非正或包含缺失哨兵（`-9999.0`）/非有限数值的记录均在接入层剥离，记录至 `masked_ids`，不参与下游均值、方差、排序与梯度累积。
- 严格校验 `event_ts <= watermark_ts`，超出当前时间水位的遥测归入 `future_leaked_ids`，彻底阻断未来窗口泄漏。
- 有效记录按 `(span_id, candidate_id, event_ts)` 执行规范排序并按同键最新时间戳去重。

### 3.2 高基线平移中心化与并行分片合并 (`rig_load_scaler`)
- 针对每个跨度桶选取排序最小荷载作为平移锚点，在高精度十进制上下文中计算平移残差的均值与二阶中心矩，消除大基线偏移引起的精度抵消。
- 分片统计量合并遵循精确并行二阶矩合成公式，确保任意切分与合并顺序下均值与方差一致。
- 当跨度桶为空或方差低于 `variance_floor` 时，显式标记 `zero_variance_*` 并输出 `0.0` 标准化值，避免除零与 `NaN`。

### 3.3 `10^9` 定点整数分片累加与确定性精排 (`span_rank_reducer`)
- 每条候选在进入跨记录归约前，按当前规则版本权重计算综合排序分，并以半偶舍入量化为 `10^9` 倍精确整数。
- Python 任意精度整数加法严格满足结合律与交换律，保证逐条、微批、全批、乱序和多分片五种拓扑的总分、均分、排名顺序与 SHA-256 摘要完全一致。
- 同分候选严格按 `(-score_fp, span_id, candidate_id)` 排序，杜绝字典序或到达顺序波动。
- 迟到候选撤回直接从累加器减去对应定点整数三元组，无浮点回退残差。

### 3.4 微批定点梯度累积与换版隔离 (`truss_score_accum`)
- 梯度缓冲同样使用 `10^9` 定点整数累积，确保单条/微批/全批累积同一数据集后执行一次权重更新得到完全一致的参数。
- 内置 L2 梯度范数裁剪与逆时衰减学习率。
- 调用 `sync_rule_version` 切换或回滚规则版本时，立即清空未提交的陈旧梯度缓冲并统计丢弃样本数，同时拒绝旧版本候选流入。

### 3.5 超载隔离与防上下溢权重归一化 (`overload_rank_gate`)
- 对利用率超过 `max_utilization_ratio`、偏心率超过 `max_eccentricity_ratio` 或荷载/弯矩偏离超过 `drift_z_threshold` 的候选先执行隔离（分发权重恒为 `0.0`）。
- 对通过审核的候选计算归一化指数权重时，统一减去最大分值并截断极小负偏移，确保在极大正负分值下无上溢、无全零下溢，且权重和严格归一。

### 3.6 SQLite WAL 乐观锁与版本传播 (`rigging_ver_wal` & `workflow.py`)
- WAL 模式配合 `BEGIN IMMEDIATE` 事务保护 `rigging_rules`、`hoist_commits`、`rank_checkpoints` 与 `rank_publications`。
- 新规则发布与回滚均要求提供 `expected_version`，发生并发抢写时抛出 `OptimisticLockError`（HTTP 409）。
- 同 `batch_key` + 同载荷摘要（顺序无关）重放返回幂等结果；同 `batch_key` + 异载荷由 HTTP 层返回 `409`（`IdempotencyConflictError`）。
- 规则版本变更由 `workflow.py` 同步传播至 `rig_load_scaler`、`span_rank_reducer`、`truss_score_accum` 与 `overload_rank_gate` 四个下游模块。

### 3.7 幂等重传、按批撤回与重启恢复 (`hoist_commits` / `workflow.py`)
- 每次提交持久化该批的 `10^9` 定点条目载荷（`entries_json`）与请求载荷摘要（`request_digest`），撤回以墓碑与 `retracted_ids` 记录。
- 提交采用“先算后写”：在线榜单与排序权重仅在 WAL 事务提交成功后推进；冲突或异常时回滚内存快照，因此冲突被拒的批次不会改变推荐与权重。
- 整批撤回不带候选清单：从 WAL 当前规则纪元按 `commit_seq` 重放未撤回条目，结果与从未接收该批逐位一致；撤回后的重传只返回回执并留痕，不再进入榜单。
- 撤回可先于批次到达（现场故障批次可能尚未对齐），登记墓碑并在批次到达时标记 `resolved`、留下 `batch_after_tombstone` 审计；未对账墓碑会阻止发榜。
- 启动时按当前纪元的持久化条目与撤回墓碑重建固定点累加器、权重与水位，因此重启后推荐与对账结果与重启前一致。

### 3.8 发榜预算与决策依据
- `BoardPublishPolicy` 定义延迟预算（`latency_budget_ms`）、单批与在线候选内存预算、以及“存在未对账撤回时是否允许发榜”。
- 决策条件满足时发榜，否则推迟；两种结果都写入 `rank_publications` 与审计日志，包含耗时、在线规模、预算阈值与墓碑数，便于高峰装台期间追溯“为何发/延榜”。

## 4. 第二阶段演进挂钩 (Phase-2 Extension Hooks)

1. **动态异构微批装箱对齐**：在 `hoist_grid_intake` 与 `span_rank_reducer` 间引入跨场次变长微批装箱契约，保持多演出任务混排时的定点聚合等价与零串扰。
2. **双版本影子验证与灰度回滚**：在 `rigging_ver_wal` 与 `workflow.py` 扩展影子规则槽位，支持主版本与候选版本并行计算对比，异常时秒级隔离切回。
3. **异常分片自适应降权与增量对账快照**：在 `overload_rank_gate` 中增加按分片漂移率计算的软降权系数，并在 `rank_checkpoints` 扩展增量对账差分导出接口。
