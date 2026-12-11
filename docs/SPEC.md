# 接口与数值不变量规格说明 (`truss_rig_align`)

## 1. 数据契约

### 1.1 吊点候选对象 (`HoistCandidate`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `candidate_id` | `str` | 吊点配型候选唯一标识 |
| `span_id` | `str` | 桁架跨度编号（如 `SPAN-FOH`） |
| `hoist_point_id` | `str` | 电动葫芦吊点编号 |
| `event_ts` | `float` | 传感器事件时间戳（秒） |
| `dead_load_kn` | `float` | 吊点承重荷载（kN） |
| `bending_moment_knm` | `float` | 跨度弯矩（kN·m） |
| `eccentricity_ratio` | `float` | 偏心荷载比（0~1） |
| `rigging_fit_score` | `float` | 桁架配型匹配基准分 |
| `rated_capacity_kn` | `float` | 吊点额定安全承重（kN） |
| `slot_status` | `str` | `active` / `maintenance_lockout` / `padding` |
| `is_padding` | `bool` | 是否为填充槽位 |
| `shard_id` | `str` | 上报分片编号 |

### 1.2 核心数值与状态不变量

1. **五态精确等价**：在相同 `watermark_ts` 与 `rule_version` 下，逐条、微批、全批、乱序、多分片五种执行路径产出的总分差 `max_score_delta == 0.0`，归一化权重差 `<= 1e-12`，排名列表与 SHA-256 摘要完全一致。
2. **掩码零贡献**：向输入批追加任意数量的 `padding`、`maintenance_lockout` 或缺失哨兵槽位，不得改变任何有效候选的均值、标准差、排序分与分发权重。
3. **因果水位封闭性**：`event_ts > watermark_ts` 的记录必须被拦截于 `future_leaked_ids`，不得影响当前批次任何输出。
4. **高基线无抵消与零方差保护**：在 `10^9` 级别基线偏移下，跨度方差误差不超过 `1e-12`；常量荷载跨度与空跨度桶均不得产生 `NaN` 或除零异常。
5. **极端分值防上下溢**：当有效候选分值处于 `±10^5` 量级时，归一化权重仍保持有限正值且总和为 `1.0 ± 1e-12`。
6. **撤回与回滚隔离**：先合入再撤回指定候选，累加器总分与摘要须与未合入完全一致；版本切换或回滚后，旧版本未提交梯度必须归零，高版本检查点置为失效。
7. **幂等重传**：同一 `batch_key` 以相同载荷（顺序无关）重传必须返回既有回执，推荐排名、累计和与排序权重不得变化；同键异载荷返回冲突且不得污染在线态。
8. **按批撤回等价**：凭 `batch_key` 整批撤回后，在线推荐、排名、累计和与对账摘要须与“从未接收该批”一致；撤回后再次重传该批不得重新进入榜单。撤回可先于批次到达，形成墓碑并在批次到达时核对留痕。
9. **重启可恢复**：基于持久化 WAL 的固定点批次载荷与撤回墓碑，服务重启后恢复的推荐榜单、累计和、权重与撤回后状态一致。
10. **流式有界内存**：连续多批处理不得保留平方级历史副本，峰值内存随单批规模保持线性受控。

### 1.3 发榜预算与依据

发榜（向装台班组公布推荐榜）仅在同时满足以下条件时执行，否则记为 `defer` 并保留原因：

- 本次批处理耗时不超过 `latency_budget_ms`；
- 单批候选数不超过 `max_batch_candidates`，在线榜单候选数不超过 `max_live_candidates`；
- 不存在尚未对账的故障撤回墓碑（除非显式允许）。

每次决策均写入 `rank_publications` 表并在审计日志中留下 `board_publish` / `board_defer` 事件，包含耗时、在线规模、预算值与墓碑数等依据；可通过 `GET /api/v1/rigging/publications` 查询。

## 2. CLI 子命令规范

- `python3 -m truss_rig_align.cli demo [--db-path :memory:]`：输出包含 `active_rule_version`、`watermark_ts`、`checkpoint_digest`、`intake`、`gate` 与 `parity` 的结构化 JSON；若对拍不通过返回非零退出码。
- `python3 -m truss_rig_align.cli bench [--items 600] [--batches 12]`：输出 `items`、`batches`、`elapsed_sec`、`throughput_items_per_sec`、`p95_batch_ms`、`peak_memory_kb`、`bytes_per_item` 与 `memory_bounded_ok`。
- `python3 -m truss_rig_align.cli fault-replay`（别名 `fuzz`）：执行五态等价对拍、乐观锁并发冲突拦截与换版回滚陈旧梯度清理验证，输出 JSON 结果。
- `python3 -m truss_rig_align.cli board [--items 36] [--latency-budget-ms 250] [--max-live-candidates 50000] [--allow-publish-with-pending-retractions]`：提交合成批次并输出发榜/推迟决策与预算依据。
- `python3 -m truss_rig_align.cli serve [--host 0.0.0.0] [--port 8000] [--db-path :memory:]`：启动纯标准库 HTTP JSON 服务。

## 3. HTTP JSON API 规范

| 方法与路径 | 状态码 | 说明 |
| --- | --- | --- |
| `GET /healthz` | `200` | 返回服务状态与当前生效规则版本号 |
| `GET /routes` | `200` | 返回全部已注册路由列表 |
| `POST /api/v1/rigging/rank-batches` | `200` / `400` / `409` | 提交候选批并持久化检查点；冲突返回 `409` |
| `GET /api/v1/rigging/state` | `200` | 返回当前规则、权重、在线摘要与最新检查点 |
| `GET /api/v1/rigging/audit` | `200` | 返回最近 WAL 审计事件列表 |
| `POST /api/v1/rigging/rules` | `200` / `400` / `409` | 基于 `expected_version` 发布新规则版本 |
| `POST /api/v1/rigging/rollback` | `200` / `400` / `409` | 回滚至目标历史版本并同步下游状态 |
| `POST /api/v1/rigging/retract` | `200` / `400` | 撤回指定批次（省略 `candidate_ids` 即整批）并更新在线摘要；批次尚未到达时登记墓碑 |
| `GET /api/v1/rigging/board` | `200` | 返回在线推荐榜单、最近发榜/推迟决策与未对账撤回数 |
| `GET /api/v1/rigging/publications` | `200` | 返回发榜/推迟决策及预算依据历史 |
| 其他未知路径 | `404` | 返回标准 JSON 错误体 `{"error": "not_found", ...}` |

## 4. 第二阶段接口演进约定

- `POST /api/v1/rigging/rank-batches` 预留可选 `packing_group` 与 `shadow_rule_version` 字段，用于二期异构微批装箱对齐与双版本影子评估。
- `GET /api/v1/rigging/state` 预留 `shard_reliability_weights` 摘要段，用于二期异常分片自适应降权与增量对账快照校验。
