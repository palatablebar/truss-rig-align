> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 舞台灯光桁架吊点承重配型微批分片聚合与数值对齐 (`truss_rig_align`)

基于 Python 3.11 纯标准库构建的舞台灯光桁架吊点承重配型排序与数值对齐后端服务，面向多跨度电动葫芦吊点网格候选批，提供逐条、微批、合批、乱序与多分片五态精确等价聚合、超载与偏心隔离拦截，以及基于 SQLite WAL 的安全规则版本演进与回滚能力。

## 本地纯 Python 快速运行与测试

项目不依赖任何第三方安装包，可直接使用系统 Python 3.11 运行全量单测与命令行诊断工具：

```bash
# 运行全部单元测试（基于 stdlib unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接执行
pytest -q

# 运行端到端合成桁架吊点配型演示并输出五态对拍摘要
PYTHONPATH=src python3 -m truss_rig_align.cli demo

# 运行流式吞吐、P95 延迟与 tracemalloc 内存基准
PYTHONPATH=src python3 -m truss_rig_align.cli bench --items 600 --batches 12

# 运行五态等价性、乐观锁并发冲突与版本回滚隔离重放
PYTHONPATH=src python3 -m truss_rig_align.cli fault-replay

# 提交合成批次并查看发榜/推迟决策与预算依据
PYTHONPATH=src python3 -m truss_rig_align.cli board --items 36 --latency-budget-ms 250

# 启动纯标准库 HTTP JSON 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m truss_rig_align.cli serve --host 127.0.0.1 --port 8000
```

## 架构与核心业务模块

核心代码位于 `src/truss_rig_align/`，划分为 7 个单向依赖（DAG）的独立领域子包，顶层由 `workflow.py` 串联全链路并同步规则版本：

1. `hoist_grid_intake`：电动葫芦吊点网格候选批接入，执行因果时间水位拦截（阻止未来窗口遥测泄漏）、检修禁挂/填充槽位与缺失哨兵掩码隔离、去重及规范排序。
2. `rig_load_scaler`：高基线吊点荷载与跨度弯矩平移中心化归一，支持分片并行统计量精确合并，并内置零方差与空候选跨度桶安全保护。
3. `span_rank_reducer`：基于 `10^9` 定点整数分片累加器的多跨度吊点精排归约器，保证逐条、微批、合批、乱序与多分片聚合位级一致，支持确定性同分排序与迟到候选精确撤回。
4. `truss_score_accum`：配型排序权重微批定点梯度累积器，提供 L2 范数限幅、逆时衰减学习率调度以及换版/回滚时的陈旧梯度缓冲区清理隔离。
5. `overload_rank_gate`：吊点承重利用率超载、偏心距超限及荷载分布漂移检测拦截，对通过审核的候选执行防上下溢的平移指数权重归一化。
6. `rigging_ver_wal`：基于 SQLite WAL 模式持久化 `rigging_rules`、`hoist_commits` 与 `rank_checkpoints`，通过 `BEGIN IMMEDIATE` 事务提供乐观锁版本校验、幂等批次去重、迟到撤回与安全回滚。
7. `truss_parity_probe`：五态等价性、填充槽位零贡献、撤回还原验证器及 `tracemalloc` 线性内存流式基准测试器。

## HTTP JSON 接口一览

服务监听端口默认 `8000`，提供以下核心接口：

- `GET /healthz`：健康检查与当前生效安全规则版本号。
- `GET /routes`：返回全部已注册接口清单。
- `POST /api/v1/rigging/rank-batches`：提交舞台桁架吊点候选批，执行对齐排序、超载隔离与 WAL 幂等提交。
- `GET /api/v1/rigging/state`：查询当前生效规则、排序权重、在线归约摘要与最新有效检查点。
- `GET /api/v1/rigging/audit?limit=50`：查询 WAL 审计日志（发版、提交、撤回、回滚事件）。
- `POST /api/v1/rigging/rules`：携带 `expected_version` 乐观锁发布新安全荷载规则版本。
- `POST /api/v1/rigging/rollback`：回滚至历史规则版本，作废高版本检查点并同步清理下游缓存。
- `POST /api/v1/rigging/retract`：撤回指定批次（省略 `candidate_ids` 即整批撤回）并更新在线累加状态；未到达批次登记墓碑，重传不会回流。
- `GET /api/v1/rigging/board`：查看在线推荐榜单与最近一次发榜/推迟决策。
- `GET /api/v1/rigging/publications`：查印发榜/推迟决策的预算依据历史。

详细设计文档与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 第二阶段演进预留

当前 v1 版本保持核心协议简洁稳定，文档中已为后续演进预留三项扩展接口：
- 动态异构微批装箱与跨演出场次联合排序对齐；
- 双版本影子流量并行验证与一键切流回退隔离；
- 异常分片自适应降权与增量对账快照导出。

## 可选容器部署

如需通过容器运行服务（宿主机端口 `18467` 映射至容器 `8000`），可执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18467/healthz
```
