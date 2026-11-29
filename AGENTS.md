# AGENTS.md

> 权威地图：需求/验收 → [`PLAN.md`](./PLAN.md)；当前状态 → [`docs/STATUS.md`](./docs/STATUS.md)；
> 有效方法 → [`docs/PLAYBOOK.md`](./docs/PLAYBOOK.md)；失败/重开 → [`docs/failures/`](./docs/failures/)；
> 机器环境 → [`docs/environments/`](./docs/environments/)；评测 → [`docs/EVAL_PROTOCOL.md`](./docs/EVAL_PROTOCOL.md)。

主线是**纯策略**七圣召唤 AI：公开观测（当前场面 + 公开动作历史）→ CVPN 策略/价值 → 合法动作；
脚本专家做教师与对手，自博弈 + PG 提升强度，配对种子认证。NPC PvE / Web 是保留的调试辅助线，
不进口径验收；搜索栈与 LLM 辅助已移除（D33）。

## 0. 三条硬约束

1. **强度验收 = 纯策略**；LLM 辅助代码/评测路径已移除（D33），不得重新引入到门禁口径。
2. **观测只取 `notification.state`**；全量 `GameState` 不得造观测；信息泄漏测试是 CI 硬门禁。
3. **`refs/` 只读**；不修改、不 apply 补丁；`data/`、checkpoint、`.env`/密钥不入库。

## 1. 先读什么

| 任务 | 必读 |
|---|---|
| 接需求/验收 | `PLAN.md §4` → `docs/STATUS.md` |
| 训练/评测 | `docs/EVAL_PROTOCOL.md` → `docs/PLAYBOOK.md` |
| 改主线代码 | `PLAN.md §2` → `docs/howto/collect-and-train.md` |
| 查失败原因 | `docs/failures/README.md` |
| 换机器/排产 | `docs/environments/README.md` + 对应机器文档 |
| 改引擎/NPC/Web | `docs/howto/engine-overlay.md` / `npc-pve.md` / `web-debug.md` |

阅读顺序：`PLAN §4` → `STATUS` → `PLAYBOOK` → 环境文档。

## 2. 通用工作流

```bash
export PY=/path/to/conda/envs/gitcg/bin/python
export REPO=/path/to/genshin-GITCG
cd "$REPO"

"$PY" -m pytest -q -m "not slow"      # 快速门禁
"$PY" -m pytest -q                    # 含慢测
"$PY" -m envs.benchmark --games 12 --workers 1
"$PY" -m scripts.eval_protocol --sample-sizes
```

主链路（细节与参数见 `docs/PLAYBOOK.md`）：

```bash
"$PY" -m train.collect --deck <deck> --all-opponents --seed-start <fresh> \
  --seed-count 20 --workers 8 --tag <tag> --format compact --no-privileged-state
"$PY" -m scripts.datafirst_bc_store --replays data/replays/<tag> --store-cache data/store/<tag>.pt
"$PY" -m scripts.datafirst_bc_train --store-cache data/store/<tag>.pt --init-from <ckpt> \
  --loss pg --batch-games 50 --epochs 2 --lr 2e-5 --pg-anchor-kl 0.2
"$PY" -m scripts.eval_protocol --contestant neural:<ckpt> --contestant-deck <deck> \
  --seeds 40 --seed-start <fresh> --workers 10 --strict-ci --baseline expert:<deck> --tag <tag>
```

- 长任务挂 `tmux`/`setsid`；结果流式落盘 + 按 `task_index` 断点续跑。
- 机器路径/核数/吞吐只写 `docs/environments/*`；通用命令用 `$REPO/$PY/$DATA`。

## 3. 数据与版本

- `engine.lock` 随 run 保存；卡池升级 = 显式迁移开新 run。
- 所有模型训练实验和评测实验数据必须落盘；认证种子登记后不复用（D32）。

## 4. 文档维护

- `STATUS` 只写现在；历史进 `reports/`；失败进 `docs/failures/`；成功方法进 `docs/PLAYBOOK.md`。
- 报告必须带口径（deck/policy/seeds/n/gate/date）；自动化生成的文档标 `do_not_edit`。
- 重大决策在 `PLAN.md §0` 追加 D 编号，不改写历史；索引见 `docs/decisions/README.md`。
- 仓库只留最新有效内容；一次性变更概述写 commit message，不写成文档里的"变更日志"。
- 未被引用且过期的报告可清理；被引用/当月/索引保留。
- 机器特化只写 `docs/environments/*`；通用文档用角色描述（如“开发机”“GPU 训练节点”），不写具体机型/核数/路径。

## 5. 环境入口

- 机器矩阵与通用变量：[`docs/environments/README.md`](./docs/environments/README.md)
- 各机文档：`r55600.md`、`wsl-mx550.md`、`a800.md`、`nju-cluster.md`、`kaggle-t4.md`
  （文件在 `docs/environments/` 下，按当前实际机器选择）

## 6. 索引

- 文档地图：[`docs/README.md`](./docs/README.md)
- 当前基线/排产：[`docs/STATUS.md`](./docs/STATUS.md)
- 成功方法：[`docs/PLAYBOOK.md`](./docs/PLAYBOOK.md)
- 失败/重开：[`docs/failures/README.md`](./docs/failures/README.md)
- 评测协议：[`docs/EVAL_PROTOCOL.md`](./docs/EVAL_PROTOCOL.md)
- 决策索引：[`docs/decisions/README.md`](./docs/decisions/README.md)
- 报告索引：[`reports/README.md`](./reports/README.md)
- 测试索引：[`tests/README.md`](./tests/README.md)
