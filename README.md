# genshin-GITCG

七圣召唤（Genius Invokation TCG）**纯策略 AI**：输入公开观测（当前场面 + 公开动作历史），
输出合法动作；用固定脚本专家池做教师与对手，通过 BC → 自博弈 PG 提升强度，并用配对种子认证。

## 三条入口

- **需求/验收**：[PLAN.md](./PLAN.md)（主线 §2、里程碑 §4、决策 §0）
- **当前状态**：[docs/STATUS.md](./docs/STATUS.md)（已认证基线、在跑实验、下一步、阻塞）
- **有效方法**：[docs/PLAYBOOK.md](./docs/PLAYBOOK.md)（PG 阶梯、BC 底座、评测、价值门禁）

其他入口：失败/重开 [docs/failures/](./docs/failures/)；机器 [docs/environments/](./docs/environments/)；
评测协议 [docs/EVAL_PROTOCOL.md](./docs/EVAL_PROTOCOL.md)；文档地图 [docs/README.md](./docs/README.md)。

## 目录

| 目录 | 职责 |
|---|---|
| `envs/` | gitcg 封装、Player、`run_match`、多进程 rollout |
| `reps/` | 观测编码（公共状态 + 历史）/ 动作分层与 adapter |
| `train/` | CVPN 策略/价值网络、采集数据、价值校准 |
| `agents/` | `neural` 推理、`scripted` 教师/对手池、`human` 调试 |
| `eval/` | 对手池、Wilson/cluster CI、配对 Δ、门禁、Elo |
| `scripts/` | 采集 → store → 训练 → 认证入口 |
| `kaggle/` | 远端训练节点（只训练；认证回本地） |
| `npc/` `web/` | 调试辅助线（PvE / 人机界面，不进口径） |
| `engine-overlay/` | 引擎 overlay 与构建（notify 合并、PvE 数据） |
| `tests/` | 信息泄漏、parity、重放一致性、评测门禁 |

搜索栈（CFR/fork search）与 LLM 辅助已移除，理由与范围见 `PLAN.md` D33。

## 起步

```bash
# 需要 conda env `gitcg`（Python 3.12）与 gitcg 0.21.0
python -m pytest -q -m "not slow"                  # 快速门禁
python -m envs.benchmark --games 12 --workers 1    # 单进程吞吐
python -m scripts.eval_protocol --sample-sizes     # 评测样本量规划
```

机器路径、吞吐、并发和已知坑见 [docs/environments/](./docs/environments/)。

许可：AGPL-3.0；不携带米哈游卡面/素材。移植范围/归属/洗牌确定性见 [NOTICE.md](./NOTICE.md)。
