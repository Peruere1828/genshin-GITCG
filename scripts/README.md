# scripts — 采集/训练/评测/运维入口

> 当前状态与排产见 [`docs/STATUS.md`](../docs/STATUS.md)；评测协议见 [`docs/EVAL_PROTOCOL.md`](../docs/EVAL_PROTOCOL.md)。
> `ls scripts/` 是权威列表。

## 主线

| 脚本 | 作用 |
|---|---|
| `datafirst_bc_store.py` | replay 目录 → compact store（exact definition id、train/val 切分） |
| `datafirst_bc_train.py` | store → BC / PG 训练（`--save-best`、`--batch-games`、`--pg-anchor-kl`） |
| `train_bc_scale.py` | 大数据集流式训练实现（被上者调用） |
| `eval_protocol.py` | 纯策略配对认证（20 对手、Wilson/cluster CI、floor、配对 Δ、Elo） |
| `specialist_table.py` | 生成 `reports/SPECIALISTS.md` |
| `compare_eval_runs.py` | 两组 eval raw 的配对 Δ/CI |
| `fit_value_calibration.py` | 价值头 Platt 校准 + W1-B 门禁（分组 5 折 CV） |
| `parity_store_live.py` | store ↔ engine 逐元素 parity |
| `p0_clean_corpus.sh` | 4-deck × 20 对手 × 20 seeds 干净语料 + store |
| `check_notify_parity.py` | notify coalesce 等价性门禁 |
| `profile_decision_path.py` | 一局时间分配 profile |
| `import_deck.py` | 导入牌组 share code / 规格 |

## 辅助线（不进口径）

| 脚本 | 作用 |
|---|---|
| `run_npc_gate.py` / `probe_stall.py` | NPC PvE 门禁与卡死诊断 |
| `explore/build_npc_stages.py` / `fetch_npc_enemies.py` | 生成 NPC 关卡/敌人数据 |
| `play_vs_ai.py` / `serve_web_demo.sh` | 终端 / Web 人机调试 |
| `kaggle_push.sh` / `kaggle_pull.sh` | Kaggle 训练节点推送与回传 |

## 已移除

`run_llm_*`、`run_cfr_*`、`run_search_agent`、`run_distill_smoke`、`run_replay_branch`、
`probe_boundary_fork` / `probe_engine_snapshot`、A2 重跑/认证脚本、bench/学习曲线脚本（D33）。
