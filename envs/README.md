# envs — 环境与工程基座（PLAN.md §2 / M0）

> 状态见 [`docs/STATUS.md`](../docs/STATUS.md)；采集/评测流程见 [`docs/PLAYBOOK.md`](../docs/PLAYBOOK.md)。

gitcg (pybinding) 的 Gym 式封装、Player 子类（`on_action` / `on_reroll_dice` / `on_choose_active` /
`on_select_card` / `on_switch_hands` / `on_notify`）、多进程 rollout、对局日志。
观测只允许来自 `notification.state`（信息隐藏版，见 `tests/test_info_leak.py`）。

## 模块

| 文件 | 职责 |
|---|---|
| `policy.py` | `Policy` 协议（`choose(built) -> action_code`）、`ScriptedPolicy`、legal-random/heuristic、`expert_policy(slug)` |
| `decks.py` | 20 套脚本卡组 profile → `DeckSpec` / `gitcg.Deck` |
| `match.py` | `PolicyPlayer` + `run_match(...)`：同步跑完整局，返回 `MatchRecord`，可选逐决策日志；Python 侧按种子预洗牌 + `NO_SHUFFLE=1` |
| `observation.py` | `default_encoder()` 工厂（词表覆盖 20 套脚本卡组） |
| `rollout.py` / `rollout_worker.py` | JSON-lines 子进程协议；父进程并发排空 stdout，按 `task_index` 断点续跑 |
| `parity.py` | replay/store ↔ live engine 的逐元素一致性检查（P0 门禁） |
| `benchmark.py` | 单进程/多 worker 吞吐基准 |

引擎改动（notify 合并等）只进 `engine-overlay/`；`refs/` 只读。
