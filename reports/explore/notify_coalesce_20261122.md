# notify 合并：同引擎 1.7× 提速（2026-11-22，overlay 补丁）

> 前置：`reports/explore/engine_profile_20261122.md` 测出每局 **3,914 次 notification
> （47 个/决策）**，每次对**两个座位各导出一份完整状态**；我们只在决策时刻读 1 份。
> 导出量是需求的 47 倍。本补丁把导出合并到决策点，其余保持不变。

## 改了什么（`engine-overlay/overlay/`，3 个文件 + Python 侧 1 个开关）

| 文件 | 改动 |
|---|---|
| `packages/cbinding/js/constant.ts` | 新增游戏属性 `GITCG_ATTR_NOTIFY_MODE = 2100`（0 = 原生行为，1 = 合并） |
| `packages/cbinding/js/main.ts` | `Game.setAttribute` 接受 2100 → `#game.notifyCoalesce` |
| `packages/core/src/game.ts` | `notifyOneImpl` 在合并模式下只记 `pendingNotify[who]`；新增 `flushPendingNotify(who)`，在 **`rpc()` 里、调用 `io.rpc` 之前**把当前状态发给该座位一次 |
| `envs/match.py` | `run_match(..., notify_mode="full"\|"coalesce")`；`coalesce` 时 `game.set_attr(2100, 1)`；`record_events=True` 直接拒绝（它要 mutation 流） |

**为什么这样是安全的**：玩家（我们）只在 RPC 里被问决策，而决策只读
`notification.state`。把导出推迟到 `rpc()` 之前，决策时看到的状态与逐 mutation 契约**完全相同**；
被丢掉的只是中间 mutation 流，只有 PvE 的 `event_sink` / `probe_stall` 用它（走 `full`）。

## 等价性（`scripts/check_notify_parity.py`，同种子跑两遍对拍）

判据：胜负、回合数、**决策码序列**、**合法选项列表与顺序**（我们的标签是位置索引 C3/C6）、
fallback 计数、最终状态 JSON 全一致。

| 场景 | 结果 |
|---|---|
| scripted × scripted，20 局（`superconduct_aggro` vs `natlan_battleship`） | **20/20 全一致** |
| neural × scripted，5 局（`tg3_bc_e20_s0` vs `dvalin_bonk`） | **5/5 全一致** |

**生产路径整批复现**（这是最强的一条）：把已经认证过的 `cert_dgeo_s11200`（40 seeds / 1600 配对局，
neural 选手 + 脚本对手、10 worker）在 `GITCG_NOTIFY_MODE=coalesce` 下原样重跑一遍
（`data/eval/cert_dgeo_s11200_coalesce.jsonl`），逐行对拍：

| 字段 | 结果 |
|---|---|
| 行数 | 1600 vs 1600，**逐 task_index 全配上** |
| winner / rounds / decisions0 / decisions1 / fallbacks / error / truncated | **0 处不一致** |
| 选手胜场 | 830 vs **830**（0.5188 vs 0.5188） |
| 用时 | 1600 局 **10 分 46 秒**（此前同规模耗时约两倍） |

带 baseline + 门禁的整套认证也复现了一遍（`cert_dgeo_s11200_coalgates`，1600 配对局 + 同规模
baseline）：`summary` / `paired_vs_baseline` / `gates` 三个块与 full 模式的
`cert_dgeo_s11200` **完全相同**（pooled 0.88125、Δ +0.186875 [+0.163,+0.211]、PASS）。

## 提速（单进程、CPU 时间，加载抖动下最稳的口径）

| 模式 | CPU s/局 | 相对 |
|---|---:|---:|
| full（原生） | 11.62 / 11.45（两次） | 1.00 |
| coalesce | 6.73 / 6.67（两次） | **1.73×** |

同一对种子、背靠背交替跑，避免机器负载漂移。notification 数：**47 → 1.0 个/决策**。

10 worker 聚合（`envs.benchmark --games 40 --workers 10`，同一台机器、同一时段）：

| 模式 | 局/h | 局/h/核 | 决策/s/核 |
|---|---:|---:|---:|
| full | 3,560 | 356 | 11.3 |
| coalesce | **5,721** | 572 | 18.1 |

→ 端到端 **1.61×**（并行效率没有因此变差）。折算：一套 D32 认证（1600 配对局 + 同规模 baseline）
从 ~45 min 降到 ~28 min；2,000 局 store 采集 ~20 min → ~12 min。

## 诚实的结论：剩下的不是导出

合并后每局仍有 ~3,900 次 mutation，每决策 ~51 ms 花在**规则计算本身**（immer 的写时复制）。
也就是说：

- **导出的税约占 40%**（1.73× 全部来自这里）；
- 剩下 ~60% 是"每次 mutation 复制状态"的固有成本，**换语言也躲不掉同一个契约**，除非移植版
  改成更廉价的 mutation 表示（这正好是第三方 C++ 移植宣称 22× 里最可信的部分）。

因此原先"4–10×"的估计**下调为 1.7–2.5×**，并把 C++ 移植的判据改成"它是否真的让 mutation 变便宜"
（接它做 A/B 时，用同一套 `check_notify_parity` 口径比 `cpu s/局`，别比它 README 的 22×）。

## 默认值

`envs.match.DEFAULT_NOTIFY_MODE` 现在默认 **coalesce**（可用 `GITCG_NOTIFY_MODE=full` 退回）。
仍固定 `full` 的三处：`record_events=True`（PvE 五星判定，`run_match` 会直接拒绝 coalesce）、
`scripts/probe_stall.py`、以及任何读 `notification.mutation` 的工具。

## 复现

```bash
# 构建（增量：V8 已缓存，只重跑 pnpm build + 重链，~2 分钟）
SKIP_IMAGE=1 SKIP_MATERIALIZE=1 bash engine-overlay/scripts/build-in-docker.sh

# 对拍（换 .so 前后都能跑；coalesce 需要新 .so）
python -m scripts.check_notify_parity --games 20

# 性能
python -m scripts.profile_decision_path --games 10 --notify-mode coalesce
```
