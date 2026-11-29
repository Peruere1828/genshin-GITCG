# decisions — 决策索引

> 决策全文在 [`PLAN.md §0`](../../PLAN.md)；本文件只做一行索引，不复制正文。
> 规则：追加不改写；被取代的决策标 `superseded`/`limited`，不删除。

| # | 议题 | 状态 | 备注 |
|---|---|---|---|
| D1 | 第一优先目标 | active | 打赢脚本对手，胜率台阶为第一验收 |
| D2 | Agent 范围 | **superseded by D29/D33** | 自迭代/组牌/复盘已移除 |
| D3 | 训练主线 | **superseded by D24/D31** | 现行：逐 deck BC 底座 + 自博弈 PG |
| D4 | 卡池/版本 | active | 每次训练冻结 engine commit + 卡池 |
| D5 | LLM 使用 | **superseded by D33** | LLM 代码已移除 |
| D6 | LLM 资源 | **superseded by D33** | 同上 |
| D8 | 时间粒度 | active | 按里程碑，不排日期 |
| D9 | 工程目录 | active | r55600 仓库路径 |
| D10 | 本地先行 | active | L0–L4；大规模训练留机会算力 |
| D11 | 验收对手口径 | active | 当前 20 套脚本池，池版本化 |
| D12 | 搜索分叉路线 | **superseded by D30/D33** | fork 栈已移除 |
| D13 | 搜索分叉契约 | **superseded by D30/D33** | 同上 |
| D14 | 算力口径 | active | r55600/WSL 默认；A800 机会资源 |
| D15 | 无 GPU 期间主线 | **superseded by D31** | 搜索/SoG 内核不再作为主线 |
| D16 | 三方向并行立项 | **limited** | 仅模型主线；NPC/Web 为调试辅助 |
| D17 | NPC PvE 调试系统 | **auxiliary** | 保留，不进口径（D33） |
| D18 | Web 人机调试接口 | **auxiliary** | 保留，不进口径（D33） |
| D19 | 卡组口径 | **superseded by D28** | decklab 组牌 / Web 反选已删除 |
| D20 | 引擎构建策略 | active | Docker/V8/overlay |
| D21 | 机会算力 CPU 配额 | active | 宿主 128 / 配额 ~10；只 GPU |
| D22 | M3-CPU 首次认证 | historical | 未过；搜索蒸馏≈BC |
| D23 | 搜索路线判定 | **limited** | 因果结论被 D26 限定；不放大仍有效 |
| D24 | 数据先行结论 | **limited** | “总量不显著”≠“每 matchup 密度不显著” |
| D25 | A2 复核与 P0 门禁 | **current** | A2 无效；parity 未过冻结新结构 |
| D26 | 搜索因果限定/价值语义 | **historical** | 搜索栈已移除（D33） |
| D27 | 非主线清理：删 `coach/` | **current** | 从未接入训练/评测；待办项前提已不成立 |
| D28 | 删选牌/组牌；牌组+先手显式 | **current** | 删 decklab/counterpick/corpus/pools；`first_player` 入 MatchRecord |
| D29 | 任务收敛：主线=突破教师天花板 | **current** | 字面 M4 标为不可达；支线冻结 |
| D30 | 搜索退出决策路径 | **current** | 搜索三次实验全负；改 PTIE 特权 critic + league |
| D31 | 低方差 PG（整局 batch + KL 锚）；dvalin 第三个 PASS | **current** | 50 局/步 + lr 2e-5；认证 1600 局，Δ +0.031 CI 不含 0 |
| D32 | 认证证据标准：两套种子 + 余量下限 | **current** | 2×1600 不相交种子；单套只记 provisional；pooled 用 cluster CI |
| D33 | 非主线代码与过期证据清理 | **current** | 删除搜索栈/LLM/A2 重跑；保留 NPC/Web 辅助线与失败库；见 PLAN §0 |

## 使用

- 写新决策：在 `PLAN.md §0` 追加 D34…，再在本表加一行。
- 改验收口径：必须同时更新 `docs/EVAL_PROTOCOL.md` 与 `docs/STATUS.md`。
- 旧决策被推翻：标 `superseded`/`limited` 并链接新决策，不改原文。
