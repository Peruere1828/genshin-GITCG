# 七圣召唤 AI — 需求与实现路径（PLAN.md）

> 主线：训练一个**纯策略**七圣召唤 AI——输入是公开观测（当前场面 + 公开动作历史），输出是合法动作；
> 用脚本专家做教师与对手，用自博弈 + PG 提升强度，用配对种子认证。当前状态见 `docs/STATUS.md`，
> 有效方法见 `docs/PLAYBOOK.md`，评测口径见 `docs/EVAL_PROTOCOL.md`。
> NPC PvE 与 Web 界面是**保留的调试辅助线**（不进口径验收）；搜索栈与 LLM 辅助已移除（D33）。

---

## 0. 已确认的需求决策

> 注：本节是**追加式历史决策**，不改写。其中出现的“r55600 / WSL / A800 / 12 线程”等是当时的机器口径，
> 其中的模块名也可能已被后续决策删除（以 D33 与 git 历史为准）。现行机器、路径与命令以 `docs/environments/`
> 和 `docs/PLAYBOOK.md` 为准。


| # | 议题 | 决策 |
|---|------|------|
| D1 | 第一优先目标 | **打赢强规则/脚本对手**。以 `gitcg_expert_system/deck_rules` 的脚本卡组为假想敌（数量口径以 D11 为准），胜率台阶是第一验收标准 |
| D2 | Agent 范围 | 全都要：**对局决策 Agent**（局内分析局面并决策）+ **训练自迭代闭环** + **元环境/卡组构筑 Agent** + **复盘/教练 Agent** + **工程自改进** |
| D3 | 训练主线 | **直接上 SoG/ReBeL 路线**（public belief + continual resolving + 搜索监督蒸馏），以 `Rebel_base_RL/research/world_model` 为架构蓝本。DMC/BC 只作冷启动与 sanity 基线，不作主线 |
| D4 | 卡池/版本 | **跟随最新卡池**。接受追版本成本，用"每次训练冻结引擎 commit + 卡池版本"控制不可复现性 |
| D5 | LLM 使用 | **局内局外都用**。局内做局面解读/候选生成/校验（评测需区分"纯策略"与"LLM 辅助"两种模式）；局外做复盘、调度、卡组思考、代码改进 |
| D6 | LLM 资源 | **商业 API**：局内辅助与深度复盘统一走商业 API；客户端带降级链（见 §0.1 C7） |
| D8 | 时间粒度 | 按里程碑（M0–M6），不排日期 |
| D9 | 工程目录 | `~/projects/genshin-GITCG`（r55600），代码 git 同步；数据/作业落本地盘或机会算力存储（D14） |
| D10 | 本地先行 | 在批量算力（D14 机会资源）到位前，先在**本地 12 核 CPU + LLM API**上推进"本地先行轨道"（§4.1 L0–L4）：环境/评测/表示层 + LLM Agent 层 + SoG 管线玩具验证；大规模训练留给机会算力 |
| D11 | 验收对手口径 | 验收口径＝"**评测池全部已注册脚本对手**"（池版本化，当前 20 套，见 §0.1 C2）；M0/M2/M4 数值门槛（≥50%/≥70%/无单套 <45%）；新增卡组属**评测池扩容**，不阻塞验收；补齐至 22 套为可选工作项（缺 deck share code） |
| D12 | 搜索分叉路线 | **薄 fork 桥**：引擎 `canResume:true` 边界暂停点的快照即精确分叉，经子进程 fork 桥（JSON-lines、无常驻服务，D14）暴露给搜索（契约见 D13）；验收含"**分支续跑确定性**"测试（同种子分叉续跑 vs 不中断跑终局一致）。批量离线标注用 replay-branch MC（同种子重放+注入动作）当 teacher，**主线不因此切 DMC** |
| D13 | 搜索分叉契约 | 三条纪律：① 只在 `Game.is_resumable()` 边界点取快照（可精确复现活体终局）；② fork 补齐游戏级 attrs（`envs/snapshot.fork_game`）；③ fork 一律在子进程（`envs/fork_bridge.py`，拒 `workers==0`）。搜索直接用 pybinding 分叉，无需引擎改造；批量离线 teacher 用 `train/replay_branch.py`。已知边界：`canResume:false` 的 phase 内部暂停点不分叉 |
| D14 | 算力口径 | **默认算力 = r55600（6C/12T） + WSL（4 核 / 8G / MX550 2G）**：r55600 跑 rollout/采集/评测/CPU 档训练；WSL 当并行采集/评测节点，顺带做小网络训练试验。**A800 80G 为申请制机会资源**（时间受限、需申请；**可用 CPU 实测仅 ~10 核**，见 D21）：任何里程碑不依赖它，机会窗口一键零看管跑完（优先级见 D21/§5.1）。`scripts/cluster/` 留作将来集群适配起点。工程形态：无常驻服务、一切长任务断点续跑、CPU 采集与 GPU 训练解耦（§5） |
| D15 | 无 GPU 期间主线 | **严格按 `train/CONTINUAL_RESOLVING.md` 差距清单推进**：信念根化（G1+G3）→ 外采 MCCFR 脚手架（G2+G4）→ search-as-teacher + belief 头（G6+G7）→ query solver / 批推理 / BR 探针（G8–G10）；先在 CPU 档（d_model 64–128、1e3–1e4 样本）跑通语义，规模随算力放大。M3/M4 数值门槛不变，新增 CPU 中间验收 **M3-CPU**（§4.3）作为 GPU 放大前的 go/no-go |
| D16 | 三方向并行立项（2026-10-12） | 在模型主线外新增两条并行线：**NPC PvE 调试系统**（D17）与 **Web 人机调试接口**（D18）；三线并行推进（模型先出）、模块解耦、各自独立验收。模型主线维持 D15、算力维持 D14 不变；两条新线复用 WS0 引擎与 WS2 评测，不改变 WS1/WS3/WS4 主线 |
| D17 | NPC PvE 调试系统 | 定位＝**调试/训练辅助**（确定性假想敌池、课程加权、回归基线），不追求复刻游戏内体验；实现＝**引擎 overlay 移植**（敌人 `.gts` + 重建 `libgitcg.so`，refs 只读）；范围＝**蒙德/璃月全量**（约 13 类敌人 + 16 关规格）；验收＝**独立 PvE 门禁点**（§4.4）：decklab 自动组牌 × 16 关 × 多种子，**三星达成率 ≥ 60%**（挑战目标 3 条全达成计三星）；报表拆分组牌质量 vs 打牌质量 |
| D18 | Web 人机调试接口 | 搭建较完整调试 Web 界面；流程＝人选牌 → **AI 看对手牌后反选** → 随机先手；人可持 NPC 敌人卡组；定位＝**对 AI 的调试接口**；模型端复用 `envs.policy.build_policy`，观测走 `notification.state`；素材运行时按 id 拉取、不入库、不随发布物分发 |
| D19 | 卡组口径 | NPC 评测用 **decklab 自动组牌**（池 C 内，闭环含组牌 Agent）；Web 对局＝人自选 + AI 反选（v1 用对位矩阵 + decklab 固定规则起步） |
| D20 | 引擎构建策略 | **Docker 内构建**：基线 `ubuntu:22.04`，引擎 pin `v0.21.0`；V8 **一次性首建**、改敌人数据只做**增量重链**（分钟级）；产物 linux x64 `.so` r55600/WSL 通用；开发期 `custom-data-loader` 免构建；失败 fallback＝Node 子进程 + TS core。细节（V8 构建方式、流程、provenance）见 `engine-overlay/README.md` |
| D21 | 机会算力 CPU 配额（实测） | A800 窗口**只有 GPU 可用**、**CPU 配额仅 ~10 核**（与 r55600（6C/12T）同级）：**CPU 密集的采集/评测不放窗口**，只在 r55600/WSL 分片累积；A800 专做 **GPU 训练/推理**（CVPN 放大、蒸馏、batched inference）。数据流：本地 `train.collect` → 传入 A800 → `train.pipeline --replays/--distill` GPU 训练 → checkpoint 回流本地 → `scripts/eval_protocol.py` 认证。§5.1 窗口优先级据此收敛为「训练 > LLM 分析」（采集/评测移出窗口）|
| D22 | M3-CPU 首次认证结果与下一步（2026-10-12，A3，`reports/train/a3_m3_cpu_screening.md`） | **M3-CPU 未通过认证**（pooled ~0.50 压线，但 strict-CI / Wilson 下界 / M4 floor 全 FAIL）；**关键负面发现：搜索蒸馏 ≈ 冷启动 BC，无可测正增益**（当前 teacher 预算太弱）。**结论：不满足"放大规模"前置**——单纯丢 A800 只放大算力、不改 ~0.50 的结构瓶颈。**下一步**：先做 teacher 预算阶梯 + 搜索智能体直接强度评测，判定"搜索能否显著强于 expert/BC"；认证级评测需 ≥50 seeds/对手（1000+ 局/组）+ `--strict-ci` |
| D23 | 搜索路线判定与改排产（2026-10-12，A4，`reports/search/a4_search_budget_ladder.md`） | **搜索 teacher 无可测增益，且在可行预算下显著有害**（全池配对 Δ 显著为负；搜索覆盖 ~87–89% 专家动作但净负、根价值区分度 ≈0）。**基线校准**：池内最强脚本专家 ≫ 我们的 BC/蒸馏网 ~0.50（网络尚未追上专家）。**决策**：① **改排产＝数据先行**（先规模化 BC/自博弈数据 + 更大网络顶过专家基线）；② **不把搜索蒸馏放量到 A800**（软目标劣于硬标签，放量只放大有害信号）；③ 重开搜索的前置＝**校准的公共信念价值头 + 非任意候选裁剪 + 门控式覆盖**，三者达标后再跑阶梯 |
| D24 | 数据先行结论与下一杠杆（2026-10-12，A5/A7，`reports/train/bc_scale_datafirst.md`、`reports/datafirst_bc.md`） | **BC 撞到 teacher 天花板**：规模化 BC **从未显著超过同 deck 专家**（最优仅统计打平）；**真正的杠杆是训练时长/优化，不是数据量**。**deck 混淆极大**：同一策略在强 deck 上 pooled ≥0.50 达 strict-CI PASS、弱 deck 显著拖累 → **验收门禁必须固定 deck 集、逐 deck 报**。**M4 floor 结构性 FAIL**（长尾岩/雷/草系）。**下一杠杆＝策略改进（自博弈/RL 或修好的搜索），不是更多 BC 数据**。工程：`train.collect` 内存 bug 已修（`reports/train/a8_collect_streaming_memory.md`）；compact 载荷体积见 `reports/datafirst_bc.md`。|
| D25 | A2 复核与 P0 一致性门禁（2026-10-27，`reports/explore/literature_review.md`、`reports/explore/p0_parity_20261027.md`） | **A2 判负无效**：compact 语料默认 fp16，把 `definition_id/400000` 压成不可逆假 id（152 张卡只剩 28 个不同 id；真实 bucket 142、与 store bucket 交集仅 4）；A2 的 id 分支训练/推理读两套索引。另叠加 p0-only/双边评测、模型 init 不受 seed 控制、val_acc 跨语料横比、只保存 final epoch（best 是 ep70）、eval seed 双倍偏移。**决策**：① A2 改判“无效，待 exact id + parity 后重做”；A0（h4m e150）仍为 4-deck 通用 BC 基线，id 路线暂停不关闭；② **parity 未 PASS 前冻结所有新结构训练**（A3/A4/A5/id/FiLM）；③ P0 修复：parity harness（`envs/parity.py` + `scripts/parity_store_live.py`）、compact exact int definition id、`--save-best`（默认 `val_ce`）、init/eval seed 修复、`neural:` 强制 `--contestant-deck`；④ M4 floor 双口径：绝对 floor + 相对同 deck 脚本专家的配对 Δ，teacher-limited matchup（expert Wilson low <45%）不要求绝对 45%；⑤ 评测功效：400 局筛选、800 局判 ≥6pp、1,400–1,600 非劣/4–5pp、3pp 需 2,000–3,000 局。证据：旧 fp16 replay 2 个决策即 10 token/15 option id 失配、同 argmax 下最大 logit drift 13.9；新采 4-deck 干净语料 1,600 局 / 85,573 决策全部带 exact id，dgeo/dvalin parity 各 5/5 决策 PASS（`reports/explore/p0_parity_20261027.md`）。 |
| D26 | 搜索因果结论限定与价值语义修复（2026-10-27，`reports/explore/lit/f01_selfplay_value.md`、`reports/explore/lit/f07_code_audit.md`） | `envs/cfr_probe.py` 把 identity 价值头的负值当概率截断到 `[0,1]`，且把 acting-player 视角当 player-0；`reps/belief._sample_hidden_dice` 是确定性轮转而非采样。这三处足以单独制造 A4/D23 的“根价值区分度≈0 / 搜索覆盖专家却更常输”的测量结果。P0 已修：`PriorResolver.value_probability()`（identity→`(v+1)/2`、sigmoid 原值）、acting→p0 转换、dice i.i.d. 采样。**决策**：D23 的因果结论降级为“**在当前测量/预算下无增益**”；“不把搜索蒸馏放量到 A800”的排产不变；重开搜索仍需 D23 的三前置（校准价值头 + 非任意候选裁剪 + 门控覆盖）+ parity PASS + value AUC/within-matchup 门禁。 |
| D27 | 非主线模块清理：删除 `coach/`（2026-11-20） | **删除 `coach/` 整包**（`ReplayCoach` / `build_timeline` / `rule_based_flags` / `python -m coach.review`）及其测试、`pyproject` 打包项、`scripts/kaggle_push.sh` 传输项、README/PLAN 目录表与其它模块注释中的引用。**理由**：① 它只消费 arena 的逐决策日志、只产出 JSON 报告，**从未接入训练/评测/门禁**；② README 待办里的“课程建议 → 自博弈配比、BC 标签回灌”从未实现，而 D23/D26 已判定搜索值不可用于归因、D24 已判定 BC 撞天花板，这两项的前提都不成立；③ 与 `eval/` 的逐决策日志 + `reports/` 人工分析功能重叠。**替代**：复盘需求由 `eval` 的 `record_decisions`/`record_views` 原始记录 + `reports/` 聚合分析承担。**恢复条件**：若重启，需先有可用的价值头（D26 门禁）与课程/BC 标签的真实消费方，按新 D 编号追加，不复活旧接口。历史报告中对 `coach/replay.py` 的引用保持原样（报告是时间切片，不改写）。 |
| D28 | 删除选牌/组牌；牌组与先手成为显式输入（2026-11-20） | **前提**：每局开始时双方牌组与初始先手**都由调用方给定**，AI 不参与"打哪套牌 / 谁先手"的决定。**删除**：`decklab/`（builder/corpus/sensitivity）、`web/counterpick.py`（AI 看对手牌反选）、`scripts/explore/{fetch_deck_corpus,render_deck_report}.py` + `web_decks.json`、`configs/pools/`、`POST /choose-deck` 及其前端「AI 反选」，以及对应测试。**替代**：PvE 门禁改读冻结的 `configs/npc/contestant_deck.json`（原规则组牌产物，逐字节一致）；组牌质量消融改为与既有脚本牌组对照；`envs/decks` 新增 `load_deck_spec` / `deck_spec_from_json` / `pool_slug_for_deck`（只做识别，不做选择）。**先手**：`run_match(first_player=…)` 是显式输入并写入 `MatchRecord.first_player`，启动后校验引擎实际先手；本引擎固定 seat0 先手，非 0 值在缺少 overlay 属性 `ATTR_CREATEPARAM_FIRST_PLAYER` 时**立即报错**（不静默忽略）。Web「先手三选（人类/AI/随机）」改为二选，删掉随机分支。**恢复条件**：若重新引入组牌/选牌，必须有明确的消费方与验收（D19 的"自动组牌"从未实现，只做过规则近似）。 |
| D29 | 任务收敛：主线改为"突破教师天花板"，全池绝对门槛降级（2026-11-20，oracle 复盘 + `reports/explore/imperfect_info_lit_20261120.md`） | **问题**：D2 的"全都要"写在 D22–D26 之前；那四个负结果之后主线被砍但任务书没重写，三条支线（coach/decklab/counter-pick）以"无消费方"收场（D27/D28）。**更关键**：字面 M4（pooled ≥0.70 且每对手 ≥0.45）在脚本教师下**不可达**——20 套专家里 7 套自己 pooled <0.50（最低 `skirk_chasca_freeze` 0.1975、`beidou_skirk_ayaka` 0.2188），要求学生在那些 deck 上 +25~50pp；而全仓历史最大超教师增益是 +16.75pp（dgeo），典型 PG 平台 +3.75pp（dvalin，CI 含 0）。**决策**：① **字面 M4 标记为 aspirational-unreachable-with-scripted-teacher**，不再作为常驻 FAIL 状态；事实源改用 `reports/SPECIALISTS.md` 的逐 deck 表 + 机器生成的 teacher-limited / method-limited 分类。② **主线目标改为"突破教师天花板"**：在 ≥3 个 deck 上显著超过同 deck 脚本专家（配对 CI_low > 0，≥800 对），且至少一个 deck 的 pooled ≥0.75 且非 teacher-limited matchup 全部 ≥0.45。③ **杠杆排序**：belief 校准 → 价值真值测试/特权 critic（PTIE）→ **belief 根化的 actor 侧搜索（Obscuro 骨架，叶子用脚本专家）**；搜索当 teacher 的蒸馏**永久关闭**（D23 + daybreak 独立复现）。④ **支线冻结**：Web/NPC/LLM 只维护不扩功能，WS5 自迭代从任务书移除（零代码，且它依赖的价值归因与 BC 标签已被 D26/D27 判废）；解冻条件写在该决策的排产表里。**证据**：`reports/explore/b3_pilot_prereg_20261120.md`（预注册）、`reports/explore/imperfect_info_lit_20261120.md`（文献）。 |
| D30 | 搜索退出决策路径；问题重新刻画为"策略 + 特权 critic + league"（2026-11-20） | **触发**：D29 之后把本仓所有搜索实验的完整结果并表，**没有一次正信号**，且**干净臂显著为负**：MCCFR 8 iter / depth 1 / 4 candidates / 8 searches，n=800（400 对）→ Δ=**−6.63pp**，CI[−12.5,−0.8]；depth 2 → Δ=**−11.38pp**，CI[−16.9,−5.8]。depth-1 臂走终局奖励、**不经过价值头**，因此不能归因于 D26 的价值语义 bug。B3 belief 根化 fork-MC（32 对）两臂各 ∓6.25pp、各只翻转 2/32 局 → 该实现近乎不改变决策。**决策**：① **搜索从决策路径移除**（`envs/fork_search` 的 MC 选点、`envs/cfr_search` 的 CFR 选点都不再作为策略），仅保留 `envs/fork_bridge` / `envs/snapshot` 作为引擎能力与离线标注工具；② 问题重新刻画为 **2 人零和、不完全信息、公开状态可观测**的序贯决策：学习 `π(a | 公开观测)`，不做测试期搜索；③ 方法按文献重排：**PTIE（特权信息只进 critic，不进 actor）**为主，belief 头只作为 critic 的辅助输入与诊断，不作为策略输入（DouZero 会在 actor 看到特权信息时"以作弊风格打牌"）；④ 强度提升靠 **league/PFSP 自博弈**，不靠搜索蒸馏（D23 永久关闭）。**待重跑**：`docs/failures/` 需补 `007-search-actor-n800.md` 记录上表。**恢复条件**：只有出现新的、与 n=800 同口径的正信号（且通过 WEVA/RL-CFR 式动作抽象 + 收敛诊断），才允许重开搜索。 |
| D31 | 低方差 PG 成为默认更新；dvalin 第三个 PASS（2026-11-21） | **触发**：D30 之后的四个负结果（`failures/008` history+特权 critic 零增益；`009` 定向补采只修单 matchup；`010` 1-epoch PG 在 seed 间 −0.128…+0.015，KL 锚 0.1 压住方差也压住改进）。共同机制：`--batch-size 256` ≈ **5 局/批**，而局内回报是常数，advantage 的方差由"这批赢了哪几局"主导。**决策**：① 训练改为 **整局 batch**（`--batch-games N`，按 `(deck, opponent, seed)` 聚整局、局不拆、cap 限内存），默认 **50 局/步**；② 每步梯度显著变强，**lr 必须按"lr → KL → val_acc"响应曲线重标**（实测 1e-5→KL 0.005、2e-5→0.013、3e-5→0.173 掉 7pp、1.5e-4×4ep 崩）；③ 1-epoch PG 一律配 `--pg-anchor-kl`（0.05–0.2），且结论必须带 **≥3 seeds** 的极差；④ **认证口径固定 40 seeds / 1600 配对局**（80 局/matchup），400–800 局只作筛选。**结果**：dvalin `r7_gb50_lr2e5_e2_s0`（lr 2e-5, anchor 0.2, 2 ep, 2000 局自博弈）认证 pooled **0.765**、配对 Δ **+0.0306 [+0.0080,+0.0533]**、D25 floor 干净 → **第三个 PASS**（PASS 集合 2→3）。**证据**：`reports/explore/dvalin_third_pass_20261121.md`、`docs/STATUS.md §6.8`、`docs/PLAYBOOK.md §7.7`。**边界**：Δ 余量仅 0.023，任何回归都可能回到 CI 含 0；pooled 与阻塞 matchup 随种子集漂移 5pp 级。 |
| D32 | 认证证据标准：两套种子 + 余量下限（2026-11-21） | **触发**：dvalin 认证 Δ **+0.0306 [+0.0080,+0.0533]**（1600 局）余量只有 0.023，而同一臂在另一组种子上 pooled 从 0.765 漂到 0.774、阻塞 matchup 在 dgeo/klee/ungeo 间轮换；**实测种子集难度漂移 ≈5pp，是 1600 局二项标准误（≈1.1pp）的 4 倍**——单套种子的 CI 捕捉不到它。**决策**：① **PASS 必须在两个预注册、互不相交的种子集（各 1600 配对局）上 `CI_low(Δ)>0` 且两个半边点估计都 >0**；单套通过只记 **provisional**（dvalin 当前即为 provisional）；② **余量下限**：两半 pooled 点估计都 ≥+0.02 才算 stable PASS；③ **种子登记表**：认证区间单调分配，筛选/选型不得复用；④ **不做 per-matchup Δ 门禁**（80 局/matchup 的 SE≈0.05，3pp 需 4000 对/matchup）——per-matchup 只做诊断森林图；floor 维持 Wilson low ≥0.45 @80 局 + D25 豁免；⑤ pooled 门禁用对手 **cluster/bootstrap CI**，不用 pooled Wilson（对手是泛化单元，EVAL_PROTOCOL §2.2 已有）。**待办**：`ungeo` 的 +0.055 只有 800 局，需按本标准补认证。**证据**：`reports/explore/next_plan_20261121.md`。 |
| D33 | 主线边界与清理原则（2026-11-29） | **主线**：公开观测（含历史）→ CVPN π/V → 脚本教师采集 → BC/PG → 配对认证；20 套脚本池、parity、信息泄漏门禁、失败库/决策库不动。**保留的辅助线**：NPC PvE（D17）与 Web 调试界面（D18）继续维护，但不进强度口径。**不维护/不复活**：搜索栈（D23/D30）、LLM 辅助、组牌/选牌、coach。**清理原则**：仓库只留最新有效内容；一次性变更概述写 commit message；未被引用且过期的证据可清理，被引用/当月/索引保留。**恢复条件**：重开任一路线按新 D 编号追加，并先满足该路线原有的门禁。 |
| D34 | 评测口径修正：pair 门禁用最保守 CI、D32 代码化、按功效定 N（2026-11-29，审计 + `reports/explore/next_plan_20261121.md`） | **触发**：复算 `data/eval/cert_*` 发现三处口径缺陷：① `noninferiority_gate` 读的是 naive 逐对 CI（最乐观；dvalin s10300: naive +0.0080 / bootstrap +0.0012 / opponent-t −0.0041）；② D32「两套种子都 CI_low>0」只写在文档里，判定实际取报告先打印的 CI，`scripts/certify_deck.py` 之前不存在；③ 实测 SE(Δ)=1.16–1.24pp@1,600 对（与效应大小无关），于是 D32 对 2pp 效应只有 **15%** 功效、3pp 51%、4pp 85%。**决策**：① paired 门禁默认取 naive / opponent-t / cluster-bootstrap 三者的**最小值**（`--paired-ci conservative`，`naive` 仅用于复现旧报告）；② D32 代码化（`scripts.certify_deck`），复核工具 `scripts/verify_cert`；③ **方法选型主指标改成同种子 arm-vs-arm**（`scripts.compare_eval_runs`，目标 ≥3,200 对，实测 SE 可比 vs-expert 小 ~1.6×）；④ 认证规模按 `pairs_for_power` 定：2pp→6,400/半、3pp→3,200/半、≥4pp 才用 1,600；⑤ 报告必须写 `paired_power`；⑥ 认定：只有 survivor 套在 conservative CI 下仍 0 违规才算 PASS。**后果**：dgeo/ungeo/shenhe 在 conservative 下仍 STABLE PASS；dvalin 由 provisional 降为 **fail**（+2.2pp、功效 0.16，需 6,400 对/半重做），阶梯冻结不变。**证据**：`scripts/verify_cert --glob 'reports/explore/cert_*.json'`、`tests/test_paired_gate.py`、`docs/EVAL_PROTOCOL.md §2.3`。 |

### 0.1 工程约定（现行做法，2026-10-10 正向化整理；证据指向脚本/测试）

| # | 应该做 | 依据/证据 |
|---|--------|-----------|
| C1 | 参考仓**逐模块移植**代码并自写测试（不整仓 apply 补丁）；移植范围/许可见 `NOTICE.md` | `reps/`、`agents/scripted/`（gitcg 0.21.0 实测可跑完整对局） |
| C2 | 验收口径写"**评测池全部已注册脚本对手**"，数量以 `eval.opponents` 注册为准（当前 20 套，D11） | `eval/opponents.py` |
| C3 | 对局确定性：Python 侧按种子预洗牌 + `NO_SHUFFLE=1`，每局开始 reset 动作 codebook；训练标签/选择记录用 **option 位置索引或语义 key**（low-level action code 仅单局内稳定） | `envs/match.py`、`tests/test_replay_consistency.py` |
| C4 | 并发统一走自建 **JSON-lines 子进程协议**（`python -m envs.rollout_worker`）；父进程并发排空子进程 stdout 再发下一批 | `envs/rollout.py`、`tests/test_rollout_subprocess.py` |
| C8 | 长任务：逐行流式落盘 + 按 `task_index` 断点续跑 + spec 指纹护栏；作业脱离 harness（tmux/setsid）跑；验收先核对原始记录行数 | `eval/arena.py`、`train/collect.py`、`tests/test_arena.py`、`tests/test_collect.py` |
| C9 | 日志入库：`reports/` 只放聚合摘要，逐事件明细与原始 JSONL 留 `data/`（gitignore） | `.gitignore`、`reports/README.md` |
| C10 | 观测只取 `notification.state`（信息隐藏版）；信息泄漏测试是合并硬门禁 | `tests/test_info_leak.py` |
| C11 | 每个训练 run 复制 `configs/engine.lock.example` 为 `engine.lock`，随 run 元数据保存（D4） | `configs/engine.lock` |
| C12 | 训练标签/价值目标只来自对局结果与观测；不做搜索值标注（搜索栈已移除，D33） | `train/data.py`、`tests/test_payload_format.py` |
| C13 | 集群作业模板（`scripts/cluster/`）留作将来集群适配起点 | `scripts/cluster/README.md`（D14） |

---

## 1. 目标与非目标

### 目标（按优先级）

1. **G1 强度**：给定牌组，纯策略 AI 在固定 20 套脚本对手池上稳定超过同牌组专家。
   验收按 D29/D32：≥3 个 deck 的配对 Δ `CI_low > 0`（≥800 对），且至少一个 deck `pooled ≥ 0.75`
   且非 teacher-limited matchup 全部 `≥0.45`；"stable PASS" 必须在两套互不相交的 1,600 配对局上复现。
2. **G2 可复现**：任意 checkpoint 的训练数据、引擎版本（`engine.lock`）、卡池、种子集可追溯；
   认证种子登记后不得复用。

### 非目标（v1 明确不做）

- **LLM 不参与强度验收**；LLM 辅助代码已移除（D33），不再维护双模式报分。
- 不做组牌/选牌/先手选择：牌组与先手是调用方的显式输入（D28）。
- 不做天梯/真人平台自动对战接入；不复刻游戏内 PvE 体验（NPC 仅调试辅助）。
- 不做产品化 UI/对外服务；Web 仅自用调试接口（D18）。

---

## 2. 主线数据流

```
gitcg notification.state（已隐藏对手私有信息）
  → reps.observation_encoder（公共状态 token + 公开动作历史 token）
  → CVPN：π(a | obs) 打分每个合法 option，V(obs) 估计胜率
  → 动作 → 引擎
```

训练与评测闭环：

```
脚本专家 vs 脚本专家（20 套池） --train.collect--> replays（逐局 JSONL，exact definition id）
  → scripts.datafirst_bc_store --> compact store
  → scripts.datafirst_bc_train（BC 底座；--loss pg + 整局 batch + KL 锚）
  → scripts.eval_protocol（20 对手 × 配对种子 × 双向；pooled / floor / 配对 Δ）
  → scripts.specialist_table / docs/STATUS.md
```

辅助线（保留，不进口径）：`npc/`（PvE 调试）、`web/`（人机调试界面）。二者复用 `envs` 与 `eval`，
状态见各自 README；引擎改动统一走 `engine-overlay/`。

---

## 3. 模块职责

| 目录 | 职责 |
|---|---|
| `envs/` | gitcg 封装、Player、`run_match`、多进程 rollout、通知合并 |
| `reps/` | 观测编码（公共状态 + 历史）、动作分层/adapter、牌组与公共状态工具 |
| `train/` | CVPN、采集数据、价值校准 |
| `agents/` | `neural`（checkpoint 推理）、`scripted`（20 套教师/对手）、`human`（调试） |
| `eval/` | 对手池、Wilson/cluster CI、配对 Δ、门禁、Elo |
| `scripts/` | 采集→store→训练→认证的可执行入口 |
| `kaggle/` | 远端训练节点（只训练，认证回本地） |
| `npc/`, `web/` | 调试辅助线（不进口径验收） |
| `engine-overlay/` | 引擎 overlay 与构建（notify 合并、PvE 数据） |

---

## 4. 里程碑与验收

| 里程碑 | 内容 | 状态 / 验收 |
|---|---|---|
| **M0 基座** | 引擎封装、rollout、日志、arena、20 套脚本池 | ✅ 同种子重放一致；吞吐与信息隐藏测试通过 |
| **M1 表示层** | observation_encoder、动作 adapter、历史通道 | ✅ 合法动作 100% 覆盖；信息泄漏测试是硬门禁；P0 parity 通过 |
| **M2 BC 基线** | 脚本专家语料 + 逐 deck BC | ✅ BC 能到专家 parity 附近，但从未显著超过教师（D24） |
| **M3 逐 deck PG 阶梯** | 整局 batch + KL 锚（D31），逐 deck 筛选/认证 | ✅ 当前 3 个 deck 达到认证标准（见 STATUS §1） |
| **M4 强度里程碑** | 纯策略对脚本池；D29/D32 判定 | ◐ stable PASS：shenhe / ungeo / dgeo；dvalin provisional |
| **M5 信用分配** | GAE/TD(λ) + 单独拟合 critic（W1-B 门禁） | ⏳ 下一步；critic 未过门禁不得开跑 |

**已完成的本地先行轨道**（L0–L5，历史）：环境/评测/表示层、CVPN 玩具闭环、fork 能力验证都已完成；
搜索蒸馏（S-A–S-C）与 LLM Agent 线已由 D23/D30/D33 关闭，不再作为里程碑。

### 4.4 NPC PvE（辅助实验，随时可能移除）

**状态：随时可能移除；当前不对其可用性作任何要求。** 历史门禁 PvE-v1（冻结牌组 ×
16 关 × 多种子，三星 ≥60%）只作记录，不再作为验收或排产依赖。入口见
`npc/README.md`、`docs/howto/npc-pve.md`。

---

## 5. 算力与部署

| 资源 | 用途 | 约束 |
|---|---|---|
| r55600 CPU（12 线程） | 采集、评测、认证、CPU 训练 | 主力；评测 worker 设 `OMP_NUM_THREADS=1` |
| WSL（4C/8G/MX550） | 分片采集/评测、小网试验 | 不承担认证口径 |
| GPU 机会窗口（10 vCPU/128G/4090 或 A800） | 放大训练/大批量 probe | 只做 GPU 训练；采集/评测留本地（D21） |
| 南大 LSF 集群 | 队列化训练/采集 | 模板 `scripts/cluster/`，按机器文档 |
| Kaggle T4 | 只训练 | 认证回本地 |

工程形态：无常驻服务；长任务断点续跑；CPU 采集与 GPU 训练解耦；`engine.lock` 随 run 保存。
机器细节只在 `docs/environments/`。

---

## 6. 关键设计决策（现行）

- **纯策略口径**：强度、训练门禁、阶梯全部不调用 LLM。
- **逐 deck specialist**：牌组是显式输入；单模型 20-deck 已有负结果（failures/004），不作为当前目标。
- **整局 batch + KL 锚**：PG 的 advantage 方差由"这批赢了哪几局"主导，必须 ≥50 局/步并锚住 warm-start（D31）。
- **认证证据标准**：两套不相交种子 × 1,600 配对局，`CI_low(Δ)>0` 且两半点估计 >0（D32）。
- **价值头门禁**：GAE 前 critic 必须过 W1-B（band 误差 <5pp、within-matchup AUC ≥0.55）；PG 后需重校准。
- **不做测试期搜索**：搜索 actor/teacher 均已关闭（D23/D30）。

---

## 7. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 种子集难度漂移（≈5pp） | D32 两套种子；认证种子登记、不复用 |
| 价值头 PG 后偏乐观 | 单独拟合 critic + W1-B 复检；优势 per-batch 归一化 |
| 训练集涨、引擎不涨 | 只认配对引擎 Δ；`val_ce` 仅用于 early stop |
| 信息泄漏 | 观测只走 `notification.state`；CI 硬门禁 |
| 卡池升级打断训练 | `engine.lock` 冻结，显式迁移开新 run |
| 引擎吞吐 | notify coalesce 已是默认（1.73×）；先 profile 再改引擎 |

---

## 8. 许可与合规

AGPL-3.0；卡面/素材版权归米哈游，训练产物不携带素材；`refs/` 只读；`data/`、checkpoint、密钥不入库。

---

## 9. 目录结构

```
genshin-GITCG/
├── PLAN.md / AGENTS.md / README.md
├── docs/                  # STATUS / PLAYBOOK / EVAL_PROTOCOL / failures / decisions / environments / howto
├── envs/  reps/  train/   # 主线：环境、表示、训练
├── agents/  eval/         # 推理/教师与对手、评测门禁
├── scripts/  kaggle/      # 采集/训练/认证入口；远端训练
├── npc/  web/             # 调试辅助线（保留，不进口径）
├── engine-overlay/        # 引擎 overlay 与构建
├── configs/               # engine.lock、PvE 数据
├── tests/                 # 信息泄漏、parity、重放、门禁
└── data/ reports/         # 数据（gitignore）与聚合证据
```

## 10. 当前路线

1. 结算 D32 账本（已完成：shenhe/ungeo/dgeo stable，dvalin provisional）。
2. **E4**：GAE/TD(λ) 试点——electro 求增益 → dvalin 解冻 → dgeo 非劣护栏；critic 必须单独拟合过 W1-B。
3. **E2**：electro 两轮 gb50 + 2×1600 认证。
4. 大批量变体（`--batch-games 200–800`）在 128G 机器上做诊断。

---
*本文档随决策变化更新；改主线/验收口径必须在 §0 追加决策记录。*
