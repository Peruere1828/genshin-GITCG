# PLAYBOOK — 已认证的有效方法

> 只收“通过完整门禁”的方法。每条必须写：适用条件、证据、命令、停止条件。
> 失败方法见 `docs/failures/`；一次性实验证据见 `reports/`。

## 1. 逐 deck 的 PG 剥削阶梯（当前最强方法）

**适用条件**

- 固定 20 套脚本对手池；目标是**剥削**而不是 Nash。
- 只对 **parity+** 的 deck 开阶梯：底座 BC 对同 deck 专家的配对 Δ 下界 ≥ −0.02，且 `fallback/error = 0`。
- 结构性劣势 deck（Skirk 系、SA）不进阶梯；先换 deck 或补 teacher。

**方法**（D31 现行配方）

1. 底座：该 deck 认证最优的 BC 臂（不是共享 anchor）；先确认 parity 与 `fallback/error = 0`。
2. 采集：当前策略 `#t=1.0` 自对弈 2,000 局（20 对手 × 100 seeds），每轮换新种子。
3. 更新：`--loss pg --batch-games 50 --batch-samples-cap 8192 --epochs 2 --lr 2e-5 --pg-anchor-kl 0.2
   --pg-entropy 0.01 --grad-clip 1.0`，从当前策略 `--init-from`。
   **不要用旧的 lr 3e-5 / 1 epoch**：整局 batch 每步梯度强得多，参数必须按 §7.7 的响应曲线重标。
4. 筛选：`eval_protocol` 20 对手 × 20 seeds × 双向 = 800 配对局；只看配对 Δ 点估计与 CI。
5. 认证：按 D32 跑**两套互不相交的 1,600 配对局**；两套都 `CI_low(Δ)>0` 且点估计 >0 才是 stable PASS，
   单套只记 provisional。

**证据（D32 结算后）**

| deck | 套 1 pooled / Δ | 套 2 pooled / Δ | 判定 |
|---|---|---|---|
| `double_geo_navia` | 0.881 / +0.187 [+0.163,+0.211] | 0.894 / +0.187 [+0.162,+0.212] | **STABLE PASS** |
| `unyielding_geo` | 0.911 / +0.078 [+0.057,+0.098] | 0.888 / +0.046 [+0.025,+0.066] | **STABLE PASS** |
| `shenhe_double_swirl` | 0.757 / +0.099 [+0.074,+0.124] | 0.768 / +0.097 [+0.073,+0.121] | **STABLE PASS** |
| `dvalin_bonk` | 0.765 / +0.031 [+0.008,+0.053] | 0.745 / +0.014 [−0.010,+0.038] | **provisional**（冻结阶梯） |

来源：`reports/explore/cert_*`、`reports/SPECIALISTS.md`、`reports/explore/next_plan_20261121.md`。

**命令**

```bash
bash kaggle/grids/run_single_deck_rl.sh <deck> <tag> <teacher-ckpt> <collect-seed> 100 <eval-seed>
python -m scripts.eval_protocol --contestant neural:<ckpt> --contestant-deck <deck> \
  --seeds 40 --seed-start <fresh> --workers 10 --strict-ci \
  --baseline expert:<deck> --tag <tag>
python -m scripts.specialist_table    # 生成 reports/SPECIALISTS.md
```

**停止条件**

- 连续两轮 Δ 不涨或为负 → 停，不要继续加轮。
- 底座不是 parity+ → 先修底座，不要开 PG。
- 单套认证通过但第二套不复现 → 降 provisional 并冻结该 deck 的阶梯（D32）；下次换机制（如 GAE）。
- 同种子对照不复现 → 视为种子运气，不进 PLAYBOOK。

## 2. 逐 deck 的稠密 BC 底座

**适用条件**

- 每个 deck 独立训练；不要 20-deck 单模型（见 failures/004）。
- 语料是 expert-vs-expert，且每 matchup 有足够局数；episode 预算 ≥15（6 ep 会被欠训练截断）。

**证据**

- 3/7 组首次过 pooled ≥0.50（strict cluster CI）：dvalin 0.701 / ungeo 0.709 / dgeo 0.689。
- BC 从未显著超过同 deck 专家；最好统计打平。
- 数据量 8k→48k（同 epoch）不显著；5→15 ep 有显著增益（+0.076）。
- 来源：`reports/datafirst_bc.md`、`reports/train/bc_scale_datafirst.md`。

**命令**

```bash
python -m train.collect --deck <deck> --all-opponents --seed-start 0 --seed-count 80 \
  --workers 8 --tag dfbc_<deck>_c80 --format compact --no-privileged-state
python -m scripts.datafirst_bc_store --replays data/replays/dfbc_<deck>_c80 \
  --store-cache data/store/<deck>.pt --val-every 10
python -m scripts.datafirst_bc_train --store-cache data/store/<deck>.pt \
  --d-model 256 --epochs 15 --train-limit 50000 --val-limit 4000 \
  --save-best --out data/checkpoints/<deck>_d256.pt
```

**停止条件**

- 配对 Δ 显著低于专家 → 先加 epoch/密度，不要换更大的网络。
- val_acc 涨但引擎不涨 → 回到 parity/特征检查，不要继续调结构。

## 3. 固定评测协议（所有强度声明必须走它）

- `scripts/eval_protocol.py`：固定 20 脚本池、配对种子、双方各半、Wilson + opponent-cluster CI、floor、Elo、exploitability 下界。
- 认证：≥20 seeds（800 局）只判 ≥6pp；非劣/4–5pp 用 1,400–1,600 局；3pp 需 2,000–3,000 局。
- **方法选型（2026-11-29 P0）**：改机制时用**同种子 arm-vs-arm** 配对 Δ 当主指标
  （`scripts.compare_eval_runs a b`），不要用"对专家 Δ"。实测同种子配对 SE 更小
  （008：400 对 SE 1.54pp → 3,200 对 ≈0.54pp），而 vs-expert 在 1,600 对时 SE≈1.2pp。
- **认证判定走代码**：`scripts.certify_deck --deck --a <set1> --b <set2>`（D32 两半），
  CI 默认取 naive/opponent-t/bootstrap 三者的**最小值**；`scripts.verify_cert` 可复算历史报告。
  1,600 对只对 ≥4pp 有效（EVAL_PROTOCOL §2.3），2pp 效应要 6,400 对/半。
- 预注册：假设 / 臂 / 主指标 / 样本量 / 停止条件写在实验前；不在同一批种子上选型又报分。
- **不要用 `val_acc` 做 model selection**；A2 的 val_acc 与引擎胜率可完全反向。

**命令**

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.eval_protocol --contestant neural:<ckpt> --contestant-deck <deck> \
  --seeds 20 --seed-start <fresh> --workers 10 --strict-ci \
  --baseline expert:<deck> --tag <tag>
python -m scripts.compare_eval_runs <tag_a> <tag_b>
```

协议全文：`docs/EVAL_PROTOCOL.md`。

## 4. Parity 门禁（新结构训练前）

- 同一 `(deck, opponent, seed, step)` 对比 replay/store 与 live engine 的 token/option；definition 列按**整数 id** 比。
- 旧 compact fp16 语料会失败（152 卡→28 id）；新 compact 必须带 exact int id sidecar。
- 在 parity PASS 前，冻结新结构训练（A3/A4/A5/id/FiLM/candidate attention）。

**命令**

```bash
python -m scripts.parity_store_live --replay-dir data/replays/<tag> \
  --deck <deck> --opponent <opponent> --seed <seed> --limit 5 --strict
python -m pytest tests/test_feature_parity.py -q
```

证据：`reports/explore/p0_parity_20261027.md`。

## 5. 可续跑采集 / compact 数据平面

- `train.collect`：一行一局、manifest 指纹护栏、按 `task_index` 断点续跑；父进程流式落盘，不再线性吃内存。
- compact：fp16 base64（体积 ~0.54×/0.45×）；**新语料必须带 exact definition id**（`token_definition_ids`/`option_definition_ids`）。
- 采集/训练解耦：r55600/WSL 采集 → 存储 → A800 GPU 训练；A800 不做采集/评测（D21）。

**命令**

```bash
python -m train.collect --deck <deck> --all-opponents --seed-start 0 --seed-count 20 \
  --workers 8 --tag <tag> --format compact --no-privileged-state
python -m scripts.datafirst_bc_store --replays data/replays/<tag> --store-cache data/store/<tag>.pt
```

## 6. NPC PvE 调试系统（辅助实验，随时可能移除）

- **随时可能移除；不对可用性作任何要求**，不参与强度验收（D33）。
- 门禁 PvE-v1：`configs/npc/contestant_deck.json` × 16 关 × 多种子，三星 ≥60%；当前 PASS 74.7%，但支援区/多轮挑战与游戏内机制不一致需标注。
- 入口：`npc/README.md`、`configs/npc/README.md`、`docs/howto/npc-pve.md`。

## 7. Web 人机调试接口（辅助线，不进口径）

- 定位：对 AI 的调试接口；**不参与强度验收**（D33 保留）。
- 能力：standalone overlay、浏览器↔Python 桥、按 `(session, who)` 隔离、`/notify` seq 护栏、反选、NPC 阵容、续局、逐决策日志。
- 入口：`web/README.md`、`docs/howto/web-debug.md`。

## 7.5 给 mean-pool 模型加新输入通道（零初始化旁路）

适用：CVPN（masked mean-pool）要新增一类 token 行或一路标量输入（history、对手统计、特权状态）。

1. **不要把新行并进原来的池化**：平均值会把原向量位移出训练分布。实测：给 dvalin teacher
   追加 32 行历史，未训练时 val_acc 0.871 → **0.368**，1 epoch 训练救不回来。
2. **单独池化 + 零初始化加性投影**：
   `g = mean(public rows) + Linear_zero_init(mean(new rows))`。
   `weight` 与 `bias` 都初始化为 0 → 初始时 `g` 与旧模型**逐位相同**，
   于是 `--init-from` 旧 checkpoint 无损，A/B 里"新通道"是唯一变量。
3. 没有新行时（空 mask）必须返回**精确 0**，这样老数据/老路径永远不受影响。
4. 验收两条：新配置与旧配置在同一 batch 上 logits/value `torch.equal`；
   在真实 store 上未训练时的 val_acc 必须等于原模型（本次：0.8710 → 0.8710）。
5. 训练侧要有"输入格式标记"（`encoder_config['include_history']`），
   否则旧 checkpoint 会被喂进它没见过的 token 而不报错——评测数字会静默漂移。

**注意**：这条只保证"不破坏"，不保证"有用"。本次 history/特权实测都是零增益，见 `failures/008`。

## 7.6 PG 必须加 KL 锚（方差控制）

`--loss pg` 单 epoch、lr 3e-5 的更新量在 seed 间可达 **±10pp 胜率**（同数据同 recipe：
+0.015 / −0.128）。这会把任何 2–3pp 的特征效应埋掉。

做法：`--pg-anchor-kl 0.1–0.2`（`KL(π‖π_init)`，`π_init` = `--init-from` 那个 checkpoint），
实测 3 个 seed 的 val_acc 极差 **7pp → 3pp**，引擎 Δ 收敛到 teacher 水平（不再是随机游走）。

```bash
python -m scripts.datafirst_bc_train --store-cache <store> --init-from <teacher> \
  --loss pg --lr 3e-5 --pg-anchor-kl 0.1 --grad-clip 1.0 --epochs 1 ...
```

判据：**任何新的 PG 结论必须带 ≥3 seeds**，并报告 seed 间极差；单 seed 不作为证据。

## 7.7 低方差 PG：整局 batch（≥50 局/步）+ 步长响应曲线

**问题**：`--batch-size 256` 只有 ≈5 局，局内回报是常数 → advantage 的方差由"这批赢了哪几局"主导。
同配方换 seed，引擎 Δ 从 +0.015 摆到 −0.128（`failures/008`）。

**做法**：`--batch-games 50`（按 `(deck, opponent, seed)` 聚整局，局不拆；`--batch-samples-cap`
限内存），`--pg-anchor-kl` 防漂移。

**关键：整局 batch 每步的梯度强得多**，lr 必须跟着往下调，不能沿用 3e-5。先用 1–2 个 epoch
量出「lr → KL → val_acc」响应，再定参。实测（2,000 局自博弈数据、50 局/步、anchor 0.2）：

| lr | 2 epoch 后 KL | val_acc | 结论 |
|---:|---:|---:|---|
| 1e-5 | 0.005 | 0.864 | 太保守，等于没训 |
| **2e-5** | **0.013** | **0.859** | **可用；认证 Δ +0.031 [+0.008,+0.053]** |
| 3e-5 | 0.173 | 0.775 | 掉太多 |
| 1.5e-4 × 4ep | — | 0.28–0.49 | 崩 |

参考配方（dvalin 第三个 PASS 就是这条）：

```bash
python -m scripts.datafirst_bc_train --store-cache <selfplay store> \
  --init-from <BC 臂> --loss pg --batch-games 50 --batch-samples-cap 8192 \
  --epochs 2 --lr 2e-5 --pg-anchor-kl 0.2 --pg-entropy 0.01 --grad-clip 1.0 --no-privileged ...
```

判据：3 seeds 的 val_acc 极差 <1pp 且 KL <0.05 才算"稳"；再用 800 配对局筛选，
Δ CI_low > 0 才进 1600 局认证。

## 7.8 引擎吞吐：先合并 notify，别重写引擎

**症状**：单核 0.23 局/s（819 局/h），比第三方 C++ 移植宣称的 6 局/s 慢 ~26×，看起来该重写。

**先量**：`python -m scripts.profile_decision_path --games 8`（不改引擎、不改 `envs/`）。
实测 8 局切四段：**引擎+绑定 95.8%**、上下文构造 2.5%、策略 1.4%、`on_notify` 0.3%
（`reports/explore/engine_profile_20261122.md`）。

**根因**：`mutator.notify()` 在**每一次 mutation** 后触发 → `game.ts:353 notifyOneImpl`
对**两个座位各导出一次完整状态**（protobuf，1.1KB）→ FFI → Python 解码。一局 3,914 次
（47 个/决策），而我们只在决策时刻读 1 次 —— **导出量是需求的 47×**。

**做法**：overlay 里加 `GITCG_ATTR_NOTIFY_MODE`（游戏属性 2100）。开合并后
`notifyOneImpl` 只置 `pendingNotify[who]`，新增的 `flushPendingNotify(who)` 在 **`rpc()` 内、
调用 `io.rpc` 之前**把当前状态发给该座位一次。决策时看到的状态与逐 mutation 契约**逐位相同**。

**默认已开**（`envs.match.DEFAULT_NOTIFY_MODE = "coalesce"`）；`GITCG_NOTIFY_MODE=full`
可退回上游行为。仍在 `full` 的只有三处：`record_events=True`（PvE 五星判定）、`scripts/probe_stall.py`、
以及任何读 `notification.mutation` 的调试工具。

```bash
python -m scripts.check_notify_parity --games 20      # 门禁：必须全一致
python -m envs.benchmark --games 40 --workers 10      # 新机/新引擎后重测
```

**实测**：单进程 CPU **1.73×**（11.6 → 6.7 s/局）；10 worker 聚合 3,560 → **5,721 局/h（1.61×）**；
notification 47 → 1.0 个/决策。等价性：`check_notify_parity` 在 scripted 20 局、neural 5 局上
**胜负/回合/决策码序列/合法选项顺序/终局 JSON 全一致**。`GITCG_NOTIFY_MODE` 会进
`runtime_metadata`，报告要写这个口径。

**别做的事**：不要为此重写引擎。合并后剩下的 ~60% 是"每次 mutation 复制状态"（immer 写时复制），
与语言无关；换 C++ 只在换成廉价 mutation 表示（arena/结构共享）时才有额外收益。
`record_events=True` / `probe_stall` / PvE 要 mutation 流，必须留在 `full` 模式。

## 7.9 价值头门禁（GAE 前置）

`--loss pg` 的 advantage 是 `G − V`；价值头偏乐观会压缩所有 advantage。开 GAE/TD(λ) 前：

```bash
python -m scripts.fit_value_calibration --store <store> --checkpoint <ckpt> \
  --folds 5 --out reports/train/value_calib_<tag>.json --report reports/train/value_calib_<tag>.md
```

- 门禁：`[0.2,0.8]` 内最差分箱误差 **<5pp**（忽略 n<30 的箱）且 within-matchup AUC **≥0.55**。
- 分箱**等宽**（分位数分箱会切碎并列预测）；评估用**按局分组的 5 折 CV**（拟合与评估不共享局）。
- 实测：BC 臂 PASS（band 3.3pp / AUC 0.714）；PG 后 FAIL（band 13.1pp，Platt 救到 5.2pp）。
- 结论：**critic 必须单独拟合/每轮重校准**；不要沿用"策略与 critic 一起训"。

## 8. 不要写进 PLAYBOOK 的东西

- 只有一次 run、没有独立种子复验的 +Δ。
- `val_acc`/训练损失涨、引擎不涨的“改进”。
- AWR/Q/DMC/搜索蒸馏/胜局筛选/matchup 重加权/20-deck 单模型（均已有负结果，见 `docs/failures/`；
  对应实验代码已在 D33 清理）。
- LLM 辅助强度（已从代码移除，D33）；搜索 actor/teacher（D23/D30）。
- 未过 parity 的新结构（id、FiLM、candidate attention）。
