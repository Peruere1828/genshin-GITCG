# STATUS — 当前状态（2026-11-29）

> 只写“现在有效”的事实。历史与一次性结果见 `reports/`；失败归因见 `docs/failures/`。
> 所有胜率默认是**纯策略**、固定 20 套脚本池、双方各半、配对种子；门禁口径见 `docs/EVAL_PROTOCOL.md`。
> 搜索栈与 LLM 辅助已移除（D33）；NPC PvE / Web 是保留的调试辅助线，不进口径。

## 1. 当前最强的已认证策略

| deck | arm | pooled | 同 deck 专家 | 配对 Δ [95% CI] | 配对数 | floor 违规 | 门禁 |
|---|---|---:|---:|---:|---:|---:|---|
| `double_geo_navia` | `rl_dgeo3_double_geo_navia` | **0.881 / 0.894** | 0.694 / 0.707 | **+0.187** [+0.163,+0.211] / [+0.162,+0.212] | **1600×2** | 0 | **STABLE PASS** |
| `unyielding_geo` | `rl_ungeo3_unyielding_geo` | **0.911 / 0.888** | 0.833 / 0.842 | **+0.078** [+0.057,+0.098] / **+0.046** [+0.025,+0.066] | **1600×2** | 0 | **STABLE PASS** |
| `shenhe_double_swirl` | `rl_shenhe2_shenhe_double_swirl` | **0.757 / 0.768** | 0.658 / 0.671 | **+0.099** [+0.074,+0.124] / **+0.097** [+0.073,+0.121] | **1600×2** | 0（D25 豁免 2） | **STABLE PASS** |
| `dvalin_bonk` | `r7_gb50_lr2e5_e2_s0` | 0.765 / **0.745** | 0.734 / 0.731 | +0.031 [+0.008,+0.053] / **+0.014 [−0.010,+0.038]** | **1600×2** | 0（D25 豁免 2） | **provisional** |

- **D32 账本（两套互不相交 1,600 配对局）**：dgeo / ungeo / shenhe 两套都满足 `CI_low(Δ)>0` 且两点估计 >0；
  dvalin 第二套未复现（pooled 0.745 <0.75、Δ CI 含 0）→ **provisional，阶梯冻结**，下次必须换机制（E4 GAE）。
- 证据：`reports/explore/cert_*_{s10xxx,s11xxx}.json`；dgeo 为 `cert_dgeo_s11200/s11300`。
- 生成源：`python -m scripts.specialist_table` → `reports/SPECIALISTS.md`（自动表按 Δ 排序，权威判定看本表）。

## 2. 通用 BC 基线（A0，历史对照）

| deck | A0 pooled | 说明 |
|---|---:|---|
| `double_geo_navia` | 0.720 | `h4m e150` 4-deck 通用 BC；400 配对 |
| `unyielding_geo` | 0.828 | 同上 |
| `dvalin_bonk` | 0.760 | 同上 |

- BC 能到专家 parity 附近，但从未显著超过教师（D24、failures/005）；强度来自逐 deck PG 阶梯（D31）。
- A2（identity embeddings）判无效（D25）；不要用 A0i/A0i_noid 当通用底座。

## 3. 当前门禁状态

| 项 | 状态 | 证据 |
|---|---|---|
| parity harness（store↔engine 逐元素） | ✅ | `envs/parity.py`、`scripts/parity_store_live.py`、`tests/test_feature_parity.py` |
| 信息隐藏 / 信息泄漏 | ✅ | `tests/test_info_leak.py`（CI 硬门禁） |
| compact exact definition id | ✅ | 新语料 85,573/85,573 决策带 exact id |
| 引擎通知合并（coalesce） | ✅ 默认 | `GITCG_NOTIFY_MODE=coalesce`；1.73×；`check_notify_parity` 全一致（PLAYBOOK §7.8） |
| 价值头 W1-B 门禁 | ✅ BC 臂 / ❌ PG 臂 | BC band 3.3pp / AUC 0.714；PG 后 13.1pp（`reports/explore/value_gate_20261121.md`） |

## 4. 当前排产

> 训练一律用 D31 recipe（`--batch-games 50 --pg-anchor-kl 0.2 --epochs 2`，lr 2e-5）；
> 认证一律按 D32（两套不相交种子 × 1,600 局）。

| # | 实验 | 目的 | 停止条件 |
|---|---|---|---|
| **E1** | D32 证据债 | 结算 shenhe/ungeo/dgeo/dvalin | ✅ 完成：3 stable + 1 provisional |
| **E2** | `electro_manifestation_nuke`：2 轮 gb50 + 2×1600 | 第 4 个 stable PASS | 第 2 轮筛 Δ ≤0 → 停阶梯 |
| **E3** | dvalin 解冻：**换机制**（E4 的 GAE critic），不再加种子 | 把 provisional 拉回 stable | 新机制筛 Δ ≤0 → 保 `r7_gb50` 不动 |
| **E4** | TD(λ)/GAE 信用分配试点：electro 求增益 → dvalin → dgeo 非劣 | 唯一可能 >5pp 的机制杠杆 | critic 不过 W1-B → 先单独拟合，不跑 GAE |
| 大批量 probe | `--batch-games 200–800`（128G 机器，0 采集） | 把批内胜率噪声 7pp→~2pp | store 涨引擎不涨 → 停 |

**在跑（2026-11-29，P0–P2）**

- **P0 已完成（D34）**：paired 门禁改最保守 CI、D32 代码化（`scripts/certify_deck` / `verify_cert`）、
  按功效定 N。复算结果：dgeo/ungeo/shenhe 三个 STABLE PASS 在 conservative CI 下不变，
  **dvalin 降为 fail**（+2.2pp 效应、D32 功效 0.16，需 6,400 对/半）。
- **P1 第一次尝试（v21，12/12 runs OK）判为无效，两个缺陷已修**：
  ① `--critic-only` 经共享 trunk 反传，所谓"冻结策略"实际漂了（val_acc 0.819 → 0.776）；
  ② 冻结 critic 的 PG 臂沿用联合训练 critic 的 lr（KL 0.27/0.86，对照 0.013）。
  修法：value 输入 detach（`detach_value_input`）+ `p1b` lr 阶梯（λ=0.95，lr 2e-6/5e-6/1e-5 + 同 lr 对照）。
  **v24 (`p1b`) 已排队**；只有 KL<0.05 的那一档进 3-seed 比较。
- **P1 在 Kaggle 上跑通（`fmyh1828/gitcg-train-cpu`，mode `p1b_cpu`，5/5 ok，60 min）**：
  GPU 队列被"batch GPU session 2"卡住（配额只用了 0.74/30h），改用 CPU kernel；
  `p1b_critic_pub` 的 val_acc **8 个 epoch 恒为 0.8194** → trunk 冻结成功；
  KL 阶梯（Kaggle / 本地）：lr 2e-6 0.0016/0.0013、5e-6 0.0044/0.0045、1e-5 0.0083/0.0125，
  cal 5e-6 0.0036/0.0055 → **gae 与 cal 在 5e-6 上 KL 匹配（0.0044 vs 0.0036）**。
- **P1 引擎结论（D34 规模：seeds 13200+，3,200 配对局）**：gae95_lr5e6 vs cal_lr5e6
  Δ **+0.0022** [−0.006,+0.010]，conservative CI_low −0.006，非劣通过，n=3,200（SE≈0.4pp）
  → **GAE 与同 KL 的冻结-critic 对照无可测差异（≥1.3pp 的增益可排除）**。
  先前 800 局的 −1.6pp 是噪声（同一对臂、不同种子），不再引用；
  vs 来源 `tg3` 的 +0.6pp 同样只是 null。
- **P2 第一次结果（v23，4 臂 OK + 本地复现）：结构化特权 critic 不成立**。同一 2000 局
  expert-vs-expert 语料、同一 eval 划分（9,000 样本，按局 5 折）：
  init `tg3` band 11.0pp / AUC 0.782；public critic 9.1 / 8.7pp、AUC 0.786 / 0.772；
  **structured(41 维) 9.5 / 14.4pp、AUC 0.774 / 0.789**。三者都不过 W1-B（band <5pp），
  且结构化不优于 public → 该语料上瓶颈是 critic 拟合/标签，不是特权通道；
  PG 轮不启动（判据是"struct 必须优于 pub 才进 PG"）。
  证据：`reports/train/value_calib_p2_{tg3,pub,struct}.json`、`..._kaggle_{arm}_s{0,1}.json`。
- **P2 自我对局语料（`p2_struct_sp`，teacher=tg3#t=1.0）三 seed 后判否**：
  band(struct) **4.9 / 7.3 / 8.8pp**、band(public) **6.2 / 10.0 / 4.0pp**、init 5.6pp
  → struct 均值 7.0、public 均值 6.7：两 seed 时"struct 更好"的趋势在第 3 个 seed 反转。
  **结论：41 维结构化特权不改善 critic；4.9pp 那次是 seed 运气。**
  附带方法学结论：同一语料同一配方只换训练种子，band 就在 **4.0–10.0pp** 间跳，
  远大于要测的 1–3pp → **W1-B 门禁本身也必须 ≥3 seeds 取均值**（与 D34 对胜率的要求同构）。

**已冻结**：搜索（D23/D30）、LLM 辅助（D33）、shared generalist（failures/004）、
弱 deck 课程（40–80 局/matchup 噪声上优化）、把绝对强度当唯一主指标。

## 5. 评测与统计口径

- **筛选**：400 配对局只抓大效应；**认证**：两套 1,600 配对局（D32）。
- **非劣**：`CI_low ≥ −0.02` 需 ~1,400 局；superiority 5pp 需 800–1,120 局；3pp 需 2,000–3,000 局。
- **floor**：绝对 floor + 相对同 deck 专家；teacher-limited matchup（expert Wilson low <45%）豁免（D25）。
- **model selection**：`val_ce` early stop + 引擎配对筛选；**不看 val_acc**。
- **引擎口径**：`GITCG_NOTIFY_MODE` 进 `runtime_metadata`，报告必须写明。

## 6. 阻塞与已知风险

1. **GPU 窗口不可随时可用**：放大训练依赖机会算力；采集/评测留本地（D21）。
2. **CPU 是共享资源**：采集/评测/训练不要同时开满；评测 worker 设 `OMP_NUM_THREADS=1`。
3. **种子集漂移**：pooled 与阻塞 matchup 随种子集漂 ±5pp；单套认证只记 provisional（D32）。
4. **PG 后价值头偏乐观**：GAE 前必须单独拟合 critic 并复检 W1-B。
5. **旧 compact 语料**缺 exact id，只能用于非 id 模型或重采。

## 7. 相关入口

- 有效方法：`docs/PLAYBOOK.md`
- 失败/重开：`docs/failures/README.md`
- 机器环境：`docs/environments/README.md`
- 评测协议：`docs/EVAL_PROTOCOL.md`
- 决策索引：`docs/decisions/README.md`
