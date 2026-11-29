# 引擎吞吐剖面：26× 差距不在语言（2026-11-22，0 新采集）

> 触发：用户提出"接集群"与"用 C++ 重写引擎"。外部调研发现已有同版本 C++ 移植
> （`ValentineChuu/gitcg-engine-cpp`，自称同局 ~22×），而我们是 **0.23 局/s/核**
> （819 局/h），差 ~26× —— 远超"JS→C++ 通常 3–5×"。所以先量，再决定。

## 方法

`scripts/profile_decision_path.py`：引擎通过回调驱动我们（`PolicyPlayer._decide`），
因此可以不改引擎、不改 `envs/`，只 monkeypatch 两个方法把一局切成四段：

| 段 | 含义 |
|---|---|
| `engine_and_binding` | 两次回调之间的全部时间：规则计算 + `exposeState` + protobuf 编码/解码 + FFI |
| `build_context` | `PolicyPlayer._build`：DecisionContext、实体属主表、骰子支付、合法性枚举 |
| `policy` | `choose()`：脚本规则评估 / 神经网络前向 |
| `notify_python` | 我们自己的 `on_notify`（只把 notification 存起来） |

复现：

```bash
python -m scripts.profile_decision_path --games 8 \
  --out reports/explore/engine_profile_20261122.json
```

## 结果（8 局 scripted×scripted，r55600 1 核，机器当时 load 14/12 → 绝对时间约慢 2×，比例不受影响）

| 段 | 秒 | 占比 | 每决策 |
|---|---:|---:|---:|
| **engine_and_binding** | 77.0 | **95.8%** | 83.2 ms |
| build_context | 2.2 | 2.5% | 2.2 ms |
| policy（脚本规则） | 1.2 | 1.4% | 1.2 ms |
| notify_python | 0.12 | 0.3% | 0.01 ms |

一局 469/4 ≈ 117 次决策、**3,914 个 notification（47 个/决策）**，每个约 1.1 KB
（一局 4.2 MB）。→ 每决策 83 ms 里，绝大部分不是我们的代码。

## 机制（读码确认，不是推测）

1. `packages/core/src/mutator.ts:385` 的 `notify()` 在**每一次 mutation** 后触发；
2. `packages/core/src/game.ts:353 notifyOneImpl()` 对**两个玩家各一次**调
   `exposeState(who, opt.state)` —— 把完整 `GameState` 摊平成 protobuf `State`；
3. `packages/cbinding/js/main.ts:369 #notify()` 立刻 `Notification.encode().finish()`
   跨 FFI 送到 Python；
4. `packages/pybinding/src/gitcg/game.py:39 on_notify()` 再 `ParseFromString`。

也就是：**每局 ~3,900 次 mutation × 2 个玩家 = ~7,800 次全量状态导出**，而我们真正
消费的只有"决策那一刻的最后一个状态"（~117 次）。导出量是需求量的 **~47×**。

## 结论

1. **瓶颈不在 Python 决策路径**（合计 3.9%），所以"优化 reps/上下文构造"没有意义；
   也不在 protobuf 体积（一局 4.2 MB，0.5 MB/s）。
2. **瓶颈是"每次 mutation 全量导出状态"这一契约**，语言无关：C++ 移植若保留同一契约会
   同样慢；它宣称的 22× 极可能来自**更瘦的 worker 协议（按需导出）**，而不是 C++ 本身。
3. 因此正确的第一步不是重写，也不是接第三方，而是**在我们自己的 overlay 里把 notify
   合并到决策点**（`game.ts` 的 `notifyOneImpl` 加一个 create-param 开关，pause 时强制发一次）。
   mutation 逐个通知的流只被 PvE 的 `event_sink` 使用，训练/采集路径不消费 → 用 flag 隔离。
4. 预期收益【估计】：导出次数 47× → ~1×。若导出确实主导，单局从 4.4 s 级降到 0.3–0.6 s
   级（**4–10×**），且是**同引擎**、无需等价性验收（终局与决策序列可逐位对拍）。
5. 这件事也解释了并行效率只有 ~50%：每个 worker 都在做同样的全量导出，属内存/分配带宽竞争。

## 判据（做与不做）

- 打好补丁后跑 L0 同款基准：**我方口径 ≥3×** 才继续投入；同时用
  `envs/parity.py` + `tests/test_engine_bridge.py` + D13 分叉契约验"终局/决策序列逐位一致"。
- 若 <3×，说明还有别的成本，再考虑第三方 C++ 引擎（此时也才有意义）。
