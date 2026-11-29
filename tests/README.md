# tests — 关键测试（全部进 CI）

信息泄漏、action adapter 往返、同种子重放、评测统计与门禁。当前数量以
`python -m pytest --collect-only -q` 为准。

## 运行

```bash
python -m pytest -q -m "not slow"   # 快速门禁
python -m pytest -q                 # 含慢测（引擎完整对局）
```

## 主线硬门禁

- `test_info_leak.py`（slow）：只改对手隐藏信息的两份 context，编码**输入**逐字段一致；改公开信息必须可见。
- `test_info_hiding.py`：`public_state.mask_state_for_player` 隐藏对手手牌/骰子/牌堆、保留己方与公开信息、幂等。
- `test_feature_parity.py` / `test_payload_format.py`：compact exact definition id、store ↔ engine parity、载荷往返。
- `test_replay_consistency.py`（slow）/ `test_arena.py`（slow）：同种子重放与多进程结果一致。
- `test_action_adapter.py`：抽象动作 100% 覆盖合法具体动作；非法回退为 0。
- `test_eval_protocol.py` / `test_eval_seed.py` / `test_floor_exemption.py` / `test_stats.py` / `test_ladder.py`：
  Wilson/cluster CI、配对 Δ、D25 floor 豁免、Elo。
- `test_policy_gradient.py` / `test_game_batches.py` / `test_bc_scale_store.py`：PG 数值稳定、整局 batch、store 去重。
- `test_privileged_critic.py` / `test_history_*.py`：特权 critic 只进 value、历史通道零初始化旁路、checkpoint 标记。
- `test_model_transformer.py` / `test_neural_policy_seed.py` / `test_id_embeddings.py`：模型与推理复现。
- `test_value_calibration.py`：Platt/ECE/AUC/门禁（含等宽分箱与 n<30 忽略）。
- `test_collect.py` / `test_rollout_*.py`：采集续跑、撕裂行容错、子进程协议。
- `test_jsonl.py` / `test_import_deck.py` / `test_match_events.py` / `test_env_smoke.py`：基础件与对局冒烟。

## 辅助线

- `test_npc_*.py` / `test_stage_rules*.py`：NPC PvE 规格、策略、目标判定与门禁。
- `test_web_*.py` / `test_human_policy.py` / `test_probe_stall.py`：Web 调试接口与人工输入。
