# reps — 观测/动作表示（PLAN.md §2 / M1，go/no-go 关卡）

> 接口/测试入口以本文件为准；当前状态见 [`docs/STATUS.md`](../docs/STATUS.md)，
> parity/数据格式见 [`docs/PLAYBOOK.md`](../docs/PLAYBOOK.md) §4。

`observation_encoder`（token 化，公私信息两段式 + 公开动作历史）、
`action_hierarchy` + `action_taxonomy.toml`（动作抽象/分层）、
`action_adapter`（抽象↔具体映射 + 合法化）。
验收：抽象动作 100% 覆盖合法具体动作 + adapter 往返测试通过。

## 模块

- `schema.py` / `snapshot.py`：`StateSnapshot` 等数据结构；从 `notification.state`（proto）或 `state.json()` 快照。
- `action_hierarchy.py` + `action_semantic_rules.py/.toml` + `non_action_semantic_rules.py/.toml` + `action_taxonomy.toml`：
  动作分层与 `HierarchicalActionCodebook` / `ActionLegalityEngine`。
- `action_adapter.py`：把具体请求（action/choose_active/reroll/select_card/switch_hands）枚举为候选
  `LowLevelActionSpec` + 响应载荷（`BuiltDecisionContext`）。
- `public_state.py`：`mask_state_for_player`（信息隐藏）+ 公共状态起点。
- `semantic_priors.py` / `agents.py` / `replay.py`：先验、legal-random/heuristic 基线、回放序列化。
- `observation_encoder.py` + `history.py` + `features.py` + `event_features.py` + `decks.py` + `opponent_identity.py`：
  token 化观测（公共信息 token + 历史 token + option 特征）。
- `belief_groups.py/.toml`：公共信念分组；只用于编码器的 belief target 标签（训练期诊断），
  不进入策略输入（信息泄漏门禁）。
- 信息泄漏硬门禁：`tests/test_info_leak.py`（只改对手隐藏信息的两个 context，编码**输入**必须一致；改公开信息必须变）。

历史通道的工程注意：新增 token 行必须走**零初始化加性旁路**（`docs/PLAYBOOK.md §7.5`），
不要直接并进 mean-pool。
