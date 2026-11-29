# agents — 策略与脚本对手

> 状态见 [`docs/STATUS.md`](../docs/STATUS.md)；有效方法见 [`docs/PLAYBOOK.md`](../docs/PLAYBOOK.md)。

| 文件 | 职责 |
|---|---|
| `neural.py` | `NeuralPolicy`：把 checkpoint 接回 `envs.Policy`；checkpoint 自带 encoder 配置，`neural:<ckpt>` 可直接用于采集/评测/自博弈 |
| `scripted/` | 从参考仓移植的 20 套脚本专家（`ExpertRuleAgent` + `deck_rules/` + registry/profiles/codec/assets/models）；既是教师也是固定评测池 |
| `human.py` | 终端人工输入策略（Web/`play_vs_ai` 调试用，不进口径） |

脚本专家的资产（卡名/标签/shareId）首次从公开 assets API 拉取并缓存到 `data/assets/`
（`GITCG_ASSETS_CACHE` / `GITCG_ASSETS_OFFLINE=1`），不随仓库分发。

搜索/LLM 辅助 agent 已移除（D33）。
