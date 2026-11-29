# reports — 一次性实验证据

> **这里不是当前状态**。当前基线/排产见 [`docs/STATUS.md`](../docs/STATUS.md)；
> 有效方法见 [`docs/PLAYBOOK.md`](../docs/PLAYBOOK.md)；失败/重开见 [`docs/failures/`](../docs/failures/)。
> 报告只放聚合证据、命令、产物路径；原始逐局/逐事件数据在 `data/`（gitignore）。

## 当前最重要

| 文件 | 内容 |
|---|---|
| [`SPECIALISTS.md`](./SPECIALISTS.md) | 逐 deck 认证最优臂（自动生成；按 Δ 排序，权威判定看 STATUS §1） |
| [`explore/cert_dgeo_s11200.json`](./explore/cert_dgeo_s11200.json) / [`s11300`](./explore/cert_dgeo_s11300.json) | dgeo 两套 1,600 配对认证 |
| [`explore/cert_shenhe2_s10500.json`](./explore/cert_shenhe2_s10500.json) / [`s10700`](./explore/cert_shenhe2_s10700.json) | shenhe 两套认证 |
| [`explore/cert_ungeo3_s10800.json`](./explore/cert_ungeo3_s10800.json) / [`s10900`](./explore/cert_ungeo3_s10900.json) | ungeo 两套认证 |
| [`explore/cert_r7_gb50_s10300.json`](./explore/cert_r7_gb50_s10300.json) / [`s10600`](./explore/cert_r7_gb50_s10600.json) | dvalin 两套（第二套未复现 → provisional） |
| [`explore/dvalin_third_pass_20261121.md`](./explore/dvalin_third_pass_20261121.md) | 整局 batch PG 突破 dvalin 平台期的完整链路 |
| [`explore/next_plan_20261121.md`](./explore/next_plan_20261121.md) | deck 分诊、杠杆排序、D32 证据标准、算力映射 |
| [`explore/value_truth_20261121.md`](./explore/value_truth_20261121.md) / [`value_gate_20261121.md`](./explore/value_gate_20261121.md) | 价值头真值测试与 W1-B 门禁（GAE 前置） |
| [`explore/engine_profile_20261122.md`](./explore/engine_profile_20261122.md) / [`notify_coalesce_20261122.md`](./explore/notify_coalesce_20261122.md) | 引擎吞吐剖面与 notify 合并（1.73×） |
| [`explore/p0_parity_20261027.md`](./explore/p0_parity_20261027.md) | P0 parity / exact id / A2 复核 |
| [`explore/literature_review.md`](./explore/literature_review.md) / [`explore/lit/`](./explore/lit/) | 文献线与可执行结论 |
| [`npc/pve_v1_gate.md`](./npc/pve_v1_gate.md) | NPC PvE 门禁（辅助线） |

## 分类

- **认证/筛选**：`explore/cert_*.json`、`explore/screen_*.json`。
- **训练/PG**：`train/r6_*.json`、`train/r7_*.json`、`train/hh_*.json`、`train/value_calib_*.{json,md}`。
- **搜索负结果（保留作证据）**：`search/*`（D23/D30 已关闭，不复活）。
- **评测/引擎**：`explore/eval_protocol_smoke.json`、`explore/engine_profile_*`、`explore/notify_*`、`benchmarks/`。
- **NPC PvE**：`npc/`。
- **文献/审计**：`explore/lit/`、`explore/literature_review.md`。

## 规则

1. **报告是证据，不是状态**：不要把“下一步”写进报告；状态进 `docs/STATUS.md`。
2. **数字带口径**：deck / policy / seeds / n / gate / date；禁止只写 pooled。
3. **生成文档勿手改**：`SPECIALISTS.md` 由 `python -m scripts.specialist_table` 生成。
4. **只留最新有效内容**：未被引用且过期的证据可清理；被引用/当月/索引保留。
5. **失效报告不静默删**：先移到 git 历史可追溯，原因写进 commit message；若能否定一条研究路线，补进 `docs/failures/`。

## 常用命令

```bash
python -m scripts.eval_protocol --sample-sizes
python -m scripts.specialist_table                 # 生成 SPECIALISTS.md
python -m scripts.compare_eval_runs <tag_a> <tag_b>
```
