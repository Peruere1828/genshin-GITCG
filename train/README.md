# train — 训练内核（PLAN.md §2 / M2–M5）

> 当前状态/排产见 [`docs/STATUS.md`](../docs/STATUS.md)；有效训练方法见 [`docs/PLAYBOOK.md`](../docs/PLAYBOOK.md)。

| 文件 | 职责 |
|---|---|
| `model.py` | `CVPN` / `TransformerCVPN`：token 池化（或注意力）→ 每个合法 option 打分 + 价值头；支持 id embeddings、特权 critic、历史旁路 |
| `data.py` | `collect_samples`：脚本教师打对局，把每个决策编码成样本；teacher 动作用 **option 位置索引**保存，价值目标 = 该局结果 |
| `collect.py` / `collect_worker.py` | 可续跑分片采集：一行一局、manifest 指纹 + `engine.lock`、逐局流式落盘 |
| `value_calibration.py` | Platt 校准、等宽分箱 ECE、AUC、W1-B 门禁报告 |

## 训练入口（在 `scripts/`）

```bash
# 采集
python -m train.collect --deck <deck> --all-opponents --seed-start <fresh> \
  --seed-count 20 --workers 8 --tag <tag> --format compact --no-privileged-state
# store
python -m scripts.datafirst_bc_store --replays data/replays/<tag> --store-cache data/store/<tag>.pt
# BC（底座）
python -m scripts.datafirst_bc_train --store-cache data/store/<tag>.pt \
  --arch cvpn --d-model 256 --epochs 15 --save-best --select-metric val_ce \
  --out data/checkpoints/<tag>.pt
# PG（当前配方，D31）
python -m scripts.datafirst_bc_train --store-cache data/store/<selfplay>.pt \
  --init-from <ckpt> --loss pg --batch-games 50 --batch-samples-cap 8192 \
  --epochs 2 --lr 2e-5 --pg-anchor-kl 0.2 --pg-entropy 0.01 --grad-clip 1.0
```

- `--loss ce|pg`；AWR/Q 已有负结果（`docs/failures/002`），不要重开。
- `--save-best` 保存 best（默认 `val_ce`）与 last；**不要用 val_acc 做选型**。
- 整局 batch（`--batch-games`）的 lr 必须按响应曲线重标；见 PLAYBOOK §7.7。
- 价值头要用于 GAE 前，先跑 `scripts.fit_value_calibration`（PLAYBOOK §7.9）。

## 采集/训练解耦

`train.collect` 的 replay 目录可跨机搬运；`scripts.datafirst_bc_store` 直接读盘。
compact 载荷把稠密 float 数组存为 base64（fp16 默认），新语料必须带 exact definition id。

## 已移除

搜索蒸馏（CFR / fork search / belief head / distill / resolver）与 LLM 辅助已由 D30/D33 移除；
`refs/` 只读，不要再从参考仓恢复这些路径。
