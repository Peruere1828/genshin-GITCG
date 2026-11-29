# howto — 采集与训练

> 详细实现见 `train/README.md`、`docs/PLAYBOOK.md`；当前状态见 `docs/STATUS.md`。

## 采集（CPU）

```bash
python -m train.collect --deck <deck> --all-opponents \
  --seed-start <fresh> --seed-count 20 --workers 8 \
  --tag <tag> --format compact --no-privileged-state
```

- 一行一局，`data/replays/<tag>/samples.jsonl`；manifest 指纹护栏、按 `task_index` 断点续跑。
- 新 compact 语料带 `token_definition_ids` / `option_definition_ids`（exact id）；旧 fp16 语料不能用于 id 特征训练。
- 采集种子避开 val 残差（`val_every=10` 时取模 10 余 1–9）；认证种子区间登记后不复用（D32）。

## 建 store

```bash
python -m scripts.datafirst_bc_store --replays data/replays/<tag> \
  --store-cache data/store/<tag>.pt --val-every 10
```

- `meta` 记录 `encoder_config`、`definition_indices`、`definition_ids_present`。
- id 训练要求 `definition_ids_present == events`；否则 `datafirst_bc_train --id-buckets` 直接拒绝。

## 训练

```bash
# BC 底座
python -m scripts.datafirst_bc_train --store-cache data/store/<tag>.pt \
  --arch cvpn --d-model 256 --epochs 15 --batch-size 256 \
  --save-best --select-metric val_ce \
  --out data/checkpoints/<tag>.pt --report reports/train/<tag>.json

# PG（D31 配方）
python -m scripts.datafirst_bc_train --store-cache <selfplay store> \
  --init-from <BC 臂> --loss pg --batch-games 50 --batch-samples-cap 8192 \
  --epochs 2 --lr 2e-5 --pg-anchor-kl 0.2 --pg-entropy 0.01 --grad-clip 1.0
```

- `--loss ce|pg`；AWR/Q 已有负结果（`docs/failures/002`）。
- `--save-best` 保存 best（默认 `val_ce`）与 last；**不要用 val_acc 选型**。
- 整局 batch 的 lr 必须按响应曲线重标（PLAYBOOK §7.7）；PG 结论必须带 ≥3 seeds。

## 评测

见 `docs/EVAL_PROTOCOL.md`；认证用 `scripts/eval_protocol.py`，配对种子、双方、纯策略。
两套不相交 1,600 配对局都通过才是 stable PASS（D32）。
