# kaggle/ — 训练节点（GPU 只当“epoch 预算”）

> 机器特化/坑见 [`docs/environments/kaggle-t4.md`](../docs/environments/kaggle-t4.md)；
> 当前排产见 [`docs/STATUS.md`](../docs/STATUS.md)。

Kaggle **只做训练**：对局步进/采集/`eval_protocol` 认证全在 CPU 侧（本地/集群），
本目录把 compact store 训练跑完、把 checkpoint + 报告回传。

## 组成

| 文件 | 作用 |
|---|---|
| `train_arm.py` | kernel 入口：解包代码/wheel → 挂 store → 按 run 列表逐个子进程训练（每卡一个）→ 写 `checkpoints/ logs/ reports/ summary.json` |
| `kernel-metadata.json` | script kernel、私有、T4×2、挂 code + corpus 数据集 |
| `mode.txt` | 由 `scripts/kaggle_push.sh` 写进暂存目录（不入库）；`auto` / `probe` / `smoke` / `runs` / `gb50` |
| `grids/` | 可复现编排：`run_single_deck_rl.sh`（自博弈→PG→筛选）、`d32_evidence_debt.sh`（认证模板）、`certify_all_decks.sh`（逐 deck 认证） |

幂等：已有 `<name>.pt` 的 run 直接跳过；checkpoint 先写 `.part.pt` 再改名；
`--max-seconds`（默认 10.5 h）到点不再启新 run。

## 数据面

- 代码与语料都以 Kaggle dataset 形式挂载；`scripts/kaggle_push.sh` 负责打包/刷新。
- `train_arm.py` 的 run 列表里只有当前 D31 recipe（`gb50`）；其他网格用
  `--runs-json '[...]'` 传入，不要把一次性历史网格写回仓库。
- 上传走本地代理（`KAGGLE_PROXY`），详见机器文档。

## 用法

```bash
KAGGLE_MODE=smoke scripts/kaggle_push.sh   # 冒烟
KAGGLE_MODE=gb50  scripts/kaggle_push.sh   # 当前 PG recipe
scripts/kaggle_pull.sh status|logs|out|collect
```

认证仍走 CPU 侧：
`python -m scripts.eval_protocol --contestant neural:<ckpt> --contestant-deck <deck> --seeds 40 --seed-start <fresh> --strict-ci --baseline expert:<deck>`。
