# A800 机会窗口 Runbook（GPU 为主；CPU 配额 ~10 核，D21）

> 对象：**A800 80G 机会资源**（申请制、时间受限）的操作执行；非南大 LSF 集群（见同目录 `README.md`）。
> 纪律（D14）：**无常驻服务**、**一切长任务可断点续跑**、长作业挂 `tmux/setsid` 流式落盘。
> **窗口结果只回传聚合报告 + checkpoint**；原始 replay 留 r55600/WSL（不入库）。

> ⚠️ **前提（D21，2026-10-12 实测）**：窗口**只有 GPU 可用，CPU 配额仅 ~10 核**（与一台普通开发机相当）。
> 因此 **CPU 密集的采集/评测不放窗口**——A800 **只做 GPU 训练/推理**。
> 数据流固定为：**r55600/WSL `train.collect` 采集 → 数据传入 A800 → `scripts.datafirst_bc_train` GPU 训练 → checkpoint 回流 r55600 → r55600 `scripts/eval_protocol.py` 认证**。
> （若窗口实际能申请到更多 CPU，回来更新本 runbook 与 PLAN D21。）

---

## 0. 环境准备（一次性）

```bash
git clone git@github.com:Peruere1828/genshin-GITCG.git && cd genshin-GITCG
git rev-parse HEAD                      # 记录 commit hash
conda create -y -n gitcg python=3.12 && conda activate gitcg
pip install -e ".[train,dev]"           # gitcg>=0.21.0 + torch(CUDA) + pytest
python -c "import gitcg, torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -m "not slow" -q       # 应 ~186 passed
```
- **资产元数据**：首次跑对局会联网拉卡牌元数据（`gi-tcg-assets-api-hf.guyutongxue.site`）；无外网时从 r55600 拷
  `data/assets/expert_system_assets_chs_latest.json`，或设 `GITCG_ASSETS_OFFLINE=1` + `GITCG_ASSETS_CACHE=<path>`。
- **记录**：GPU 型号/显存、torch/cuda、`nproc`（预期 ~10）、commit hash、engine lock。

---

## 1. GPU 基准（先做，~30 min）

```bash
python scripts/bench_ops.py --device cuda       # 算子 + CVPN 前向/训练吞吐 → reports/explore/*.json
python scripts/bench_device.py --devices cuda   # CVPN 训练吞吐
```
- **重点观测**：在只有 ~10 核 CPU 时，**训练 dataloader 是否成瓶颈**（GPU 利用率）。若瓶颈明显，优先用
  控制 batch 与 DataLoader 进程数别超过可用核。
- 回传 `reports/explore/*.json` + `nvidia-smi`/日志要点。

---

## 2. 数据准备（在 **r55600/WSL**做，再传入 A800；不在窗口采集）

**本地采集**（可续跑、指纹护栏；长作业 `setsid`）：
```bash
# BC 冷启动语料（expert:<deck> 当 teacher）；compact + exact id
for d in superconduct_aggro unyielding_geo double_geo_navia dvalin_bonk; do
  python -m train.collect --deck "$d" --all-opponents --seed-count 500 --workers 12 \
    --tag "bc_$d" --format compact --no-privileged-state
done
```

**传输到 A800**（记录大小；热数据可压缩）：
```bash
tar -C data/replays -czf /tmp/replays.tgz bc_*   # 或 rsync -avz
scp /tmp/replays.tgz <a800>:~/genshin-GITCG/data/replays/ && ssh <a800> 'cd ~/genshin-GITCG/data/replays && tar xzf replays.tgz'
```

---

## 3. GPU 训练放大（A800 首要任务）

```bash
# store -> BC / PG（D31 recipe 的 lr/batch 参数见 docs/PLAYBOOK.md）
python -m scripts.datafirst_bc_store --replays data/replays/bc_* --store-cache data/store/a800.pt
python -m scripts.datafirst_bc_train --store-cache data/store/a800.pt \
    --device cuda --d-model 256 --epochs 60 --batch-size 512 \
    --out data/checkpoints/a800.pt --report reports/train/a800.json
```
- 80G 显存充足：可上 d_model 256–512、4–8 层、bf16（以 §1 结论为准）。
- **~10 核注意**：用小 batch + 少量 DataLoader worker；随时看 GPU 利用率，别让 CPU 喂不饱卡。
- 产出 checkpoint（`data/checkpoints/*.pt`）**只追加**；训练曲线/报告落 `reports/train/`。

---

## 4. 认证（**在 r55600** 做；不在窗口）

```bash
# D32 认证：纯策略 vs 池内全部对手（配对种子 + cluster CI + 同 deck 专家基线）
python -m scripts.eval_protocol --contestant neural:data/checkpoints/<回流ckpt>.pt \
    --contestant-deck <deck> --seeds 40 --seed-start <fresh> --workers 12 --strict-ci \
    --pooled-threshold 0.75 --baseline expert:<deck> --tag <tag>
# 合并门禁：候选 vs 上一 checkpoint 的配对 A/B 非劣
python -m scripts.eval_protocol --contestant neural:<new>.pt --baseline neural:<old>.pt --seeds 20 --workers 12 --tag ab
```

---

## 5. 回传清单（窗口结束前）

- `reports/`（benchmark / learning_curve / train 小报告，聚合）；
- candidate **checkpoint**（`data/checkpoints/*.pt`，scp 回流；**不入库**）；
- 每步**命令 + commit hash + GPU/机器信息**；
- 原始 replay / 大数据留 r55600 或 A800 存储，不入库。

## 7. 纪律速查

- 长任务：`setsid ... 2>&1 | tee <log> &` 或 tmux；训练可断点续跑。
- 不覆盖历史 checkpoint/数据/配置，只追加。
- 不改 `refs/`（只读）；不碰引擎 overlay 构建（那是 r55600 的 B 线的活）。
- 异常先核对原始行数/指纹（C8）：`wc -l data/replays/<tag>/samples.jsonl`、`manifest.json`。
