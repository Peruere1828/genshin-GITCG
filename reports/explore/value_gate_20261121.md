# W1-B：价值头门禁（2026-11-21，0 新采集）

> 人类级路线图的 W1-B 闸门：**GAE/TD(λ) 允许使用价值头做 bootstrap 之前，价值头必须在
> held-out 局上既"有判别力"又"校准够"**。文档 §4 的门禁：`[0.2,0.8]` 内最差分箱误差 <5pp、
> within-matchup AUC ≥0.55。方法：`scripts/fit_value_calibration.py`（**按局分组的 5 折交叉验证**，
> 每个样本都由"没见过它那局"的映射打分；拟合与评估不共享局）。

## 结果

| checkpoint | 阶段 | 最差 band 分箱 | ECE | Brier skill | within-matchup AUC | 建议映射 | 门禁 |
|---|---|---:|---:|---:|---:|---|---|
| `tg3_bc_e20_s0` | BC | **3.3pp** | 2.0% | +30.2% | **0.714** | identity（Platt 反而变差 5.5pp） | **PASS** |
| `r7_gb50_lr2e5_e2_s0` | PG 1 轮后 | 13.1pp → **5.2pp** | 6.5% → 4.3% | +28.6% | 0.712 | Platt `a≈4.46`（CV 一致推荐） | **FAIL（差 0.2pp）** |

（数据：`data/store/r6_dvalin_sp2000.pt` 的 val 划分 9,000 条；16 个 matchup 的 within-AUC 都能算。）

## 结论

1. **BC 阶段的价值头可以通过**：判别力好（AUC 0.71，样本级 0.82）、整体校准好（ECE 2.0%）、
   band 误差 3.3pp。**全局 Platt 映射没有帮助**（CV 5 折一致：identity 更好）——
   残余偏差是**局部的**（按对手/按状态），不是单调压缩，所以单参数映射修不了。
2. **PG 训练会把值头推离校准**：band 13.1pp、ECE 6.5%（平均预测偏乐观，和 `value_truth_20261121.md`
   里 r7 的 0.732 vs 0.672 一致）。一个全局 Platt 能把它救到 5.2pp / ECE 4.3%，**但刚好卡在门槛外**。
3. **对 E4（GAE）的含义**：
   - **允许开跑**，但 **critic 必须单独拟合/每轮重校准**（用 BC 数据单独训 value，或 PG 后做一次
     value-only 校准 + 本门禁复检），不能沿用"策略与 critic 一起训"的做法；
   - 优势估计沿用现有的 per-batch 归一化（`pg_advantage_norm`），否则乐观 baseline 会把
     `adv = G − V` 压成偏负；
   - 若重开 PTIE，验收改看"结构化特权特征能否把 band 误差从 13pp 压回 <5pp / ECE 从 6.5% 降回 <2%"，
     **不要**再看 val MSE（那正是 008 里 1022 维直方图过拟合却"看起来变好"的地方）。
4. 工具与测试：`train/value_calibration.py`（Platt 拟合、等宽分箱 ECE、AUC、门禁报告，
   `tests/test_value_calibration.py` 7 例），`scripts/fit_value_calibration.py`（分组 CV + 报告）。
   注意两个实现细节，都是实测踩出来的：**分箱必须等宽**（分位数分箱会把并列预测切碎）、
   **小样本箱（n<30）必须忽略**（一个 n=2 的箱能造出 28pp 的假偏差）。

## 复现

```bash
python -m scripts.fit_value_calibration \
  --store data/store/r6_dvalin_sp2000.pt \
  --checkpoint data/checkpoints/tg3_bc_e20_s0.pt \
  --val-limit 9000 --folds 5 \
  --out reports/train/value_calib_tg3_bc_e20_s0.json \
  --report reports/train/value_calib_tg3_bc_e20_s0.md
```
