# value calibration

- checkpoint: `data/checkpoints/r7_gb50_lr2e5_e2_s0.pt`
- store: `data/store/r6_dvalin_sp2000.pt` (fit 7130 / eval 9000 samples, split by game)
- fit: `p = sigmoid(4.4571 * v + 0.0000)`

| metric | before (sigmoid/clamp) | after |
|---|---:|---:|
| worst bin error in [0.2,0.8] | 13.1pp | 5.2pp |
| ECE (decile) | 6.5% | 4.3% |
| Brier | 0.1520 | 0.1542 |
| Brier skill vs constant | +28.6% | +27.6% |
| mean prediction | 0.757 | 0.697 |

- within-matchup AUC (after): mean **0.712**, min 0.276 over 16 matchups
- W1-B gate: **FAIL** (band error <5pp: False, within-matchup AUC >=0.55: True)
