# value calibration

- checkpoint: `data/checkpoints/p2_critic_struct_local.best.pt`
- store: `data/store/p2_struct_dvalin.pt` (fit 7185 / eval 9000 samples, split by game)
- fit: `p = sigmoid(4.9830 * v + 0.0000)`

| metric | before (sigmoid/clamp) | after |
|---|---:|---:|
| worst bin error in [0.2,0.8] | 10.4pp | 11.7pp |
| ECE (decile) | 3.6% | 3.2% |
| Brier | 0.1105 | 0.1134 |
| Brier skill vs constant | +40.3% | +38.7% |
| mean prediction | 0.728 | 0.761 |

- within-matchup AUC (after): mean **0.774**, min 0.431 over 13 matchups
- W1-B gate: **FAIL** (band error <5pp: False, within-matchup AUC >=0.55: True)
