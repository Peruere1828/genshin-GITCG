# value calibration

- checkpoint: `data/checkpoints/p2_critic_pub_local.best.pt`
- store: `data/store/p2_struct_dvalin.pt` (fit 7185 / eval 9000 samples, split by game)
- fit: `p = sigmoid(5.2954 * v + 0.0000)`

| metric | before (sigmoid/clamp) | after |
|---|---:|---:|
| worst bin error in [0.2,0.8] | 9.1pp | 9.5pp |
| ECE (decile) | 5.1% | 3.4% |
| Brier | 0.1102 | 0.1118 |
| Brier skill vs constant | +40.4% | +39.6% |
| mean prediction | 0.721 | 0.761 |

- within-matchup AUC (after): mean **0.786**, min 0.506 over 13 matchups
- W1-B gate: **FAIL** (band error <5pp: False, within-matchup AUC >=0.55: True)
