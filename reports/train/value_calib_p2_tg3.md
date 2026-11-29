# value calibration

- checkpoint: `data/checkpoints/tg3_bc_e20_s0.pt`
- store: `data/store/p2_struct_dvalin.pt` (fit 7185 / eval 9000 samples, split by game)
- fit: `p = sigmoid(5.1711 * v + 0.0000)`

| metric | before (sigmoid/clamp) | after |
|---|---:|---:|
| worst bin error in [0.2,0.8] | 11.0pp | 9.9pp |
| ECE (decile) | 4.8% | 3.7% |
| Brier | 0.1115 | 0.1126 |
| Brier skill vs constant | +39.7% | +39.2% |
| mean prediction | 0.710 | 0.761 |

- within-matchup AUC (after): mean **0.782**, min 0.439 over 13 matchups
- W1-B gate: **FAIL** (band error <5pp: False, within-matchup AUC >=0.55: True)
