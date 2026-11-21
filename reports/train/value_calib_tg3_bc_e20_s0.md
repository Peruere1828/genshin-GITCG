# value calibration

- checkpoint: `data/checkpoints/tg3_bc_e20_s0.pt`
- store: `data/store/r6_dvalin_sp2000.pt` (fit 7130 / eval 9000 samples, split by game)
- fit: `p = sigmoid(4.3166 * v + 0.0000)`

| metric | before (sigmoid/clamp) | after |
|---|---:|---:|
| worst bin error in [0.2,0.8] | 3.3pp | 5.5pp |
| ECE (decile) | 2.0% | 3.5% |
| Brier | 0.1486 | 0.1550 |
| Brier skill vs constant | +30.2% | +27.3% |
| mean prediction | 0.698 | 0.697 |

- within-matchup AUC (after): mean **0.714**, min 0.278 over 16 matchups
- W1-B gate: **PASS** (band error <5pp: True, within-matchup AUC >=0.55: True)
