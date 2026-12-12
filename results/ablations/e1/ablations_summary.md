# Zero-Retrain Ablations — E1

## 1. Input Channel Occlusion (test split)

| Variant | Zeroed channels | NLL | ΔNLL | Top-1 % | ΔTop-1 (pp) | Unmasked illegal % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| full | [] | 1.7832 | +0.0000 | 44.80 | +0.00 | 99.87 |
| no_castling | [12, 13, 14, 15] | 1.8026 | +0.0194 | 44.39 | -0.41 | 99.87 |
| no_en_passant | [16] | 1.7843 | +0.0011 | 44.79 | -0.01 | 99.88 |
| no_aux_planes | [12, 13, 14, 15, 16] | 1.8038 | +0.0206 | 44.37 | -0.43 | 99.87 |

## 2. Post-hoc Temperature Scaling (T* = 1.225 fit on validation)

| Group | Raw NLL (T=1) | Scaled NLL (T*) | ΔNLL | Raw ECE % | Scaled ECE % | Raw Conf % | Scaled Conf % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | 1.7832 | 1.7526 | -0.0306 | 8.35 | 1.09 | 53.15 | 45.85 |
| opening | 1.6100 | 1.5943 | -0.0156 | 6.79 | 2.23 | 55.73 | 48.18 |
| middlegame | 2.0109 | 1.9603 | -0.0505 | 11.01 | 4.14 | 51.34 | 43.87 |
| endgame | 1.7311 | 1.7054 | -0.0257 | 7.28 | 1.86 | 52.34 | 45.47 |

## 3. Arena Decoding Ablations (vs greedy, 20 games each)

| Variant | W / D / L | Score | ΔElo | Stalemates | Repetitions | Mean plies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| argmax_avoid_rep | +19 =1 -0 | 0.975 | +636 | 1 | 0 | 43 |
| argmax_allow_rep | +18 =2 -0 | 0.950 | +512 | 1 | 1 | 43 |
| temp_0.2_avoid_rep | +20 =0 -0 | 1.000 | +2400 | 0 | 0 | 36 |
| temp_0.5_avoid_rep | +20 =0 -0 | 1.000 | +2400 | 0 | 0 | 40 |
| argmax_tactical_guard | +20 =0 -0 | 1.000 | +2400 | 0 | 0 | 35 |
