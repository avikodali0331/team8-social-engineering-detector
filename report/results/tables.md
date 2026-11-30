# Results tables (Team 8)

Made by `src/results_report.py` from committed result files. Test numbers: final 250 labels; intervals: 95% bootstrap over groups (`results/bootstrap/`).

## R1. LoRA training log

| epoch | train_loss | val_loss | val_macro_ap | train_seconds | kept |
|---|---|---|---|---|---|
| 1 | 0.4402 | 0.2385 | 0.8566 | 45.8 | yes |
| 2 | 0.1296 | 0.288 | 0.842 | 44.7 |  |
| 3 | 0.0496 | 0.3564 | 0.8204 | 44.8 |  |
| 4 | 0.0151 | 0.4452 | 0.8352 | 44.7 |  |
| 5 | 0.005 | 0.5618 | 0.8327 | 44.6 |  |
| 6 | 0.0006 | 0.5563 | 0.8441 | 44.8 |  |
| 7 | 0.0001 | 0.596 | 0.8443 | 44.7 |  |
| 8 | 0.0001 | 0.6023 | 0.8452 | 44.7 |  |

## R2. Logistic regression: log loss per signal (C = 1)

| signal | train_log_loss | val_log_loss |
|---|---|---|
| Urgency | 0.1829 | 0.331 |
| Fake authority | 0.1911 | 0.2453 |
| Info request | 0.1339 | 0.1949 |
| Gift offer | 0.1241 | 0.1626 |
| Too good to be true | 0.0834 | 0.1137 |

C search (val mean AP): C=0.25: 0.864, C=1: 0.8666, C=4: 0.8599, C=16: 0.8619

## R3/R4. Test 250: estimate [95% interval]

| method | macro_p | macro_r | macro_f1 | macro_ap | f1_URG | f1_AUTH | f1_INFO | f1_GIFT | f1_TGTBT |
|---|---|---|---|---|---|---|---|---|---|
| Keyword rules | 0.883 [0.827, 0.935] | 0.483 [0.419, 0.547] | 0.613 [0.551, 0.669] |  | 0.707 [0.602, 0.793] | 0.574 [0.449, 0.679] | 0.600 [0.452, 0.725] | 0.469 [0.333, 0.600] | 0.717 [0.564, 0.842] |
| Logistic regression | 0.831 [0.770, 0.888] | 0.634 [0.562, 0.702] | 0.711 [0.649, 0.766] | 0.830 [0.781, 0.876] | 0.710 [0.609, 0.797] | 0.767 [0.673, 0.844] | 0.719 [0.602, 0.814] | 0.769 [0.679, 0.850] | 0.591 [0.400, 0.750] |
| Zero-shot | 0.556 [0.314, 0.605] | 0.220 [0.162, 0.281] | 0.262 [0.207, 0.311] | 0.525 [0.479, 0.597] | 0.366 [0.235, 0.485] | 0.000 [0.000, 0.000] | 0.042 [0.000, 0.133] | 0.545 [0.422, 0.655] | 0.355 [0.192, 0.500] |
| Few-shot | 0.691 [0.613, 0.757] | 0.505 [0.448, 0.564] | 0.468 [0.406, 0.525] | 0.642 [0.589, 0.711] | 0.156 [0.054, 0.265] | 0.554 [0.465, 0.631] | 0.610 [0.495, 0.711] | 0.698 [0.593, 0.791] | 0.324 [0.125, 0.500] |
| LoRA | 0.829 [0.764, 0.890] | 0.508 [0.435, 0.581] | 0.620 [0.549, 0.682] | 0.797 [0.743, 0.851] | 0.438 [0.312, 0.557] | 0.636 [0.521, 0.731] | 0.707 [0.583, 0.808] | 0.724 [0.621, 0.816] | 0.596 [0.414, 0.750] |

## Paired differences (test 250)

| comparison | metric | difference | ci_low | ci_high | share_resamples_diff_le_0 |
|---|---|---|---|---|---|
| logistic regression - LoRA | macro_f1 | 0.091 | 0.042 | 0.14 | 0.0006 |
| logistic regression - LoRA | macro_ap | 0.034 | 0.001 | 0.065 | 0.0234 |
| logistic regression - keyword rules | macro_f1 | 0.098 | 0.042 | 0.153 | 0.0002 |
| LoRA - keyword rules | macro_f1 | 0.007 | -0.054 | 0.068 | 0.4002 |
| LoRA - few-shot | macro_f1 | 0.152 | 0.079 | 0.22 | 0.0 |
| LoRA - few-shot | macro_ap | 0.154 | 0.094 | 0.202 | 0.0 |
| few-shot - zero-shot | macro_f1 | 0.207 | 0.138 | 0.274 | 0.0 |
| few-shot - zero-shot | macro_ap | 0.117 | 0.076 | 0.156 | 0.0 |
| logistic regression - few-shot | macro_f1 | 0.243 | 0.178 | 0.309 | 0.0 |
| logistic regression - few-shot | macro_ap | 0.188 | 0.131 | 0.232 | 0.0 |

## R6. False alarms on normal_test

| method | flagged | messages | rate | ci_low | ci_high | share_resamples_above_2pct |
|---|---|---|---|---|---|---|
| Keyword rules | 3 | 1000 | 0.003 | 0.0 | 0.007 | 0.0 |
| Logistic regression | 10 | 1000 | 0.01 | 0.004 | 0.016 | 0.0026 |
| Zero-shot | 20 | 1000 | 0.02 | 0.012 | 0.029 | 0.445 |
| Few-shot | 21 | 1000 | 0.021 | 0.013 | 0.03 | 0.5302 |
| LoRA | 2 | 1000 | 0.002 | 0.0 | 0.005 | 0.0 |

## R7. Scoring time (ms per message)

| index | ms_per_message |
|---|---|
| Zero-shot | 137.4 |
| Few-shot | 1224.5 |
| LoRA | 9.0 |
| Logistic regression | 0.213 |

## R8. Probes (50, synthetic)

| method | metric | estimate | ci_low | ci_high |
|---|---|---|---|---|
| zero-shot | f1_AGE | 0.833 | 0.625 | 0.963 |
| zero-shot | ap_AGE | 0.902 | 0.71 | 1.0 |
| zero-shot | f1_SEC | 0.629 | 0.414 | 0.8 |
| zero-shot | ap_SEC | 0.777 | 0.519 | 0.951 |
| zero-shot | f1_PLAT | 0.609 | 0.333 | 0.818 |
| zero-shot | ap_PLAT | 0.747 | 0.506 | 0.941 |
| few-shot | f1_AGE | 0.952 | 0.824 | 1.0 |
| few-shot | ap_AGE | 0.986 | 0.932 | 1.0 |
| few-shot | f1_SEC | 0.741 | 0.519 | 0.903 |
| few-shot | ap_SEC | 0.808 | 0.583 | 0.959 |
| few-shot | f1_PLAT | 0.667 | 0.347 | 0.889 |
| few-shot | ap_PLAT | 0.882 | 0.714 | 0.986 |
