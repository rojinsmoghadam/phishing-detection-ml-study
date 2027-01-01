# Held-out results

Positive class is phishing. Threshold is 0.5. Final fit times exclude encoding and prediction. Precision is recorded as zero when a model predicts no phishing rows.

## 29 predictors · Per-row metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.5572 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4428 |
| Logistic regression | 0.9356 | 0.9455 | 0.9068 | 0.9257 | 0.9879 | 0.9862 |
| Random forest | 0.9574 | 0.9672 | 0.9355 | 0.9510 | 0.9932 | 0.9920 |
| PyTorch MLP | 0.9555 | 0.9489 | 0.9508 | 0.9498 | 0.9937 | 0.9925 |

## 29 predictors · Equal group weights

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.5229 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4771 |
| Logistic regression | 0.9405 | 0.9551 | 0.9184 | 0.9364 | 0.9883 | 0.9885 |
| Random forest | 0.9697 | 0.9842 | 0.9518 | 0.9677 | 0.9944 | 0.9945 |
| PyTorch MLP | 0.9620 | 0.9574 | 0.9632 | 0.9603 | 0.9941 | 0.9944 |

## 25 predictors · Per-row metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.5572 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4428 |
| Logistic regression | 0.9315 | 0.9393 | 0.9037 | 0.9211 | 0.9809 | 0.9798 |
| Random forest | 0.9415 | 0.9481 | 0.9180 | 0.9328 | 0.9880 | 0.9863 |
| PyTorch MLP | 0.9474 | 0.9536 | 0.9262 | 0.9397 | 0.9871 | 0.9857 |

## 25 predictors · Equal group weights

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.5229 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.4771 |
| Logistic regression | 0.9367 | 0.9508 | 0.9148 | 0.9324 | 0.9844 | 0.9851 |
| Random forest | 0.9560 | 0.9680 | 0.9388 | 0.9531 | 0.9915 | 0.9915 |
| PyTorch MLP | 0.9594 | 0.9679 | 0.9462 | 0.9570 | 0.9896 | 0.9905 |

## Per-row confusion counts and CPU time

| Predictors | Model | TN | FP | FN | TP | Final fit (s) | Development tuning (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 29 predictors | Majority baseline | 1228 | 0 | 976 | 0 | 0.000270 | — |
| 29 predictors | Logistic regression | 1177 | 51 | 91 | 885 | 0.026048 | 0.127 |
| 29 predictors | Random forest | 1197 | 31 | 63 | 913 | 0.652184 | 8.055 |
| 29 predictors | PyTorch MLP | 1178 | 50 | 48 | 928 | 0.645266 | 32.350 |
| 25 predictors | Majority baseline | 1228 | 0 | 976 | 0 | 0.000254 | — |
| 25 predictors | Logistic regression | 1171 | 57 | 94 | 882 | 0.014805 | 0.135 |
| 25 predictors | Random forest | 1179 | 49 | 80 | 896 | 0.570022 | 8.058 |
| 25 predictors | PyTorch MLP | 1184 | 44 | 72 | 904 | 0.637141 | 31.607 |

## Selected configurations

### 29 predictors

- Logistic regression, `alpha=1.0`, mean validation AP 0.9832.
- Random forest, `max_depth=16`, `min_samples_leaf=1`, mean validation AP 0.9870.
- PyTorch MLP, `hidden_layers=[64, 32]`, `learning_rate=0.003`, `epochs=15`, mean validation AP 0.9868.

### 25 predictors

- Logistic regression, `alpha=10.0`, mean validation AP 0.9756.
- Random forest, `max_depth=16`, `min_samples_leaf=1`, mean validation AP 0.9803.
- PyTorch MLP, `hidden_layers=[64, 32]`, `learning_rate=0.003`, `epochs=15`, mean validation AP 0.9810.
