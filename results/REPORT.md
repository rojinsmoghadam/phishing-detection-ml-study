# CPU phishing detection experiment

## Results on the shared holdout

The primary analysis used 29 predictors and 2,204 held-out records. Positive-class metrics refer to phishing. Full-precision scores, both feature sets, equal-group-weight estimates, timings and confusion counts are available in the [numerical tables](metrics.md) and [metrics CSV](metrics.csv).

| Model | Accuracy | Phishing precision | Phishing recall | Phishing F1 | ROC-AUC | Final CPU fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.5572 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.000270 |
| Logistic regression | 0.9356 | 0.9455 | 0.9068 | 0.9257 | 0.9879 | 0.026048 |
| Random forest | 0.9574 | 0.9672 | 0.9355 | 0.9510 | 0.9932 | 0.652184 |
| PyTorch MLP | 0.9555 | 0.9489 | 0.9508 | 0.9498 | 0.9937 | 0.645266 |

- The majority baseline called every record legitimate and missed all 976 phishing records. Its average precision of 0.4428 equals the holdout phishing prevalence.
- Random forest led accuracy, precision, and F1 at the fixed 0.5 threshold. Compared with random forest, the MLP detected 15 additional phishing records and produced 19 additional false alerts. The MLP led recall, ROC-AUC, and average precision. These are point estimates from one grouped holdout.
- Logistic regression had the shortest final fit among the learned models. The primary forest and MLP final fits each took about 0.65 seconds. Development tuning took 8.055 seconds for the forest and 32.350 seconds for the MLP, excluding shared preprocessing.
- With equal total weight per holdout group, the primary forest led F1 (0.9677) and ROC-AUC (0.9944). The MLP retained the highest recall (0.9632).
- After dropping the four timing-sensitive predictors, all three learned models had lower per-row F1 and ROC-AUC. The 25-predictor MLP led accuracy (0.9474) and F1 (0.9397), while the forest led ROC-AUC (0.9880) and average precision (0.9863).

## Development and learning curves

The UCI table uses `-1` for phishing and `1` for legitimate. The experiment recoded phishing as `1` and legitimate as `0`. The development set contained 8,851 rows (3,922 phishing and 4,929 legitimate) in 3,159 groups. The holdout contained 2,204 rows (976 phishing and 1,228 legitimate) in 817 groups. Development validation folds held 2,208, 2,208, 2,230, and 2,205 rows. All models and both predictor sets used the same assignments. [Split counts](split_summary.csv) · [Row assignments](split_assignments.csv)

The MLP selected two hidden layers of 64 and 32 units, a learning rate of 0.003, and a 15-epoch budget for both predictor sets by mean validation average precision. For the primary feature set, mean training loss fell from 0.0849 at epoch 15 to 0.0428 at epoch 60, while mean validation loss rose from 0.1481 to 0.1896. The 25-predictor run showed the same divergence from epoch 15 to 60. The published curves use development folds, and the final models were refit on the complete development set. [Model configurations](run_metadata.json) · [Validation scores by candidate](tuning.csv) · [MLP loss by epoch and fold](mlp_loss.csv)

## Figures

| Figure | Vector PDF | PNG |
|---|---|---|
| Metric comparison | [PDF](figures/comparison.pdf) | [PNG](figures/comparison.png) |
| CPU fit time | [PDF](figures/training-time.pdf) | [PNG](figures/training-time.png) |
| ROC curves | [PDF](figures/roc-curves.pdf) | [PNG](figures/roc-curves.png) |
| Confusion matrices | [PDF](figures/confusion-matrices.pdf) | [PNG](figures/confusion-matrices.png) |
| MLP loss curves | [PDF](figures/mlp-loss.pdf) | [PNG](figures/mlp-loss.png) |

## Interpretation limits

The results describe the historical UCI benchmark. The grouping prevents identical feature vectors from crossing partitions. Source URLs, domain identifiers, timestamps, and per-row provenance are unavailable, so domain-disjoint and temporal generalization cannot be established. The released feature rules may reflect the original collection process. Both analyses exclude `statistical_report`, and the 25-predictor analysis tests sensitivity to additional search and popularity features. The two analyses share a holdout, so their results are paired observations on the same records.

The results came from local execution against the official UCI CSV using the recorded configuration. See the [README](../README.md) for reproduction instructions and dataset provenance.

A separate rerun reproduced the split assignments, predictions, selected configurations, non-timing metrics, and per-epoch losses exactly. The split check also verified that no identical one-hot-encoded vector crossed a training and evaluation boundary in either predictor set.
