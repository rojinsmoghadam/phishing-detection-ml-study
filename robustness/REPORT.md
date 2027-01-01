# Robustness and error analysis

The original UCI 327 experiment classified phishing as the positive class and legitimate sites as the negative class. This follow-up uses the selected configurations and 0.5 threshold from the completed experiment. Both predictor sets exclude `statistical_report`. The 25-predictor analysis additionally drops `web_traffic`, `page_rank`, `google_index`, and `links_pointing_to_page`. [Original report](../results/REPORT.md) · [Fixed configurations](run_metadata.json)

## Errors on the original holdout

False positives are legitimate rows flagged as phishing. False negatives are phishing rows missed by the model. The same 1,228 legitimate and 976 phishing rows were scored by every model. Error rates use the number of rows in the corresponding actual class. A high-score error means the model assigned at least 0.90 to its incorrect class. These scores are not calibrated estimates of real-world risk. [Error counts, rates and scores](holdout_error_summary.csv) · [Error rows](holdout_error_rows.csv) · [Conditional feature-code slices](holdout_error_slices.csv) · [Cross-model error overlap](holdout_error_overlap.csv)

| Model | 29 predictors FP | 29 predictors FN | 25 predictors FP | 25 predictors FN |
|---|---:|---:|---:|---:|
| Majority baseline | 0 (0.00%) | 976 (100.00%) | 0 (0.00%) | 976 (100.00%) |
| Logistic regression | 51 (4.15%) | 91 (9.32%) | 57 (4.64%) | 94 (9.63%) |
| Random forest | 31 (2.52%) | 63 (6.45%) | 49 (3.99%) | 80 (8.20%) |
| PyTorch MLP | 50 (4.07%) | 48 (4.92%) | 44 (3.58%) | 72 (7.38%) |

- In the 29-predictor analysis, the forest produced the fewest false alerts and the MLP missed the fewest phishing rows. The MLP made 14 high-score errors of each type, compared with 0 FP and 2 FN for the forest and 3 FP and 20 FN for logistic regression. In the 25-predictor analysis, the MLP had both the fewest false alerts and the fewest missed phishing rows.
- The three learned models all misclassified the same 22 legitimate and 43 phishing rows in the 29-predictor analysis. The corresponding counts were 29 and 54 with 25 predictors.
- Among the 154 phishing holdout rows with `sslfinal_state = 1`, logistic regression missed 64, the forest missed 55, and the MLP missed 42. For false alerts, two examples with substantial support were `web_traffic = 0` (17 of 156 legitimate rows flagged by logistic regression and 19 by the MLP) and `domain_registration_length = 1` (22 of 270 flagged by the forest). These are descriptive slices of the saved errors.
- Eight holdout predictor vectors had mixed labels with 29 predictors, and 16 did with 25. Summing the minority count of each mixed-label vector gives a descriptive minimum of 15 and 44 errors, respectively, for any deterministic classifier using only those vectors. This uses holdout labels for diagnosis and was not used for model selection.

## Five fixed-seed repeats

The repeat analysis used seeds 701, 709, 719, 727, and 733 for splits and model randomness. Each run used the first validation fold of a shuffled five-fold stratified group splitter on the 8,851 original development rows. The other four folds served as training data. Groups are defined by the 25 shared predictors, so the protection also covers identical 29-predictor vectors. The encoder was fit on the training partition only. No configuration or decision threshold was selected in these runs, and original holdout rows were excluded from the repeat fits and validation.

Standard deviations use the sample formula with denominator four. These five training and validation draws can overlap. They measure variability on the original development population, which already informed the original hyperparameter selection, and are not independent performance estimates or confidence intervals. [Seed-level training and validation metrics](seed_metrics.csv) · [Summary](seed_summary.csv) · [Split assignments](split_assignments.csv) · [Validation predictions](validation_predictions.csv)

| Predictors | Model | Validation F1, mean ± SD | Validation ROC-AUC, mean ± SD |
|---|---|---:|---:|
| 29 | Majority baseline | 0.00000 ± 0.00000 | 0.50000 ± 0.00000 |
| 29 | Logistic regression | 0.92056 ± 0.00995 | 0.98434 ± 0.00337 |
| 29 | Random forest | 0.94313 ± 0.00517 | 0.98917 ± 0.00209 |
| 29 | PyTorch MLP | 0.93477 ± 0.00770 | 0.98783 ± 0.00261 |
| 25 | Majority baseline | 0.00000 ± 0.00000 | 0.50000 ± 0.00000 |
| 25 | Logistic regression | 0.91595 ± 0.00976 | 0.97766 ± 0.00669 |
| 25 | Random forest | 0.92739 ± 0.01199 | 0.98209 ± 0.00478 |
| 25 | PyTorch MLP | 0.91510 ± 0.01000 | 0.98198 ± 0.00412 |

Validation folds contained 1,765–1,776 rows in 622–632 groups. Pairs of validation splits shared 116–146 groups. The forest had the highest mean F1 and ROC-AUC in both predictor sets. With 25 predictors its mean ROC-AUC exceeded the MLP's by only 0.00011, and its F1 SD rose from 0.00517 to 0.01199.

## Random forest validation permutation importance

For each fixed forest, the analysis measured the drop in validation ROC-AUC after shuffling one original coded predictor across validation rows. Each shuffled column passed through the training-fitted one-hot encoder, so all of its indicator columns changed together. There were 10 permutations per feature and seed. Means give equal weight to each seed, and reported SDs describe variation across the five seed-level mean drops. [Every permutation](permutation_repeats.csv) · [Seed-level means](permutation_by_seed.csv) · [Across-seed summary](permutation_summary.csv)

| Predictors | First | Second | Third |
|---|---|---|---|
| 29 | `sslfinal_state` 0.07688 ± 0.00715 | `url_of_anchor` 0.06735 ± 0.00392 | `web_traffic` 0.01268 ± 0.00547 |
| 25 | `sslfinal_state` 0.09355 ± 0.00447 | `url_of_anchor` 0.07507 ± 0.00746 | `prefix_suffix` 0.01654 ± 0.00252 |

Permutation importance measures dependence of the fitted forest on a feature in this benchmark. Correlation and redundancy can mask the contribution of individual features, and shuffling can create combinations absent from the source table. Neither importance rankings nor conditional error slices establish causation.

## Overfitting, leakage, and generalization

In the original primary MLP learning curves, mean training binary cross-entropy fell from 0.0849 at epoch 15 to 0.0428 at epoch 60, while mean validation loss rose from 0.1481 to 0.1896. This is consistent with overfitting if training continues beyond the selected 15-epoch budget. That original budget remained fixed here. On the repeated 29-predictor splits, mean training-to-validation F1 fell from 0.9333 to 0.9206 for logistic regression, from 0.9852 to 0.9431 for the forest, and from 0.9638 to 0.9348 for the MLP. The forest's larger gap indicates stronger in-sample fit, even with the best mean validation F1. [Original validation loss curves](../results/figures/mlp-loss.pdf)

Identical encoded inputs cannot span training and evaluation. Grouping by coded predictors does not identify related domains, campaigns, collection sources, or near duplicates. The excluded `statistical_report` field uses historical phishing reports that may overlap with collection sources. The remaining feature codes can still reflect dataset construction, including search visibility, historical reputation, and rules informed by the original collection. The 25-predictor sensitivity analysis measures the effect of withholding four such signals without resolving all upstream provenance risks.

UCI cites the dataset as 2012 and records its donation in March 2015. Browser behavior, phishing tactics, search indexes, and infrastructure have changed since that collection era. The table contains no raw domains, URLs, timestamps, or per-row collection provenance. The study therefore estimates performance on a historical coded benchmark and cannot establish domain-disjoint, temporal, or deployment generalization. A different phishing prevalence would also change precision and alert volume. [UCI dataset record](https://archive.ics.uci.edu/dataset/327/phishing%20websites)

## Figures and reproduction

| Figure | Vector PDF | PNG |
|---|---|---|
| Original holdout errors | [PDF](figures/holdout-errors.pdf) | [PNG](figures/holdout-errors.png) |
| Five-seed variability | [PDF](figures/seed-variability.pdf) | [PNG](figures/seed-variability.png) |
| Validation permutation importance | [PDF](figures/validation-permutation-importance.pdf) | [PNG](figures/validation-permutation-importance.png) |

The commands, environment requirements and archive instructions are in the [README](../README.md). [Analysis settings](../robustness.json) · [Run log](run.log) · [Input digests and package versions](run_metadata.json)

An independent rerun reproduced the non-timing tables and PNG figures exactly. Verification checked that all ten encoded training and validation boundaries were disjoint, recomputed the 40 validation metric records from saved scores, and checked the 2,700 permutation records against their baseline scores and reported aggregates.
