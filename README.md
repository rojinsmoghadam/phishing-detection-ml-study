# Phishing Website Detection with Machine Learning

This CPU-only study compares logistic regression, random forest, and a PyTorch multilayer perceptron (MLP) with a majority-class baseline on the UCI Phishing Websites dataset. See the [experiment report](results/REPORT.md), [numerical tables](results/metrics.md), and [machine-readable results](results/metrics.csv).

## Dataset and provenance

Mohammad, R. & McCluskey, L. (2012). *Phishing Websites* [Dataset]. UCI Machine Learning Repository, dataset 327, [DOI 10.24432/C51W2X](https://doi.org/10.24432/C51W2X). The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). UCI lists PhishTank, MillerSmiles, and Google as collection sources. [UCI dataset record](https://archive.ics.uci.edu/dataset/327/phishing%20websites)

The local CSV came directly from UCI. Its 11,055 data rows match the values and row order of `Training Dataset.arff` from UCI's archive. The archive also contains the original feature guide. The raw files are stored locally under `data/`, which Git ignores.

| File | SHA-256 |
|---|---|
| `data/uci-327.csv` | `35dd9aa6870643c292d68343d926869095292a7406d198305cae7435069b59c2` |
| `data/uci-327-source.zip` | `514f582cb44cba17251baf1d59f64cddff16efa2b644d091ce8d2a1e8d492940` |

## Observed dataset audit

The CSV has 11,055 rows, 30 integer predictors, and one integer target called `result`. Predictor codes are drawn from `{-1, 0, 1}`. All 31 columns have zero missing values, including checks for empty cells and `?` markers. The class meanings below agree with published descriptions of the class counts. [IEEE dataset description](https://xplorestaging.ieee.org/document/9963966)

| Source label | Class | Records | Dataset share |
|---|---|---:|---:|
| `-1` | Phishing | 4,898 | 44.31% |
| `1` | Legitimate | 6,157 | 55.69% |

There are 5,849 distinct complete rows. Of all records, 5,206 are additional copies after counting the first occurrence of each complete row. Counting every member of each exact-duplicate group yields 7,843 records.

| Predictors used to define identical vectors | Distinct vectors | Repeated vector groups | Records in repeated groups | Mixed-label groups | Records in mixed-label groups |
|---|---:|---:|---:|---:|---:|
| All 30 | 5,785 | 2,614 | 7,884 | 64 | 357 |
| 29 without `statistical_report` | 5,626 | 2,637 | 8,066 | 63 | 362 |
| 25 without `statistical_report` and the four timing-sensitive predictors below | 3,976 | 2,220 | 9,299 | 114 | 1,203 |

### Leakage assessment

- **Identical predictor vectors.** A row-level split can place an identical vector in training and evaluation. Grouping by predictor values keeps these records together. The coarse feature codes can also make different websites look identical. Mixed-label groups are retained and kept in the same partition.
- **Phishing-report overlap.** The UCI feature guide says `statistical_report` uses historical PhishTank and StopBadware reports. PhishTank also contributed collection data. The CSV has no raw identifiers or source-membership fields with which to measure overlap. Among the 1,550 records with `statistical_report = -1`, 839 are phishing and 711 are legitimate. No individual predictor exactly equals the target or its sign flip. [Official archive with feature guide](https://archive.ics.uci.edu/static/public/327/phishing+websites.zip)
- **Timing and collection effects.** Search indexing, traffic, page rank, and inbound links may reflect when a page was observed, how it was collected, or activity after it was reported. Compare results with and without `google_index`, `web_traffic`, `page_rank`, and `links_pointing_to_page`. The released table has no raw URLs, domain identifiers, collection timestamps, or per-row provenance. Its performance estimates apply to the historical tabular benchmark. Domain-disjoint and time-forward generalization cannot be verified from this release.
- **Published feature engineering.** The feature guide discusses class-specific patterns observed during dataset construction when motivating some of its coding rules. The release contains precomputed values, so the split cannot independently reproduce or isolate that upstream feature design.

## CPU-only experiment

1. Recode raw `-1` (phishing) to positive class `1` and raw `1` (legitimate) to `0`. Retain all records, including exact repeats and mixed-label predictor groups. The primary analysis uses 29 predictors after dropping `statistical_report`. The 25-predictor sensitivity analysis also drops the four timing-sensitive predictors listed above.
2. Use the tuple of the 25 shared predictors to define groups. Identical 29-predictor vectors then also belong to the same group. The first test fold from shuffled five-fold `StratifiedGroupKFold` (seed 327) forms the locked holdout. Shuffled four-fold `StratifiedGroupKFold` (seed 328) supplies the training and validation sets for hyperparameter tuning. All models and both feature sets use these same assignments. Each development row serves as validation once and as training in the other three folds. [Row assignments](results/split_assignments.csv) · [Split sizes and class counts](results/split_summary.csv)
3. Fit one-hot encoding on each training fold only and apply it to that fold's validation set. Compare L2 logistic regression with L-BFGS, a random forest with 160 trees and square-root feature sampling, and a CPU MLP with ReLU, Adam, and binary cross-entropy on logits. Use one CPU thread per run, deterministic PyTorch operations, and a base model seed of 329. The MLP uses the base seed plus fold number during tuning and the base seed during refitting. The majority baseline learns the most frequent label from the final development data. [Search space and settings](experiment.json)
4. Select configurations by the unweighted mean of the four validation average precision scores. The MLP chooses a hidden-layer size, learning rate, and fixed epoch budget from 15, 30 and 60 epochs. Refit the encoder and selected models on all development rows and score the shared holdout after selection has ended for both feature sets. Use a probability threshold of 0.5 for accuracy, precision, recall, F1, and confusion counts. Compute ROC-AUC and average precision from unthresholded scores. Recompute the same metrics with inverse group-size weights so each holdout group contributes equal total weight.

Final fit time is wall-clock time for model training and excludes encoder fitting, transformation, and prediction. Development tuning time includes validation scoring and excludes shared fold preprocessing. The recorded times are from one run and depend on the machine and runtime conditions.

## Reproduce the audit and experiment

Use Python 3.12 on Windows x64. If Python is absent from PATH, invoke a Python 3.12 executable by its full path. The current environment was created with Python 3.12.14 from the bundled runtime.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m pip check
```

For a fresh checkout, download the official files and run the local audit.

```powershell
New-Item -ItemType Directory -Force data
curl.exe --fail --location --output data/uci-327.csv https://archive.ics.uci.edu/static/public/327/data.csv
curl.exe --fail --location --output data/uci-327-source.zip https://archive.ics.uci.edu/static/public/327/phishing+websites.zip
.\.venv\Scripts\python.exe inspect_dataset.py
.\.venv\Scripts\python.exe -u run_experiment.py
```

The audit script reads the CSV locally and emits JSON. The experiment checks the source file against its audited SHA-256, trains and evaluates using the local CSV, and writes tables, tuning traces, split assignments, run metadata, and PNG/PDF figures to `results/`. Use `--output` to reproduce the experiment in a separate directory. Recorded wall-clock times can differ on reruns. [Recorded dataset audit](dataset-audit.json) · [Recorded environment and selected parameters](results/run_metadata.json)

In a sandboxed session, the experiment defaults to a Matplotlib cache inside its output directory. Set `MPLCONFIGDIR` to override that path.

## Robustness and error analysis

The [robustness report](robustness/REPORT.md) audits false positives and false negatives on the original holdout and summarizes five repeat fits for both predictor sets. The repeat fits use seeds 701, 709, 719, 727, and 733 for group-disjoint splits inside the original development set and for model training. Each seed uses the first validation fold of a shuffled five-fold stratified group splitter. The original holdout is reserved for analysis of its already-recorded predictions. All hyperparameters and the 0.5 decision threshold are carried over from the original run.

Random forest permutation importance shuffles one original coded predictor at a time in each seed's validation set, then applies its training-fitted encoder. The figure reports decreases in validation ROC-AUC averaged over 10 permutations per seed and then across seeds. The error bars on the figures use sample standard deviation across the five seeds. Repeated validation sets can overlap, and these development data informed the original configuration selection. The resulting variation describes this protocol's repeat fits on this benchmark.

```powershell
.\.venv\Scripts\python.exe -u run_robustness.py
```

Run this command after the original experiment outputs exist. Optional `--dataset`, `--original`, `--settings`, and `--output` paths allow separate reruns. The robustness command saves row assignments, predictions, per-seed metrics, error slices and row IDs, all permutation scores, package versions, input hashes, a run log, and PDF and PNG figures. Fit and permutation timings can vary between runs. [Settings](robustness.json) · [Run metadata](robustness/run_metadata.json) · [Command log](robustness/run.log)

To package the committed evidence at the repository root, run the following command at the analysis commit. The archive uses committed files, which include both studies' recorded measurements, figures, scripts, and documentation. Raw dataset downloads, environments, and caches remain local.

```powershell
git archive --format=zip --output=phishing-detection-evidence.zip HEAD
Get-FileHash phishing-detection-evidence.zip -Algorithm SHA256
```
