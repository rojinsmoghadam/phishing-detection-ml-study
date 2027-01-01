"""Reproduce the CPU experiment on the audited UCI 327 CSV."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
from torch import nn


ROOT = Path(__file__).resolve().parent
PRIMARY, SENSITIVITY = "29 predictors", "25 predictors"
BASELINE = "Majority baseline"
LOGISTIC, FOREST, MLP = "Logistic regression", "Random forest", "PyTorch MLP"
MODELS = (BASELINE, LOGISTIC, FOREST, MLP)


def load_data(path, config):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != config["dataset_sha256"]:
        raise ValueError(f"{path} does not match the audited UCI 327 CSV (SHA-256 {digest})")
    data = pd.read_csv(path)
    target = data.pop(config["target"]).eq(config["phishing_source_label"]).to_numpy(
        dtype=np.int64
    )
    primary = data.drop(columns=config["excluded_features"])
    sensitivity = primary.drop(columns=config["sensitivity_exclusions"])
    groups = sensitivity.groupby(list(sensitivity), sort=False).ngroup().to_numpy()
    return {PRIMARY: primary, SENSITIVITY: sensitivity}, target, groups


def build_split(y, groups, config):
    outer = StratifiedGroupKFold(
        n_splits=config["holdout_folds"], shuffle=True, random_state=config["holdout_seed"]
    )
    dev, test = next(outer.split(y, y, groups))
    inner = StratifiedGroupKFold(
        n_splits=config["development_folds"],
        shuffle=True,
        random_state=config["development_seed"],
    )
    folds = [
        (dev[train], dev[val])
        for train, val in inner.split(y[dev], y[dev], groups[dev])
    ]
    partitions = [test, *(val for _, val in folds)]
    if not np.array_equal(np.sort(np.concatenate(partitions)), np.arange(len(y))):
        raise ValueError("Holdout and validation assignments must cover every row exactly once")
    for left, right in itertools.combinations(partitions, 2):
        if np.intersect1d(groups[left], groups[right]).size:
            raise ValueError("A predictor group crossed a partition boundary")
    for indices in [dev, test, *(subset for fold in folds for subset in fold)]:
        if np.unique(y[indices]).size != 2:
            raise ValueError("Every training and evaluation partition must contain both classes")
    return dev, test, folds


def save_split(path, y, groups, dev, test, folds):
    assignments = np.zeros(len(y), dtype=int)
    subsets = [("development", "", dev), ("holdout", "", test)]
    for fold_number, (train, val) in enumerate(folds, start=1):
        assignments[val] = fold_number
        subsets.extend([("train", fold_number, train), ("validation", fold_number, val)])
    pd.DataFrame({
        "row_index": np.arange(len(y)),
        "group_id": groups,
        "partition": np.where(assignments == 0, "holdout", "development"),
        "validation_fold": pd.array([x or None for x in assignments], dtype="Int64"),
        "is_phishing": y,
    }).to_csv(path / "split_assignments.csv", index=False)
    pd.DataFrame([
        {
            "partition": name, "fold": fold, "rows": len(indices),
            "groups": len(np.unique(groups[indices])),
            "legitimate": int((y[indices] == 0).sum()),
            "phishing": int(y[indices].sum()),
        }
        for name, fold, indices in subsets
    ]).to_csv(path / "split_summary.csv", index=False)


def encode(x, train, evaluate):
    # Unknown codes would invalidate the one-to-one encoding, so fail explicitly.
    encoder = OneHotEncoder(sparse_output=False, dtype=np.float32, handle_unknown="error")
    x_train = encoder.fit_transform(x.iloc[train])
    x_eval = encoder.transform(x.iloc[evaluate])
    return x_train, x_eval


def fit_torch(x, y, parameters, settings, seed, validation=None):
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    layers = []
    width = x.shape[1]
    for next_width in parameters["hidden_layers"]:
        layers.extend((nn.Linear(width, next_width), nn.ReLU()))
        width = next_width
    layers.append(nn.Linear(width, 1))
    model = nn.Sequential(*layers).to("cpu")
    goal = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=parameters["learning_rate"], weight_decay=settings["weight_decay"]
    )
    tx = torch.from_numpy(x)
    ty = torch.as_tensor(y, dtype=torch.float32)
    evaluate_epochs = set(parameters["checkpoints"])
    if validation is not None:
        vx = torch.from_numpy(validation[0])
        vy = torch.as_tensor(validation[1], dtype=torch.float32)
    history, scores = [], {}
    started = perf_counter()
    evaluation_seconds = 0.0
    elapsed_by_epoch = {}
    for epoch in range(1, parameters["epochs"] + 1):
        model.train()
        for indices in torch.randperm(len(tx), generator=generator).split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = goal(model(tx[indices]).squeeze(1), ty[indices])
            loss.backward()
            optimizer.step()
        elapsed_by_epoch[epoch] = perf_counter() - started - evaluation_seconds
        if validation is not None:
            evaluate_started = perf_counter()
            model.eval()
            with torch.inference_mode():
                train_loss = goal(model(tx).squeeze(1), ty).item()
                val_logits = model(vx).squeeze(1)
                val_loss = goal(val_logits, vy).item()
                history.append((epoch, train_loss, val_loss))
                if epoch in evaluate_epochs:
                    scores[epoch] = average_precision_score(validation[1], val_logits.sigmoid().numpy())
            evaluation_seconds += perf_counter() - evaluate_started
    return model.eval(), history, scores, elapsed_by_epoch


def sklearn_model(name, parameters, config):
    if name == BASELINE:
        return DummyClassifier(strategy="most_frequent")
    if name == LOGISTIC:
        return LogisticRegression(
            **parameters, solver=config["logistic_regression"]["solver"],
            max_iter=config["logistic_regression"]["max_iter"],
            random_state=config["model_seed"],
        )
    return RandomForestClassifier(
        **parameters, n_estimators=config["random_forest"]["n_estimators"],
        max_features=config["random_forest"]["max_features"],
        random_state=config["model_seed"], n_jobs=config["cpu_threads"],
    )


def candidate_parameters(config):
    forest = config["random_forest"]
    mlp = config["mlp"]
    return {
        LOGISTIC: [{"alpha": alpha} for alpha in config["logistic_regression"]["alpha"]],
        FOREST: [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth, leaf in itertools.product(forest["max_depth"], forest["min_samples_leaf"])
        ],
        MLP: [
            {"hidden_layers": widths, "learning_rate": rate}
            for widths, rate in itertools.product(mlp["hidden_layers"], mlp["learning_rate"])
        ],
    }


def tune(feature_set, x, y, folds, config):
    models = candidate_parameters(config)
    candidates, histories, timers = [], [], []
    epochs = config["mlp"]["epoch_candidates"]
    for fold, (train, val) in enumerate(folds, start=1):
        x_train, x_val = encode(x, train, val)
        fitted = {}
        for name, parameters_list in models.items():
            tuning_start = perf_counter()
            for index, parameters in enumerate(parameters_list, start=1):
                if name == MLP:
                    settings = {**parameters, "epochs": max(epochs), "checkpoints": epochs}
                    _, history, scores, times = fit_torch(
                        x_train, y[train], settings, config["mlp"],
                        config["model_seed"] + fold, (x_val, y[val]),
                    )
                    histories.extend({
                        "feature_set": feature_set, "architecture_candidate": index,
                        "fold": fold, "epoch": epoch, "train_loss": train_loss,
                        "validation_loss": val_loss,
                    } for epoch, train_loss, val_loss in history)
                    for epoch in epochs:
                        fitted[name, index, epoch] = (
                            {**parameters, "epochs": epoch}, scores[epoch], times[epoch]
                        )
                else:
                    model = sklearn_model(name, parameters, config)
                    started = perf_counter()
                    model.fit(x_train, y[train])
                    fit_seconds = perf_counter() - started
                    score = average_precision_score(y[val], model.predict_proba(x_val)[:, 1])
                    fitted[name, index, 0] = (parameters, score, fit_seconds)
            timers.append({
                "feature_set": feature_set, "model": name, "fold": fold,
                "tuning_seconds_excluding_preprocessing": perf_counter() - tuning_start,
            })
        for (name, index, epoch), (parameters, score, seconds) in fitted.items():
            candidates.append({
                "feature_set": feature_set, "model": name, "candidate": index,
                "epoch_checkpoint": epoch, "fold": fold, "parameters": json.dumps(parameters),
                "validation_average_precision": score, "fit_seconds": seconds,
            })
        print(f"{feature_set}: finished development fold {fold}", flush=True)

    scores = pd.DataFrame(candidates)
    best = {}
    for name in models:
        mean_scores = (
            scores[scores["model"] == name]
            .groupby(["candidate", "epoch_checkpoint", "parameters"], sort=True)[
                "validation_average_precision"
            ].mean()
        )
        index, epoch, parameters = mean_scores.idxmax()
        best[name] = {
            "candidate": int(index), "epoch_checkpoint": int(epoch),
            "parameters": json.loads(parameters), "mean_validation_ap": float(mean_scores.max()),
        }
    scores["selected"] = [
        best[row.model]["candidate"] == row.candidate
        and best[row.model]["epoch_checkpoint"] == row.epoch_checkpoint
        for row in scores.itertuples(index=False)
    ]
    history = pd.DataFrame(histories)
    history["selected"] = history["architecture_candidate"].eq(best[MLP]["candidate"])
    return best, scores, history, pd.DataFrame(timers)


def metrics(y, scores, threshold, weight):
    predicted = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", sample_weight=weight, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(
        y, predicted, labels=[0, 1], sample_weight=weight
    ).ravel()
    return {
        "accuracy": accuracy_score(y, predicted, sample_weight=weight),
        "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": roc_auc_score(y, scores, sample_weight=weight),
        "average_precision": average_precision_score(y, scores, sample_weight=weight),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "predicted_phishing": int(predicted.sum()),
    }


def refit_evaluate(name, parameters, x_train, y_train, x_test, config):
    started = perf_counter()
    if name == MLP:
        settings = {**parameters, "checkpoints": []}
        model, _, _, _ = fit_torch(x_train, y_train, settings, config["mlp"], config["model_seed"])
        fit_seconds = perf_counter() - started
        with torch.inference_mode():
            score = model(torch.from_numpy(x_test)).squeeze(1).sigmoid().numpy()
    else:
        model = sklearn_model(name, parameters, config)
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - started
        score = model.predict_proba(x_test)[:, 1]
    return score, fit_seconds


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run(dataset, output, config):
    random.seed(config["model_seed"])
    np.random.seed(config["model_seed"])
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.version.cuda is not None:
        raise RuntimeError("Use the pinned CPU-only PyTorch wheel")
    features, y, groups = load_data(dataset, config)
    dev, test, folds = build_split(y, groups, config)
    output.mkdir(parents=True, exist_ok=True)
    save_split(output, y, groups, dev, test, folds)

    chosen, tuning_tables, loss_tables, time_tables = {}, [], [], []
    for name, x in features.items():
        best, tuning, losses, timers = tune(name, x, y, folds, config)
        chosen[name] = best
        tuning_tables.append(tuning)
        loss_tables.append(losses)
        time_tables.append(timers)

    # Finish selection for both feature sets before scoring either holdout.
    _, ids, counts = np.unique(groups[test], return_inverse=True, return_counts=True)
    group_weights = 1.0 / counts[ids]
    all_metrics, all_predictions = [], []
    for feature_set, x in features.items():
        started = perf_counter()
        x_train, x_test = encode(x, dev, test)
        encoding_seconds = perf_counter() - started
        for name in MODELS:
            parameters = chosen[feature_set].get(name, {}).get("parameters", {})
            score, fit_seconds = refit_evaluate(name, parameters, x_train, y[dev], x_test, config)
            model_metrics = {
                "feature_set": feature_set, "model": name,
                "training_seconds": fit_seconds,
                "shared_encoding_seconds": encoding_seconds,
                "validation_average_precision": chosen[feature_set].get(name, {}).get("mean_validation_ap"),
            }
            for label, weight in (("row", None), ("equal_group", group_weights)):
                all_metrics.append({
                    **model_metrics, "weighting": label,
                    **metrics(y[test], score, config["threshold"], weight),
                })
            all_predictions.append(pd.DataFrame({
                "feature_set": feature_set, "model": name, "row_index": test,
                "group_id": groups[test], "is_phishing": y[test], "phishing_score": score,
                "predicted_phishing": (score >= config["threshold"]).astype(int),
                "equal_group_weight": group_weights,
            }))
        print(f"{feature_set}: scored the holdout", flush=True)

    metrics_table = pd.DataFrame(all_metrics)
    predictions = pd.concat(all_predictions, ignore_index=True)
    losses = pd.concat(loss_tables, ignore_index=True)
    metrics_table.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    losses.to_csv(output / "mlp_loss.csv", index=False)
    pd.concat(tuning_tables, ignore_index=True).to_csv(output / "tuning.csv", index=False)
    tuning_times = pd.concat(time_tables, ignore_index=True)
    tuning_times.to_csv(output / "tuning_times.csv", index=False)
    save_json(output / "run_metadata.json", {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "packages": {name: version(name) for name in (
            "numpy", "pandas", "scikit-learn", "scipy", "torch", "threadpoolctl", "matplotlib"
        )},
        "device": "cpu",
        "config": config,
        "features": {key: list(table.columns) for key, table in features.items()},
        "selected": chosen,
        "baseline_strategy": "most_frequent",
    })
    from study_plots import write_figures, write_tables

    write_tables(output, metrics_table, tuning_times, chosen, config["threshold"])
    write_figures(output / "figures", metrics_table, predictions, losses, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "uci-327.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "experiment.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / ".matplotlib-cache"))
    with threadpool_limits(limits=config["cpu_threads"]):
        run(args.dataset, args.output, config)
