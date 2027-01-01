"""Audit the recorded holdout and repeat fixed fits within its development set."""

import argparse
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from run_experiment import (
    FOREST, MODELS, ROOT, load_data, metrics, refit_evaluate, save_json,
    sklearn_model,
)


LOG = logging.getLogger("robustness")


def original_assignments(path, y, groups):
    stored = pd.read_csv(path / "split_assignments.csv").sort_values("row_index")
    if (
        not np.array_equal(stored["row_index"], np.arange(len(y)))
        or not np.array_equal(stored["is_phishing"], y)
        or not np.array_equal(stored["group_id"], groups)
        or set(stored["partition"]) != {"development", "holdout"}
    ):
        raise ValueError("Original assignments do not match the audited dataset")
    dev = stored.loc[stored["partition"].eq("development"), "row_index"].to_numpy()
    test = stored.loc[stored["partition"].eq("holdout"), "row_index"].to_numpy()
    if np.intersect1d(groups[dev], groups[test]).size:
        raise ValueError("Original holdout shares a group with development")
    return dev, test


def audit_errors(path, features, y, groups, holdout, threshold, confidence):
    predictions = pd.read_csv(path / "test_predictions.csv")
    tables, summaries, shared, slices = [], [], [], []
    for label, x in features.items():
        instances = x.iloc[holdout].assign(is_phishing=y[holdout])
        code_columns = list(x.columns)
        vector = instances.groupby(code_columns, sort=False)["is_phishing"]
        instances["vector_holdout_rows"] = vector.transform("size")
        instances["vector_holdout_phishing"] = vector.transform("sum")
        instances["mixed_label_vector"] = (
            instances["vector_holdout_phishing"].gt(0)
            & instances["vector_holdout_phishing"].lt(instances["vector_holdout_rows"])
        )
        aligned = predictions.loc[predictions["feature_set"].eq(label)]
        error_masks = {}
        for name in MODELS:
            model = aligned.loc[aligned["model"].eq(name)].set_index("row_index").sort_index()
            if (
                not np.array_equal(model.index, instances.index)
                or not np.array_equal(model["is_phishing"], y[holdout])
                or not np.array_equal(model["group_id"], groups[holdout])
                or not np.array_equal(
                    model["predicted_phishing"], model["phishing_score"].ge(threshold)
                )
            ):
                raise ValueError(f"Original scores or row identities do not align: {label}, {name}")
            error_masks[name] = model["predicted_phishing"].ne(instances["is_phishing"])
            for kind, actual in (("FP", 0), ("FN", 1)):
                cohort = instances.loc[instances["is_phishing"].eq(actual)]
                errors = cohort.loc[error_masks[name]].join(
                    model[["group_id", "phishing_score", "predicted_phishing"]]
                )
                predicted_score = errors["phishing_score"]
                errors["high_score_for_wrong_class"] = (
                    predicted_score.ge(confidence) if kind == "FP"
                    else (1 - predicted_score).ge(confidence)
                )
                tables.append(
                    errors.assign(feature_set=label, model=name, error=kind)
                    .drop(columns=code_columns).reset_index(names="row_index")
                )
                summaries.append({
                    "feature_set": label, "model": name, "error": kind,
                    "class_rows": len(cohort), "errors": len(errors),
                    "error_rate": len(errors) / len(cohort),
                    "groups_with_errors": errors["group_id"].nunique(),
                    "errors_in_mixed_label_vectors": int(errors["mixed_label_vector"].sum()),
                    "high_score_errors": int(errors["high_score_for_wrong_class"].sum()),
                    "median_phishing_score": predicted_score.median(),
                })
                for column in code_columns:
                    for code, members in cohort.groupby(column, sort=True):
                        wrong = int(error_masks[name].loc[members.index].sum())
                        slices.append({
                            "feature_set": label, "model": name, "error": kind,
                            "feature": column, "code": code, "class_rows": len(members),
                            "errors": wrong, "error_rate": wrong / len(members),
                            "overall_class_error_rate": len(errors) / len(cohort),
                        })
        flags = pd.DataFrame(error_masks)
        flags.insert(0, "is_phishing", y[holdout])
        flags.insert(0, "group_id", groups[holdout])
        flags.insert(0, "feature_set", label)
        shared.append(flags.reset_index(names="row_index"))
        vectors = instances.drop_duplicates(code_columns)
        min_errors = np.minimum(
            vectors["vector_holdout_phishing"],
            vectors["vector_holdout_rows"] - vectors["vector_holdout_phishing"],
        ).sum()
        LOG.info("%s: %d mixed-label holdout vectors, minimum deterministic errors %d",
                 label, vectors["mixed_label_vector"].sum(), min_errors)
    return tuple(map(pd.DataFrame, (summaries, slices))) + (
        pd.concat(tables, ignore_index=True), pd.concat(shared, ignore_index=True),
    )


def validation_split(dev, y, groups, folds, seed):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(dev, y[dev], groups[dev]))
    train, val = dev[train_idx], dev[val_idx]
    if (
        np.intersect1d(groups[train], groups[val]).size
        or any(np.unique(y[indices]).size != 2 for indices in (train, val))
        or not np.array_equal(np.sort(np.r_[train, val]), dev)
    ):
        raise ValueError(f"Invalid group-disjoint development split for seed {seed}")
    return train, val


def repeat_fits(features, y, groups, dev, original, settings):
    runs, partitions, seeds_scores, importance = [], [], [], []
    for seed in settings["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        config = {**original["config"], "model_seed": seed}
        train, val = validation_split(dev, y, groups, settings["validation_folds"], seed)
        partitions.append(pd.DataFrame({
            "seed": seed, "row_index": np.r_[train, val], "group_id": groups[np.r_[train, val]],
            "is_phishing": y[np.r_[train, val]],
            "partition": np.repeat(["train", "validation"], [len(train), len(val)]),
        }))
        LOG.info("Seed %d: train %d rows / %d groups, validation %d rows / %d groups",
                 seed, len(train), len(np.unique(groups[train])), len(val), len(np.unique(groups[val])))
        evaluation = np.r_[train, val]
        for label, x in features.items():
            encoder = OneHotEncoder(sparse_output=False, dtype=np.float32, handle_unknown="error")
            x_train = encoder.fit_transform(x.iloc[train])
            x_evaluation = encoder.transform(x.iloc[evaluation])
            for name in MODELS:
                parameters = original["selected"][label].get(name, {}).get("parameters", {})
                if name == FOREST:
                    forest = sklearn_model(name, parameters, config)
                    started = perf_counter()
                    forest.fit(x_train, y[train])
                    seconds = perf_counter() - started
                    score = forest.predict_proba(x_evaluation)[:, 1]
                else:
                    score, seconds = refit_evaluate(
                        name, parameters, x_train, y[train], x_evaluation, config
                    )
                for partition, idx, scoring in [
                    ("train", train, score[:len(train)]), ("validation", val, score[len(train):]),
                ]:
                    runs.append({
                        "seed": seed, "feature_set": label, "model": name,
                        "partition": partition, "rows": len(idx), "groups": len(np.unique(groups[idx])),
                        "phishing_rows": int(y[idx].sum()), "training_seconds": seconds,
                        **metrics(y[idx], scoring, config["threshold"], None),
                    })
                LOG.info("Seed %d | %s | %s | validation F1 %.6f | ROC-AUC %.6f | fit %.6f s",
                         seed, label, name, runs[-1]["f1"], runs[-1]["roc_auc"], seconds)
                seeds_scores.append(pd.DataFrame({
                    "seed": seed, "feature_set": label, "model": name, "row_index": val,
                    "is_phishing": y[val], "phishing_score": score[len(train):],
                }))
                if name == FOREST:
                    started = perf_counter()
                    result = permutation_importance(
                        make_pipeline(encoder, forest), x.iloc[val], y[val], scoring="roc_auc",
                        n_repeats=settings["permutation_repeats"], n_jobs=1,
                        random_state=seed + settings["permutation_seed_offset"],
                    )
                    baseline_auc = runs[-1]["roc_auc"]
                    importance.extend(
                        {
                            "seed": seed, "feature_set": label, "feature": column,
                            "repeat": repeat, "validation_baseline_roc_auc": baseline_auc,
                            "roc_auc_drop": drop, "permuted_roc_auc": baseline_auc - drop,
                        }
                        for column, drops in zip(x.columns, result.importances, strict=True)
                        for repeat, drop in enumerate(drops, start=1)
                    )
                    LOG.info("Seed %d | %s | validation permutation importance %.3f s",
                             seed, label, perf_counter() - started)
    return (
        pd.DataFrame(runs), pd.concat(partitions, ignore_index=True),
        pd.concat(seeds_scores, ignore_index=True), pd.DataFrame(importance),
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, settings):
    original = json.loads((args.original / "run_metadata.json").read_text(encoding="utf-8"))
    config = original["config"]
    if len(settings["seeds"]) != 5 or len(set(settings["seeds"])) != 5:
        raise ValueError("Exactly five distinct seeds are required")
    features, y, groups = load_data(args.dataset, config)
    dev, holdout = original_assignments(args.original, y, groups)
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.version.cuda is not None:
        raise RuntimeError("The robustness run requires the pinned CPU-only PyTorch wheel")
    LOG.info("Audited CSV SHA-256 %s", config["dataset_sha256"])
    LOG.info("Fixed original selections. No new tuning. Original holdout used only for error audit.")
    LOG.info("Seeds %s; permutation repeats %d", settings["seeds"], settings["permutation_repeats"])
    errors, slices, error_rows, overlap = audit_errors(
        args.original, features, y, groups, holdout, config["threshold"],
        settings["high_confidence_error_threshold"],
    )
    with threadpool_limits(limits=config["cpu_threads"]):
        runs, splits, validation_predictions, perm = repeat_fits(
            features, y, groups, dev, original, settings
        )
    validation = runs[runs["partition"].eq("validation")]
    summary = validation.groupby(["feature_set", "model"], sort=False).agg(
        seeds=("seed", "size"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
        roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
    ).reset_index()
    by_seed = perm.groupby(["feature_set", "feature", "seed"], sort=False)["roc_auc_drop"].agg(
        mean_drop="mean", repeat_sd="std",
    ).reset_index()
    perm_summary = by_seed.groupby(["feature_set", "feature"], sort=False)["mean_drop"].agg(
        mean_drop="mean", seed_sd="std", min_seed_mean="min", max_seed_mean="max",
    ).reset_index().sort_values(["feature_set", "mean_drop"], ascending=[True, False])
    for name, table in {
        "holdout_error_summary": errors, "holdout_error_slices": slices,
        "holdout_error_rows": error_rows, "holdout_error_overlap": overlap,
        "seed_metrics": runs, "seed_summary": summary, "split_assignments": splits,
        "validation_predictions": validation_predictions,
        "permutation_repeats": perm, "permutation_by_seed": by_seed,
        "permutation_summary": perm_summary,
    }.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    save_json(args.output / "run_metadata.json", {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {key: version(key) for key in original["packages"]},
        "device": "cpu",
        "settings": settings, "original_experiment_config": config,
        "original_selected": original["selected"],
        "source_sha256": {file: digest(args.original / file) for file in (
            "run_metadata.json", "split_assignments.csv", "test_predictions.csv",
        )},
    })
    from robustness_plots import plot_results

    plot_results(args.output, validation, summary, errors, perm_summary)
    LOG.info("Saved error audit, repeat metrics, validation importance and three figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "uci-327.csv")
    parser.add_argument("--original", type=Path, default=ROOT / "results")
    parser.add_argument("--settings", type=Path, default=ROOT / "robustness.json")
    parser.add_argument("--output", type=Path, default=ROOT / "robustness")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(options.output.resolve() / ".matplotlib-cache"))
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(
            options.output / "run.log", mode="w", encoding="utf-8"
        )],
    )
    LOG.setLevel(logging.INFO)
    LOG.info("Script arguments: %s", subprocess.list2cmdline(sys.argv))
    run(options, json.loads(options.settings.read_text(encoding="utf-8")))
