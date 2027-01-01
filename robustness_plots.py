"""Scientific figures for fixed-configuration robustness and holdout errors."""

import numpy as np
from matplotlib.ticker import PercentFormatter

from study_plots import MODEL_STYLE, PANELS, plt, save_figure


BASELINE = "Majority baseline"


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e1e8ef")
    ax.set_axisbelow(True)


def seed_figure(destination, validation, summary):
    learned = tuple(model for model in MODEL_STYLE if model != BASELINE)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6), layout="constrained")
    fig.suptitle("Validation performance across five grouped splits", fontweight="bold")
    for column, (metric, label) in enumerate([("f1", "Phishing F1"), ("roc_auc", "ROC-AUC")]):
        values = validation.loc[validation["model"].isin(learned), metric]
        low = max(0, values.min() - 0.008)
        high = min(1.002, values.max() + 0.008)
        for row, feature_set in enumerate(PANELS):
            ax = axes[row, column]
            style_axis(ax)
            ax.set_title(f"{feature_set} · {label}", loc="left")
            for position, name in enumerate(learned):
                samples = validation[
                    validation["feature_set"].eq(feature_set) & validation["model"].eq(name)
                ].sort_values("seed")
                result = summary[
                    summary["feature_set"].eq(feature_set) & summary["model"].eq(name)
                ].iloc[0]
                color, _, marker = MODEL_STYLE[name]
                ax.scatter(samples[metric], position + np.linspace(-0.15, 0.15, len(samples)),
                           color=color, alpha=0.55, s=22, zorder=3)
                ax.errorbar(result[f"{metric}_mean"], position,
                            xerr=result[f"{metric}_sd"], fmt=marker, markersize=6,
                            color=color, linewidth=1.5, capsize=3, zorder=4)
            ax.set(yticks=np.arange(len(learned)), yticklabels=learned,
                   xlim=(low, high), ylim=(len(learned) - 0.5, -0.5))
            ax.set_xlabel(label)
    fig.supxlabel(
        "Small dots show individual seeds. Large markers show mean ± 1 sample SD. "
        "Majority baseline in all runs: F1 = 0, ROC-AUC = 0.5.", fontsize=9
    )
    save_figure(fig, destination, "seed-variability")


def error_figure(destination, errors):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), layout="constrained")
    fig.suptitle("False positives and false negatives on the original holdout", fontweight="bold")
    models = list(MODEL_STYLE)
    positions = np.arange(len(models))
    for ax, feature_set in zip(axes, PANELS, strict=True):
        ax.set_title(feature_set, loc="left")
        style_axis(ax)
        for offset, kind, color, label in [
            (-0.14, "FP", "#2166ac", "FP / actual legitimate"),
            (0.14, "FN", "#a13661", "FN / actual phishing"),
        ]:
            data = errors[errors["feature_set"].eq(feature_set) & errors["error"].eq(kind)]
            data = data.set_index("model").loc[models]
            ax.barh(positions + offset, data["error_rate"], height=0.24, color=color, label=label)
            for y, rate, count in zip(positions + offset, data["error_rate"], data["errors"]):
                ax.text(rate + 0.012, y, f"{count:,}", va="center", color=color, fontsize=9)
        ax.set(yticks=positions, yticklabels=models, xlim=(0, 1.16),
               xticks=np.linspace(0, 1, 6), xlabel="Error rate within actual class")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)
    save_figure(fig, destination, "holdout-errors")


def importance_figure(destination, importance):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.3), layout="constrained")
    fig.suptitle("Random forest permutation importance on grouped validation data",
                 fontweight="bold")
    top = [importance[importance["feature_set"].eq(label)].head(10) for label in PANELS]
    limits = (
        min(0, min((data["mean_drop"] - data["seed_sd"]).min() for data in top)) - 0.004,
        max((data["mean_drop"] + data["seed_sd"]).max() for data in top) + 0.004,
    )
    for ax, label, data in zip(axes, PANELS, top, strict=True):
        style_axis(ax)
        ax.set_title(label, loc="left")
        y = np.arange(len(data))
        ax.axvline(0, color="#64748b", linewidth=1)
        ax.errorbar(data["mean_drop"], y, xerr=data["seed_sd"], fmt="o",
                    markersize=5, color="#087e71", linewidth=1.4, capsize=3)
        ax.set(
            yticks=y, yticklabels=data["feature"].str.replace("_", " "),
            xlim=limits, xlabel="Decrease in validation ROC-AUC",
        )
        ax.invert_yaxis()
    fig.supxlabel("Top 10 in each feature set. Mean ± 1 sample SD across seed-level means.",
                  fontsize=9)
    save_figure(fig, destination, "validation-permutation-importance")


def plot_results(output, validation, summary, errors, importance):
    destination = output / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#192938",
        "axes.labelcolor": "#192938", "axes.edgecolor": "#aab7c4", "pdf.fonttype": 42,
        "axes.titlesize": 11, "figure.titlesize": 14, "savefig.facecolor": "white",
    }):
        seed_figure(destination, validation, summary)
        error_figure(destination, errors)
        importance_figure(destination, importance)
