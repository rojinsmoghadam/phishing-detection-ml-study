"""Export experiment tables and publication-ready static figures."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import roc_curve


MODEL_STYLE = {
    "Majority baseline": ("#64748b", ":", "s"),
    "Logistic regression": ("#2166ac", "-", "o"),
    "Random forest": ("#087e71", "--", "^"),
    "PyTorch MLP": ("#a13661", "-.", "D"),
}
PANELS = ("29 predictors", "25 predictors")
METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "roc_auc": "ROC-AUC", "average_precision": "Average precision",
}


def save_figure(fig, destination, name):
    fig.savefig(destination / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(destination / f"{name}.png", dpi=320)
    plt.close(fig)


def two_panels(title, size=(10.2, 4.4)):
    fig, axes = plt.subplots(1, 2, figsize=size, layout="constrained")
    fig.suptitle(title, fontweight="bold", x=0.02, ha="left")
    for ax, title in zip(axes, PANELS, strict=True):
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def comparison(table, destination):
    row_data = table[table["weighting"] == "row"]
    fig, axes = two_panels("Held-out classification performance", (10.2, 4.5))
    for ax, panel in zip(axes, PANELS, strict=True):
        values = row_data[row_data["feature_set"] == panel].set_index("model")
        positions = np.arange(len(METRICS))
        for offset, (name, (color, _, marker)) in zip(
            np.linspace(-0.25, 0.25, len(MODEL_STYLE)), MODEL_STYLE.items(), strict=True
        ):
            ax.scatter(values.loc[name, list(METRICS)], positions + offset, color=color,
                       marker=marker, s=35, label=name, zorder=3)
        ax.set_yticks(positions, METRICS.values())
        ax.invert_yaxis()
        ax.set(xlim=(-0.03, 1.03), xticks=np.linspace(0, 1, 6), xlabel="Score")
        ax.grid(axis="x", color="#dbe3eb")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                   frameon=False, ncol=2)
    save_figure(fig, destination, "comparison")


def timing(table, destination):
    row_data = table[table["weighting"] == "row"]
    fig, axes = two_panels("Final CPU model-fit time", (10.2, 3.4))
    times = row_data["training_seconds"]
    low, high = times.min() / 2, times.max() * 4
    for ax, panel in zip(axes, PANELS, strict=True):
        values = row_data[row_data["feature_set"] == panel].set_index("model")
        for name, (color, _, marker) in MODEL_STYLE.items():
            seconds = values.loc[name, "training_seconds"]
            ax.scatter(seconds, name, color=color, marker=marker, s=40, zorder=3)
            label = f"{seconds * 1000:.3f} ms" if seconds < 0.001 else f"{seconds:.3f} s"
            ax.annotate(label, (seconds, name), xytext=(6, 0),
                        textcoords="offset points", va="center", color=color, fontsize=9)
        ax.invert_yaxis()
        ax.set(xscale="log", xlim=(low, high), xlabel="Elapsed seconds (log scale)")
        ax.grid(axis="x", color="#dbe3eb", which="major")
    save_figure(fig, destination, "training-time")


def roc_curves(predictions, metrics, destination):
    fig, axes = two_panels("Held-out ROC curves", (9.5, 4.8))
    for ax, panel in zip(axes, PANELS, strict=True):
        panel_predictions = predictions[predictions["feature_set"] == panel]
        summary = metrics[(metrics["feature_set"] == panel) & (metrics["weighting"] == "row")]
        summary = summary.set_index("model")
        for name, (color, style, _) in MODEL_STYLE.items():
            model = panel_predictions[panel_predictions["model"] == name]
            fpr, tpr, _ = roc_curve(model["is_phishing"], model["phishing_score"])
            ax.plot(fpr, tpr, color=color, linestyle=style, linewidth=1.8,
                    label=f"{name} ({summary.loc[name, 'roc_auc']:.4f})")
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
               ylabel="True positive rate")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#e6ebf0")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    save_figure(fig, destination, "roc-curves")


def confusions(metrics, destination):
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 6.0), layout="constrained")
    fig.suptitle("Held-out confusion matrices", fontweight="bold", x=0.02, ha="left")
    for row, panel in enumerate(PANELS):
        subset = metrics[(metrics["feature_set"] == panel) & (metrics["weighting"] == "row")]
        subset = subset.set_index("model")
        for column, name in enumerate(MODEL_STYLE):
            ax = axes[row, column]
            counts = subset.loc[name, ["tn", "fp", "fn", "tp"]].to_numpy(dtype=int).reshape(2, 2)
            shares = counts / counts.sum(axis=1, keepdims=True)
            image = ax.imshow(shares, vmin=0, vmax=1, cmap="Blues")
            for i, j in np.ndindex(2, 2):
                share = shares[i, j]
                ax.text(j, i, f"{counts[i, j]:,}\n{share:.1%}", ha="center",
                        va="center", color="white" if share > 0.57 else "#192938",
                        fontweight="bold")
            ax.set_title(f"{name}\n{panel}", fontsize=10)
            ax.set_xticks([0, 1], ["Legitimate", "Phishing"])
            ax.set_yticks([0, 1], ["Legitimate", "Phishing"] if column == 0 else [])
            if column == 0:
                ax.set_ylabel("Actual class")
            if row == 1:
                ax.set_xlabel("Predicted class")
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=axes, fraction=0.023, pad=0.02, format=PercentFormatter(1))
    bar.set_label("Share within actual class")
    save_figure(fig, destination, "confusion-matrices")


def loss_curves(losses, selected, destination):
    fig, axes = two_panels("MLP training and validation loss", (10.2, 4.5))
    axes[1].sharey(axes[0])
    for ax, panel in zip(axes, PANELS, strict=True):
        subset = losses[(losses["feature_set"] == panel) & losses["selected"]]
        for column, color, label in [
            ("train_loss", "#2166ac", "Training"), ("validation_loss", "#a13661", "Validation")
        ]:
            by_epoch = subset.groupby("epoch")[column].agg(["mean", "std"])
            ax.plot(by_epoch.index, by_epoch["mean"], color=color, linewidth=1.8, label=label)
            ax.fill_between(by_epoch.index, by_epoch["mean"] - by_epoch["std"],
                            by_epoch["mean"] + by_epoch["std"], color=color, alpha=0.16)
        epoch = selected[panel]["PyTorch MLP"]["parameters"]["epochs"]
        ax.axvline(epoch, color="#64748b", linestyle="--", linewidth=1, label=f"Refit budget ({epoch})")
        ax.set(xlabel="Epoch", ylabel="Binary cross-entropy")
        ax.grid(color="#e6ebf0")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.supxlabel("Lines show development-fold means. Shading shows ±1 fold standard deviation.",
                  fontsize=9)
    save_figure(fig, destination, "mlp-loss")


def write_figures(destination, metrics, predictions, losses, selected):
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#192938",
        "text.color": "#192938", "axes.edgecolor": "#aab7c4", "pdf.fonttype": 42,
        "axes.titlesize": 11, "figure.titlesize": 15, "savefig.facecolor": "white",
    }):
        comparison(metrics, destination)
        timing(metrics, destination)
        roc_curves(predictions, metrics, destination)
        confusions(metrics, destination)
        loss_curves(losses, selected, destination)


def write_tables(destination, table, times, selected, threshold=0.5):
    lines = [
        "# Held-out results", "",
        f"Positive class is phishing. Threshold is {threshold:g}. Final fit times exclude encoding "
        "and prediction. Precision is recorded as zero when a model predicts no phishing rows.",
        "",
    ]
    for panel in PANELS:
        for weighting, label in [("row", "Per-row metrics"), ("equal_group", "Equal group weights")]:
            lines.extend([
                f"## {panel} · {label}", "",
                "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            subset = table[(table["feature_set"] == panel) & (table["weighting"] == weighting)]
            for row in subset.to_dict("records"):
                fields = [row["model"], *(f"{row[key]:.4f}" for key in METRICS)]
                lines.append("| " + " | ".join(fields) + " |")
            lines.append("")
    lines.extend([
        "## Per-row confusion counts and CPU time", "",
        "| Predictors | Model | TN | FP | FN | TP | Final fit (s) | Development tuning (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in table[table["weighting"] == "row"].itertuples(index=False):
        timer = times[(times["feature_set"] == row.feature_set) & (times["model"] == row.model)]
        tuning = timer["tuning_seconds_excluding_preprocessing"].sum()
        tuning_text = f"{tuning:.3f}" if not timer.empty else "—"
        lines.append(
            f"| {row.feature_set} | {row.model} | {int(row.tn)} | {int(row.fp)} | "
            f"{int(row.fn)} | {int(row.tp)} | {row.training_seconds:.6f} | {tuning_text} |"
        )
    lines.extend(["", "## Selected configurations", ""])
    for panel in PANELS:
        lines.extend([f"### {panel}", ""])
        for name, choice in selected[panel].items():
            settings = ", ".join(f"`{key}={value}`" for key, value in choice["parameters"].items())
            lines.append(f"- {name}, {settings}, mean validation AP {choice['mean_validation_ap']:.4f}.")
        lines.append("")
    (destination / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
