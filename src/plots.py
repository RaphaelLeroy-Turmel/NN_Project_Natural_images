"""Common figures for the three tracks (matplotlib).

Every function takes tables from src/results.py and a `colors` dict {label: color}:
a model keeps the same color in every figure (the color follows the model, not its rank).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window: works in a child process and on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.training import run_dir

# Categorical colors, always used in this order (color-blind friendly palette)
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT_COLOR, GRID_COLOR = "#3d3d3d", "#e6e6e6"

METHOD_AXES = {  # x axis of each degradation: title, label of a level
    "masque": ("Hidden part of the image (centered black square)", lambda v: f"{v:.0%}"),
    "flou": ("Gaussian blur radius (px)", lambda v: f"{v:g}"),
    "pixelisation": ("Intermediate size (px), 128 = original", lambda v: f"{int(v)}"),
}


def assign_colors(labels):
    """{label: color} in a fixed order. More than 8 models: use several figures instead."""
    labels = list(labels)
    if len(labels) > len(SERIES_COLORS):
        raise ValueError(f"{len(labels)} models for {len(SERIES_COLORS)} colors: split the figure")
    return dict(zip(labels, SERIES_COLORS))


def _style(ax):
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure saved:", path)


def plot_robustness(table, colors, path, title, methods=None):
    """Accuracy on the degraded test set, one panel per degradation method.

    table: columns label, method, level, accuracy (one line per seed), from
           results.collect_robustness + a "label" column
    """
    methods = methods or [m for m in METHOD_AXES if m in set(table["method"])]
    fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 4), squeeze=False)
    for ax, method in zip(axes[0], methods):
        subset = table[table["method"] == method]
        levels = sorted(subset["level"].unique(), reverse=(method == "pixelisation"))
        positions = {level: i for i, level in enumerate(levels)}  # equal spacing between levels
        for label in [lab for lab in colors if lab in set(subset["label"])]:  # fixed order
            stats = (subset[subset["label"] == label].groupby("level")["accuracy"]
                     .agg(["mean", "std"]).reindex(levels))
            ax.errorbar(
                [positions[level] for level in levels], 100 * stats["mean"],
                yerr=100 * stats["std"].fillna(0), label=label,
                color=colors[label],
                linewidth=2, marker="o", markersize=6, capsize=3,
                markeredgecolor="white", markeredgewidth=1.5,
            )
        axis_title, fmt = METHOD_AXES[method]
        ax.set_xticks(range(len(levels)), [fmt(level) for level in levels])
        ax.set_xlabel(axis_title, color=TEXT_COLOR, fontsize=9)
        ax.set_title(method.capitalize(), color=TEXT_COLOR, fontsize=11, loc="left")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Test accuracy (%)", color=TEXT_COLOR, fontsize=9)
        _style(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3), frameon=False,
               bbox_to_anchor=(0.5, -0.02 - 0.05 * ((len(labels) - 1) // 3)), fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout(rect=(0, 0.08 + 0.05 * ((len(labels) - 1) // 3), 1, 1))
    _save(fig, path)


def plot_mask_training(table, colors, path, title):
    """Part 3 of the protocol: one panel per model, accuracy on the masked test set.

    Solid line: model trained on clean images. Dashed line: same model trained with
    part of the train set masked. table: columns model, trained_on ("clean" or "masked"),
    level, accuracy (one line per seed, method "masque" only).
    """
    models = list(dict.fromkeys(table["model"]))
    n_cols = min(len(models), 3)
    n_rows = int(np.ceil(len(models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.4 * n_rows),
                             squeeze=False, sharey=True)
    levels = sorted(table["level"].unique())
    for ax, model in zip(axes.flat, models):
        for trained_on, style in (("clean", "-"), ("masked", "--")):
            subset = table[(table["model"] == model) & (table["trained_on"] == trained_on)]
            if subset.empty:
                continue
            stats = subset.groupby("level")["accuracy"].agg(["mean", "std"]).reindex(levels)
            ax.errorbar(range(len(levels)), 100 * stats["mean"], yerr=100 * stats["std"].fillna(0),
                        color=colors[model], linestyle=style, linewidth=2, marker="o", markersize=6,
                        capsize=3, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xticks(range(len(levels)), [f"{level:.0%}" for level in levels])
        ax.set_title(model, color=TEXT_COLOR, fontsize=10, loc="left")
        ax.set_ylim(0, 100)
        _style(ax)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy (%)", color=TEXT_COLOR, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Hidden part of the test image", color=TEXT_COLOR, fontsize=9)
    legend = [plt.Line2D([], [], color=TEXT_COLOR, linestyle="-", linewidth=2, label="trained on clean images"),
              plt.Line2D([], [], color=TEXT_COLOR, linestyle="--", linewidth=2, label="trained with masked images")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, path)


def plot_pollution_curve(runs, colors, path, title, metric="test_accuracy"):
    """Test metric against the polluted fraction of the training set (mean ± std over seeds).

    runs: columns label, pollution_fraction, <metric>, seed (from results.collect_runs + label)
    """
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label in [lab for lab in colors if lab in set(runs["label"])]:  # fixed order
        stats = (runs[runs["label"] == label].groupby("pollution_fraction")[metric]
                 .agg(["mean", "std"]).sort_index())
        ax.errorbar(100 * stats.index, 100 * stats["mean"], yerr=100 * stats["std"].fillna(0),
                    label=label, color=colors[label], linewidth=2, marker="o", markersize=6,
                    capsize=3, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("Training labels replaced by a wrong class (%)", color=TEXT_COLOR, fontsize=9)
    ax.set_ylabel(metric.replace("_", " ").capitalize() + " (%)", color=TEXT_COLOR, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    _save(fig, path)


def _phase2_start(run, curve):
    """First epoch of phase 2 (unfreezing), or None for a single-phase run.

    New runs have a "stage" column. Old track C runs do not: phase 2 is then found from
    config.yaml, only when no phase stopped early (epochs_run = epochs_head + epochs_finetune).
    """
    if "stage" in curve:
        return curve.loc[curve["stage"] == 2, "epoch"].min() if curve["stage"].max() > 1 else None
    config = yaml.safe_load((run_dir(run) / "config.yaml").read_text(encoding="utf-8"))
    if config.get("unfreeze_last_n_layers", 0) > 0 and config.get("epochs_run") == (
        config.get("epochs_head", 0) + config.get("epochs_finetune", 0)
    ):
        return config["epochs_head"] + 1
    return None


def plot_learning_curves(groups, colors, path, title="Learning curves (one line per seed)"):
    """One panel per model: train loss (dashed) and validation loss (solid) per epoch.

    groups: {label: [run names]}. One panel per model, because models that share their
    first epochs (C frozen and phase 1 of C fine-tuning) would hide each other on one plot.
    A dotted vertical line marks the start of phase 2 (layers unfrozen).
    """
    from matplotlib.ticker import MaxNLocator

    n = len(groups)
    n_cols = min(n, 3)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.4 * n_rows),
                             squeeze=False, sharey=True)
    for ax, (label, runs) in zip(axes.flat, groups.items()):
        for run in runs:
            for file_name, style in (("train_loss.csv", "--"), ("valid_loss.csv", "-")):
                curve = pd.read_csv(run_dir(run) / file_name)
                epochs = curve["epoch"] if "epoch" in curve else np.arange(1, len(curve) + 1)
                ax.plot(epochs, curve["loss"], color=colors[label], linestyle=style,
                        linewidth=1.5, alpha=0.85)
            start = _phase2_start(run, curve)
            if start:
                ax.axvline(start - 0.5, color="#9c9c9c", linestyle=":", linewidth=1)
        ax.set_yscale("log")  # losses go from about 1 down to 0.0001
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(label, color=TEXT_COLOR, fontsize=10, loc="left")
        _style(ax)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cross-entropy (log scale)", color=TEXT_COLOR, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch", color=TEXT_COLOR, fontsize=9)
    legend = [plt.Line2D([], [], color=TEXT_COLOR, linestyle="--", linewidth=1.5, label="train"),
              plt.Line2D([], [], color=TEXT_COLOR, linestyle="-", linewidth=1.5, label="validation"),
              plt.Line2D([], [], color="#9c9c9c", linestyle=":", linewidth=1, label="start of phase 2 (unfreezing)")]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, path)


def plot_confusions(matrices, class_names, path, title="Test confusion matrices (summed over the seeds)"):
    """One confusion matrix per model. matrices: {label: 2D array}, true classes in rows.

    The color shows the errors only (one blue ramp); the diagonal stays white, its count in gray.
    """
    n = len(matrices)
    n_cols = min(n, 3)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 4.4 * n_rows), squeeze=False)
    for ax, (label, matrix) in zip(axes.flat, matrices.items()):
        matrix = np.asarray(matrix)
        errors = matrix.copy()
        np.fill_diagonal(errors, 0)
        top = max(errors.max(), 1)
        ax.imshow(errors, cmap="Blues", vmin=0, vmax=top)
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                if matrix[i, j]:
                    color = "#9c9c9c" if i == j else ("white" if errors[i, j] > top / 2 else TEXT_COLOR)
                    ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7, color=color)
        ax.set_xticks(range(len(class_names)), class_names, rotation=60, fontsize=8)
        ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
        ax.set_xlabel("Predicted", color=TEXT_COLOR, fontsize=9)
        ax.set_ylabel("True", color=TEXT_COLOR, fontsize=9)
        ax.set_title(label, color=TEXT_COLOR, fontsize=10, loc="left")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout()
    _save(fig, path)