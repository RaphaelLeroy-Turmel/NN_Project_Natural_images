"""Read the results of every run (old formats included), summarize them, compare them.

This module does NOT import TensorFlow: it can be used anywhere, even without the weights.
"""
import re

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

from src.evaluation import read_output
from src.training import RESULTS_DIR, run_dir


def group_name(run):
    """Name of the run without its seed: the runs of one config over several seeds."""
    return re.sub(r"_seed\d+$", "", run)


def _validation_metrics(folder, config):
    """Validation metrics: valid_output.json, or the old places in config.yaml (A, B)."""
    output = read_output(folder, "valid")
    if output:
        return output
    if "validation" in config:                      # old track A
        return config["validation"]
    if "val_loss" in config:                        # old track B
        return {"loss": config["val_loss"], "accuracy": config.get("val_accuracy"),
                "f1_macro": config.get("val_f1_macro")}
    return {}


def collect_runs(pattern="*"):
    """One line per finished run of results/ matching pattern (e.g. "C_*")."""
    rows = []
    for folder in sorted(RESULTS_DIR.glob(pattern)):
        config_file = folder / "config.yaml"
        if not folder.is_dir() or folder.name.endswith(".partial") or not config_file.is_file():
            continue
        config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        if "seed" not in config or not re.match(r"[A-Z]_", folder.name):
            continue  # not a run of the protocol (old exploration folder)
        method = config.get("pollution_method")
        fraction = config.get("pollution_fraction")
        if fraction is None:                        # old runs: percent instead of fraction
            fraction = (config.get("pollution_percent") or 0) / 100
        row = {
            "run": folder.name,
            "group": group_name(folder.name),
            "track": config.get("track") or folder.name.split("_")[0],
            "seed": config["seed"],
            "resize": config.get("resize", "direct"),
            "pollution_method": method if fraction else None,
            "pollution_fraction": float(fraction or 0),
            "pollution_level": config.get("pollution_level"),
            "total_params": config.get("total_params", config.get("n_parameters")),
            "trainable_params": config.get("trainable_params", config.get("n_trainable_parameters")),
            "training_time_s": config.get("training_time_s", config.get("training_seconds")),
            "epochs_run": config.get("epochs_run", config.get("epochs")),
        }
        for prefix, metrics in (("val", _validation_metrics(folder, config)),
                                ("test", read_output(folder, "test") or {})):
            for key in ("loss", "accuracy", "f1_macro", "n_errors", "n_images"):
                row[f"{prefix}_{key}"] = metrics.get(key, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(runs, metrics=("val_loss", "val_accuracy", "val_f1_macro"), by="group"):
    """Mean and standard deviation over the seeds, one line per group."""
    grouped = runs.groupby(by)
    table = grouped[list(metrics)].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table["n_seeds"] = grouped["seed"].count()
    return table


def wilson_interval(n_errors, n_images, z=1.96):
    """95 % confidence interval of the accuracy, from a number of errors (Wilson method)."""
    p = n_errors / n_images  # error rate
    center = (p + z**2 / (2 * n_images)) / (1 + z**2 / n_images)
    half = z * np.sqrt(p * (1 - p) / n_images + z**2 / (4 * n_images**2)) / (1 + z**2 / n_images)
    return 1 - (center + half), 1 - (center - half)  # accuracy low, accuracy high


def mcnemar(run_a, run_b, split="test"):
    """Exact McNemar test between two runs, on the same images.

    Only the images where the two models disagree count:
    only_a_correct = A right and B wrong, only_b_correct = the opposite.
    p_value < 0.05: the difference is unlikely to be chance.
    """
    a = pd.read_csv(run_dir(run_a) / f"{split}_predictions.csv")
    b = pd.read_csv(run_dir(run_b) / f"{split}_predictions.csv")
    assert (a["y_true"].values == b["y_true"].values).all(), "The two runs do not use the same images"
    a_ok = a["y_pred"] == a["y_true"]
    b_ok = b["y_pred"] == b["y_true"]
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p_value = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b, 0.5).pvalue
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": float(p_value)}


def collect_robustness(runs):
    """robustness.csv of several runs, in one table (runs without the file are ignored)."""
    tables = []
    for run in runs:
        path = run_dir(run) / "robustness.csv"
        if path.is_file():
            table = pd.read_csv(path)
            table["group"] = group_name(run)
            tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
