"""Final comparison of the finalists of the three tracks. Nothing is trained here.

    python compare_all.py

Run it after the `final` step of run_a.py, run_b.py and run_c.py (or after their
results have been merged into the repository). Missing results are skipped with a message.
Everything is written in results/comparison/.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import run_a
import run_b
import run_c
from src.plots import (assign_colors, plot_confusions, plot_learning_curves, plot_mask_training,
                       plot_pollution_curve, plot_robustness)
from src.protocol import SEEDS, TRAIN_POLLUTION, label_noise_configs
from src.results import collect_robustness, collect_runs, mcnemar, wilson_interval
from src.training import RESULTS_DIR, run_name, with_pollution, with_seed

OUT = RESULTS_DIR / "comparison"
FINALISTS = {**run_a.FINALISTS, **run_b.FINALISTS, **run_c.FINALISTS}  # {label: config}
COLORS = assign_colors(FINALISTS)  # one color per finalist, the same in every figure


def names(config):
    """Run names of a config for the 3 seeds."""
    return [run_name(with_seed(config, seed)) for seed in SEEDS]


def existing(runs):
    return [run for run in runs if (RESULTS_DIR / run).is_dir()]


def label_rows(table, mapping):
    """Keep the lines of table whose run is in mapping {run: label}, and add the label."""
    table = table[table["run"].isin(mapping)].copy()
    table["label"] = table["run"].map(mapping)
    return table


def clean_test_table(all_runs):
    """Part 1: finalists on the clean test set."""
    runs = label_rows(all_runs, {run: label for label, c in FINALISTS.items() for run in names(c)})
    runs = runs.dropna(subset=["test_accuracy"])
    if runs.empty:
        print("[part 1] no test result yet")
        return
    rows = []
    for label in FINALISTS:
        r = runs[runs["label"] == label]
        if r.empty:
            print(f"[part 1] no test result for {label}")
            continue
        # Interval on the errors of all the seeds together (3 x 1035 test predictions)
        low, high = wilson_interval(r["test_n_errors"].sum(), r["test_n_images"].sum())
        rows.append({
            "model": label,
            "n_seeds": len(r),
            "test_accuracy_%": f"{100 * r['test_accuracy'].mean():.2f} ± {100 * r['test_accuracy'].std():.2f}",
            "test_f1_macro": f"{r['test_f1_macro'].mean():.4f} ± {r['test_f1_macro'].std():.4f}",
            "test_errors_per_seed": f"{r['test_n_errors'].mean():.1f}",
            "accuracy_95%_interval": f"[{100 * low:.1f} ; {100 * high:.1f}]",
            "total_params": int(r["total_params"].iloc[0]),
            "trainable_params": int(r["trainable_params"].iloc[0]),
            "training_time_s": round(r["training_time_s"].mean()),
        })
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "1_clean_test.csv", index=False)
    print("\nPart 1 - clean test set (mean ± std over the seeds)\n", table.to_string(index=False))

    # Paired comparison on the same test images, seed by seed
    tests = []
    for (label_a, config_a), (label_b, config_b) in combinations(FINALISTS.items(), 2):
        for run_a_, run_b_ in zip(names(config_a), names(config_b)):
            has = lambda run: (RESULTS_DIR / run / "test_predictions.csv").is_file()
            if has(run_a_) and has(run_b_):  # same test images, in the same order
                tests.append({"model_a": label_a, "model_b": label_b, "seed": run_a_.split("seed")[-1],
                              **mcnemar(run_a_, run_b_)})
    if tests:
        tests = pd.DataFrame(tests)
        tests.to_csv(OUT / "1_mcnemar_by_seed.csv", index=False)
        pooled = (tests.groupby(["model_a", "model_b"], sort=False)[["only_a_correct", "only_b_correct"]]
                  .sum().reset_index())
        pooled["p_value"] = [binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
                             for a, b in zip(pooled["only_a_correct"], pooled["only_b_correct"])]
        pooled.to_csv(OUT / "1_mcnemar.csv", index=False)
        print("\nMcNemar test, seeds added (p < 0.05 = difference unlikely to be chance)\n",
              pooled.round(4).to_string(index=False))


def robustness_figures():
    """Part 2 (clean training, degraded test) and part 3 (trained with masked images)."""
    clean = {run: label for label, c in FINALISTS.items() for run in names(c)}
    masked = {run: label for label, c in FINALISTS.items()
              for run in names(with_pollution(c, **TRAIN_POLLUTION))}

    table = collect_robustness(existing(list(clean) + list(masked)))
    if table.empty:
        print("[parts 2-3] no robustness.csv yet")
        return
    plot_robustness(label_rows(table, clean), COLORS, OUT / "2_robustness.png",
                    "Accuracy on a degraded test set (trained on clean images, mean ± std over the seeds)")

    part3 = table[(table["method"] == "masque") & table["run"].isin(list(clean) + list(masked))].copy()
    part3["model"] = part3["run"].map({**clean, **masked})
    part3["trained_on"] = np.where(part3["run"].isin(list(masked)), "masked", "clean")
    with_masked = set(part3.loc[part3["trained_on"] == "masked", "model"])
    if with_masked:
        part3 = part3[part3["model"].isin(with_masked)]
        plot_mask_training(part3, COLORS, OUT / "3_train_x_test_mask.png",
                           "Does training with masked images help on a masked test set?")
    else:
        print("[part 3] no run trained with masked images yet")


def label_noise_figure(all_runs):
    """Part 4: test accuracy against the fraction of wrong labels in the train set."""
    mapping = {}
    for label, config in FINALISTS.items():
        for run in names(config) + [run_name(c) for c in label_noise_configs([config])]:
            mapping[run] = label
    runs = label_rows(all_runs, mapping).dropna(subset=["test_accuracy"])
    if runs["pollution_fraction"].gt(0).any():
        plot_pollution_curve(runs, COLORS, OUT / "4_label_noise.png",
                             "Test accuracy when part of the training labels are wrong")
    else:
        print("[part 4] no label-noise run yet")


def other_figures(all_runs):
    groups = {label: existing(names(c)) for label, c in FINALISTS.items()}
    groups = {label: runs for label, runs in groups.items() if runs}
    if groups:
        plot_learning_curves(groups, COLORS, OUT / "5_learning_curves.png")
    runs = label_rows(all_runs, {run: label for label, c in FINALISTS.items() for run in names(c)})
    matrices, class_names = {}, None
    for label in FINALISTS:
        folders = [RESULTS_DIR / run for run in runs.loc[runs["label"] == label, "run"]]
        outputs = [pd.read_json(f / "test_output.json", typ="series") for f in folders
                   if (f / "test_output.json").is_file()]
        if outputs:
            matrices[label] = np.sum([np.array(o["confusion_matrix"]) for o in outputs], axis=0)
            class_names = outputs[0].get("class_names", outputs[0].get("classes"))
    if matrices:
        plot_confusions(matrices, class_names, OUT / "6_confusion_matrices.png")


if __name__ == "__main__":
    all_runs = collect_runs("[ABC]_*")
    clean_test_table(all_runs)
    robustness_figures()
    label_noise_figure(all_runs)
    other_figures(all_runs)
