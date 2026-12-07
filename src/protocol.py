"""Steps of the common experimental protocol, the same for the three tracks.

Each launcher (run_a.py, run_b.py, run_c.py) only defines its configs and calls main().

    python run_c.py tune         1. tuning grid, first seed, validation only (test NOT read)
    python run_c.py summary      2. validation results, mean ± std over the seeds
    python run_c.py seeds        3. shortlist replayed with the 3 seeds (test NOT read)
    python run_c.py test         4. finalists measured on the clean test set (once)
    python run_c.py robustness   5. finalists evaluated on the degraded test set (no training)
    python run_c.py trainpollution  6. finalists retrained on a polluted train, tested clean + degraded
    python run_c.py labels       7. finalists retrained with wrong labels, tested clean
    python run_c.py final        steps 4 to 7 one after the other

If the process crashes, launch the same command again: finished runs are skipped.
"""
import sys

import pandas as pd

from src.results import collect_runs, summarize
from src.runner import run_all
from src.training import with_label_noise, with_pollution, with_seed

SEEDS = (42, 43, 44)

# Part 3 of the pollution protocol: half of the train images get a black square hiding
# 25 % of the image, at a random place (always the same places for a given seed).
TRAIN_POLLUTION = {"method": "masque", "fraction": 0.5, "level": 0.25, "position": "random"}

# Part 4: fraction of the train labels replaced by a wrong class.
LABEL_NOISE_FRACTIONS = (0.1, 0.3, 0.5, 0.7)


def all_seeds(configs):
    return [with_seed(config, seed) for config in configs for seed in SEEDS]


def polluted_train_configs(finalists):
    return all_seeds([with_pollution(config, **TRAIN_POLLUTION) for config in finalists])


def label_noise_configs(finalists):
    return all_seeds([with_label_noise(config, f) for config in finalists for f in LABEL_NOISE_FRACTIONS])


def main(track, tuning_grid, shortlist, finalists, argv=None):
    """Run one step of the protocol. finalists: {label: config} (one finalist per category)."""
    argv = sys.argv if argv is None else argv
    step = argv[1] if len(argv) > 1 else ""
    finalist_configs = list(finalists.values())

    def require(configs, what):
        if not configs:
            sys.exit(f"{what} is empty: fill it in the launcher first (see the protocol).")

    if step == "tune":
        require(tuning_grid, "TUNING_GRID")
        run_all([with_seed(config, SEEDS[0]) for config in tuning_grid])

    elif step == "summary":
        runs = collect_runs(f"{track}_*")
        runs = runs[runs["pollution_method"].isna()]  # clean runs only
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 20)
        print(summarize(runs).sort_values("val_loss_mean"))

    elif step == "seeds":
        require(shortlist, "SHORTLIST")
        run_all(all_seeds(shortlist))

    elif step in ("test", "robustness", "trainpollution", "labels", "final"):
        require(finalist_configs, "FINALISTS")
        print("The test set is read here, only for the finalists.")
        if step in ("test", "final"):
            run_all(all_seeds(finalist_configs), evaluate_test=True)
        if step in ("robustness", "final"):
            run_all(all_seeds(finalist_configs), evaluate_test=True, robustness=True)
        if step in ("trainpollution", "final"):
            run_all(polluted_train_configs(finalist_configs), evaluate_test=True, robustness=True)
        if step in ("labels", "final"):
            run_all(label_noise_configs(finalist_configs), evaluate_test=True)

    else:
        sys.exit(__doc__)
