"""Track A launcher (CNN from scratch). Steps: see src/protocol.py.

    python run_a.py tune | summary | seeds | test | robustness | trainpollution | labels | final

The patience is 10 (and not 3 like B and C): with 3, the runs stopped at epoch 7 to 9
out of 40, because the validation loss of a network trained from scratch is noisy at the
start. The patience appears in the run names (_pat10_), so the old runs are not reused.
"""
from src.a_model import make_config
from src.protocol import main

# Step 1: with / without data augmentation, two learning rates
TUNING_GRID = [make_config(augment, learning_rate=lr) for augment in (False, True) for lr in (1e-3, 3e-4)]

# Step 3: fill after `summary`
SHORTLIST = [make_config(False, learning_rate=3e-4), make_config(True, learning_rate=3e-4)]

# Step 4: one finalist per category, chosen on the validation loss before reading the test
FINALISTS = {
    "A no augmentation": make_config(False, learning_rate=3e-4),
    "A augmentation": make_config(True, learning_rate=3e-4),
}

if __name__ == "__main__":
    main("A", TUNING_GRID, SHORTLIST, FINALISTS)
