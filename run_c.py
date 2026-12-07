"""Track C launcher (fine-tuning of MobileNetV2). Steps: see src/protocol.py.

    python run_c.py tune | summary | seeds | test | robustness | trainpollution | labels | final
"""
from src.c_model import make_config
from src.protocol import main

# Step 1: variants tuned on the validation set (8 configs).
# 0 unfrozen layers = frozen backbone (about 10 layers = 1 block of MobileNetV2).
TUNING_GRID = (
    [make_config(0, lr_head=lr) for lr in (1e-3, 1e-4)]
    + [make_config(n, lr_finetune=lr) for n in (10, 30, 60) for lr in (1e-4, 1e-5)]
)

# Step 3: the best variants after `summary` (chosen on the validation loss)
SHORTLIST = [
    make_config(0, lr_head=1e-3),        # frozen
    make_config(30, lr_finetune=1e-4),   # fine-tuning: best validation loss
    make_config(10, lr_finetune=1e-4),   # fine-tuning: simpler
]

# Step 4: one finalist per category (results/finalistes_C.md), chosen before reading the test
FINALISTS = {
    "C frozen": make_config(0, lr_head=1e-3),
    "C fine-tuning 30 layers": make_config(30, lr_finetune=1e-4),
}

if __name__ == "__main__":
    main("C", TUNING_GRID, SHORTLIST, FINALISTS)
