"""Track B launcher (MobileNetV2 frozen, feature extraction). Steps: see src/protocol.py.

    python run_b.py tune | summary | seeds | test | robustness | trainpollution | labels | final
"""
from src.b_model import make_config
from src.protocol import main

# Step 1: the two ways to resize the images to 128 x 128
TUNING_GRID = [make_config("direct"), make_config("padding")]

# Step 3: both variants are replayed with the 3 seeds
SHORTLIST = [make_config("direct"), make_config("padding")]

# Step 4: the finalist chosen on the validation loss (results/finalistes_B.md) is "padding".
# "direct" is kept too for the final comparison: tracks A and C resize directly, so the
# three tracks can be compared on exactly the same images.
FINALISTS = {
    "B frozen (padding)": make_config("padding"),
    "B frozen (direct)": make_config("direct"),
}

if __name__ == "__main__":
    main("B", TUNING_GRID, SHORTLIST, FINALISTS)
