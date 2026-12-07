"""Robustness of a trained model: accuracy on the TEST set degraded at several levels.

Nothing is retrained: the model of a finished run is reloaded and evaluated on the same
test images, degraded with src/degradation.py. Every track uses this module, so all the
models are evaluated on exactly the same degraded images.

Result: results/<run name>/robustness.csv, one line per (method, level).
"""
import pandas as pd

from src.degradation import degrade_images
from src.evaluation import evaluate
from src.training import free_memory, load_split, load_trained_model, run_dir

# Levels of the common protocol. The first level of each method is the clean test set.
ROBUSTNESS_LEVELS = {
    "masque": (0.0, 0.10, 0.25, 0.40),   # part of the image hidden (centered square: 0, 40, 64, 81 px)
    "flou": (0, 1, 2, 3),                # radius of the gaussian blur (px)
    "pixelisation": (128, 64, 32, 16),   # intermediate size (128 = no change)
}


def is_clean_level(method, level, image_size):
    return (method == "pixelisation" and level >= image_size) or (method != "pixelisation" and level == 0)


def evaluate_robustness(name, levels=ROBUSTNESS_LEVELS, force=False):
    """Evaluate the run `name` on the degraded test set. Returns a DataFrame.

    The masks are centered: the objects of the dataset are mostly in the center,
    so this is the hardest and the most reproducible position.
    """
    out = run_dir(name) / "robustness.csv"
    if out.is_file() and not force:
        return pd.read_csv(out)

    model, config = load_trained_model(name)
    X_test, y_test, class_names = load_split("test", config.get("resize", "direct"))
    batch_size = config.get("batch_size", 32)
    clean_metrics, _ = evaluate(model, X_test, y_test, class_names, batch_size)

    rows = []
    for method, method_levels in levels.items():
        for level in method_levels:
            if is_clean_level(method, level, X_test.shape[1]):
                metrics = clean_metrics
            else:
                X_degraded = degrade_images(X_test, method, level, position="center")
                metrics, _ = evaluate(model, X_degraded, y_test, class_names, batch_size)
                del X_degraded
            rows.append({
                "run": name, "method": method, "level": level,
                "accuracy": metrics["accuracy"], "f1_macro": metrics["f1_macro"],
                "loss": metrics["loss"], "n_errors": metrics["n_errors"],
            })
            print(f"{name} | {method:12} {level:>6} | accuracy {metrics['accuracy']:.2%}")

    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    free_memory()
    return table
