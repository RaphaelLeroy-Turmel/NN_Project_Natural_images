"""Common metrics and common output format, shared by the three tracks.

Format of <split>_output.json (split = "valid" or "test"):
    loss, accuracy, f1_macro, n_errors, n_images, class_names, confusion_matrix
Format of <split>_predictions.csv: one line per image, columns index, y_true, y_pred.
The confusion matrix has the true classes in rows and the predictions in columns,
with the classes in alphabetical order (order of data_load.load_images).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def evaluate(model, X, y, class_names, batch_size=32):
    """Metrics of a trained model on one split. Returns (metrics, y_pred)."""
    y = np.asarray(y)
    probs = model.predict(X, batch_size=batch_size, verbose=0)  # one probability per class
    y_pred = probs.argmax(axis=1)                                # most probable class
    labels = np.arange(len(class_names))
    # Probability given to the true class, clipped because log(0) = -inf
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
    metrics = {
        "loss": float(-np.log(p_true).mean()),  # cross-entropy, same as the training loss
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_errors": int((y_pred != y).sum()),
        "n_images": int(len(y)),
        "class_names": list(class_names),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
    }
    return metrics, y_pred


def save_outputs(folder, split, metrics, y_true, y_pred):
    """Write <split>_output.json and <split>_predictions.csv in folder."""
    folder = Path(folder)
    with (folder / f"{split}_output.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    pd.DataFrame({"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}).to_csv(
        folder / f"{split}_predictions.csv", index_label="index"
    )


def read_output(folder, split):
    """Read <split>_output.json, old formats included. Returns None if it does not exist.

    Old runs: the class list was called "classes" (track C), and "loss" or "n_errors"
    may be missing (tracks A and B). They are normalized here.
    """
    path = Path(folder) / f"{split}_output.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if "class_names" not in data and "classes" in data:
        data["class_names"] = data["classes"]
    matrix = np.array(data["confusion_matrix"])
    data.setdefault("n_images", int(matrix.sum()))
    data.setdefault("n_errors", int(matrix.sum() - np.trace(matrix)))
    data.setdefault("loss", float("nan"))
    return data


def save_results(run_name, model, history, y_test, scores, class_names, config):
    """Old common format (first version of the shared base). Kept for the old scripts."""
    folder = Path("results") / run_name
    folder.mkdir(parents=True, exist_ok=True)

    predictions = np.argmax(scores, axis=1)
    labels = list(range(len(class_names)))
    results = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(
            y_test, predictions, labels=labels, average="macro", zero_division=0
        )),
        "class_names": list(class_names),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
    }

    with (folder / "test_output.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    pd.DataFrame({"loss": history.history["loss"]}).to_csv(
        folder / "train_loss.csv", index=False
    )
    pd.DataFrame({"loss": history.history["val_loss"]}).to_csv(
        folder / "valid_loss.csv", index=False
    )

    with (folder / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    model.save_weights(str(folder / "model.weights.h5"))
    return results
