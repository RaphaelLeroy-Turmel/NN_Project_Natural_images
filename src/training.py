"""Common training pipeline for the three tracks: naming, pollution, training, saving, reloading.

A run is described by a config dict. The common keys are:
    track, model_tag, seed, batch_size, patience, resize,
    pollution_method, pollution_fraction, pollution_level, pollution_position
Each track adds its own keys (learning rate, dropout, unfrozen layers...) with its
make_config function, and tells how to build its model with build_for_run
(see src/a_model.py, src/b_model.py, src/c_model.py).

Protocol: the test set is NOT read while tuning. It is read only for the finalists,
with evaluate_test=True or evaluate_on_test.
"""
import gc
import importlib
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data_load import load_images
from src.degradation import pollute_labels, pollute_train, resolve_level
from src.evaluation import evaluate, read_output, save_outputs

RESULTS_DIR = Path("results")
DEFAULT_PATIENCE = 3  # value of the common protocol, not written in the run names
WEIGHT_FILES = ("weights.weights.h5", "model.weights.h5")  # new name first, then old name of track A

# Module of each track. Each module defines build_for_run(config, n_classes, pretrained).
TRACK_MODULES = {"A": "src.a_model", "B": "src.b_model", "C": "src.c_model"}

# Keys compared when a finished run is asked again: same name must mean same training.
# A key missing from an old config.yaml is not compared.
COMPARED_KEYS = (
    "learning_rate", "lr_head", "lr_finetune", "epochs_head", "epochs_finetune", "max_epochs",
    "unfreeze_last_n_layers", "augmentation", "dropout_rate", "batch_size", "patience",
    "resize", "seed", "pollution_method", "pollution_fraction", "pollution_level",
    "pollution_position",
)


# ---------------------------------------------------------------- configs and names

def base_config(track, model_tag, batch_size=32, patience=DEFAULT_PATIENCE, resize="direct"):
    """Common part of every config. The seed is added later with with_seed."""
    return {
        "track": track,
        "model_tag": model_tag,
        "batch_size": batch_size,
        "patience": patience,
        "resize": resize,
        "pollution_method": None,
        "pollution_fraction": 0.0,
        "pollution_level": None,
        "pollution_position": None,
    }


def with_seed(config, seed):
    return {**config, "seed": seed}


def with_pollution(config, method, fraction, level=None, position="center"):
    """Same config, with a fraction of the TRAIN images degraded by method at level."""
    return {
        **config,
        "pollution_method": method,
        "pollution_fraction": fraction,
        "pollution_level": resolve_level(method, level),  # the level is always written
        "pollution_position": position if method == "masque" else None,
    }


def with_label_noise(config, fraction):
    """Same config, with a fraction of the TRAIN labels replaced by a wrong class."""
    return {**config, "pollution_method": "labels", "pollution_fraction": fraction,
            "pollution_level": None, "pollution_position": None}


def pollution_tag(config):
    """Part of the run name that describes the pollution, e.g. clean, masque25r_frac50, labels30."""
    method = config.get("pollution_method")
    percent = int(round(100 * config.get("pollution_fraction", 0.0)))
    if not method or percent == 0:
        return "clean"
    if method == "labels":
        return f"labels{percent}"
    level = config["pollution_level"]
    if method == "masque":
        level_tag = f"masque{int(round(100 * level))}"           # % of the image area
        if config.get("pollution_position") == "random":
            level_tag += "r"
    elif method == "flou":
        level_tag = f"flou{level:g}"                              # radius in px
    else:
        level_tag = f"pix{level}"                                 # intermediate size in px
    return f"{level_tag}_frac{percent}"


def run_name(config):
    """Deterministic folder name: everything that changes the training is in the name.

    <track>_<model_tag>[_pat<patience>]_<pollution>_seed<seed>
    The patience only appears when it differs from the protocol value (3), so the
    names of the old runs stay valid.
    """
    parts = [config["track"], config["model_tag"]]
    if config.get("patience", DEFAULT_PATIENCE) != DEFAULT_PATIENCE:
        parts.append(f"pat{config['patience']}")
    parts += [pollution_tag(config), f"seed{config['seed']}"]
    return "_".join(parts)


def run_dir(name_or_config):
    name = name_or_config if isinstance(name_or_config, str) else run_name(name_or_config)
    return RESULTS_DIR / name


def is_done(config):
    """A run is finished when its final folder exists (renamed from .partial at the very end)."""
    return run_dir(config).is_dir()


def has_test(config):
    folder = run_dir(config)
    return (folder / "test_output.json").is_file() and (folder / "test_predictions.csv").is_file()


# ---------------------------------------------------------------- data and models

@lru_cache(maxsize=None)
def load_split(split, resize="direct"):
    """load_images with a cache: each split is read from the disk once per process."""
    return load_images(split, with_padding=(resize == "padding"))


def track_module(track):
    return importlib.import_module(TRACK_MODULES[track])


def read_config(name):
    return yaml.safe_load((run_dir(name) / "config.yaml").read_text(encoding="utf-8"))


def load_trained_model(name):
    """Rebuild the model of a finished run and load its weights. Returns (model, config).

    Works with the old runs too: the track is read from the config, or from the name.
    """
    config = read_config(name)
    track = config.get("track") or name.split("_")[0]
    _, _, class_names = load_split("validation", config.get("resize", "direct"))
    # pretrained=False: no ImageNet download, the weights come from the file
    model, _ = track_module(track).build_for_run(config, len(class_names), pretrained=False)
    weights = next((run_dir(name) / f for f in WEIGHT_FILES if (run_dir(name) / f).is_file()), None)
    if weights is None:
        raise FileNotFoundError(f"No weights in {run_dir(name)} (looked for {WEIGHT_FILES})")
    model.load_weights(str(weights))
    return model, config


def free_memory():
    from tensorflow import keras

    keras.backend.clear_session()
    gc.collect()


def evaluate_on_test(name):
    """Evaluate a finished run on the test set, once. Returns the test metrics.

    If test_output.json and test_predictions.csv already exist, they are read, not recomputed.
    """
    folder = run_dir(name)
    if (folder / "test_output.json").is_file() and (folder / "test_predictions.csv").is_file():
        return read_output(folder, "test")
    model, config = load_trained_model(name)
    X_test, y_test, class_names = load_split("test", config.get("resize", "direct"))
    metrics, y_pred = evaluate(model, X_test, y_test, class_names, config.get("batch_size", 32))
    save_outputs(folder, "test", metrics, y_test, y_pred)
    free_memory()
    return metrics


# ---------------------------------------------------------------- training

def _check_same_config(final_dir, config):
    saved = yaml.safe_load((final_dir / "config.yaml").read_text(encoding="utf-8"))
    differences = {
        k: (saved[k], config.get(k)) for k in COMPARED_KEYS
        if k in saved and k in config and saved[k] != config[k]
    }
    if differences:
        raise ValueError(
            f"{final_dir.name} already exists with another config (saved, requested): "
            f"{differences}. Change model_tag to give this variant its own folder."
        )


def run_experiment(config, evaluate_test=False):
    """Train one model and save everything in results/<run name>/. Returns the run name.

    The training images are raw uint8 pixels: the normalization is inside each model.
    A finished run is never redone, so a launcher can be restarted after a crash.
    """
    from tensorflow import keras

    name = run_name(config)
    final_dir = RESULTS_DIR / name

    # 1 - A finished run is never redone
    if final_dir.is_dir():
        _check_same_config(final_dir, config)
        print(f"[skip] {name} is already done")
        if evaluate_test:
            evaluate_on_test(name)
        return name

    # 2 - Everything is written in <name>.partial, renamed only when the run is complete
    partial_dir = RESULTS_DIR / f"{name}.partial"
    if partial_dir.exists():
        shutil.rmtree(partial_dir)  # leftover of a crashed run
    partial_dir.mkdir(parents=True)
    print("Results folder:", final_dir)

    resize = config.get("resize", "direct")
    X_train, y_train, class_names = load_split("train", resize)
    X_valid, y_valid, _ = load_split("validation", resize)
    seed = config["seed"]
    keras.utils.set_random_seed(seed)

    # 3 - Pollution of the TRAIN set only (raw pixels). The pollution seed is the run seed.
    method, fraction = config.get("pollution_method"), config.get("pollution_fraction", 0.0)
    if method == "labels" and fraction > 0:
        y_train = pollute_labels(y_train, fraction, len(class_names), seed)
    elif method and fraction > 0:
        X_train = pollute_train(X_train, method, fraction, seed,
                                config["pollution_level"], config["pollution_position"])
    n_polluted = int(round(fraction * len(X_train))) if method else 0

    # 4 - Model and training, stage by stage (one stage for A and B, two for C)
    model, stages = track_module(config["track"]).build_for_run(
        config, len(class_names), pretrained=True
    )
    histories = []
    start = time.perf_counter()
    for stage in stages:
        if stage.get("prepare"):
            stage["prepare"]()  # e.g. unfreeze layers; compile is mandatory after it
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=stage["lr"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config["patience"], restore_best_weights=True
        )
        history = model.fit(
            X_train, y_train, validation_data=(X_valid, y_valid),
            epochs=stage["epochs"], batch_size=config["batch_size"],
            callbacks=[early_stop], verbose=2,
        )
        histories.append(history.history)
    training_time = time.perf_counter() - start

    # 5 - Validation outputs (used to choose the finalists), test only if asked
    metrics, y_pred = evaluate(model, X_valid, y_valid, class_names, config["batch_size"])
    save_outputs(partial_dir, "valid", metrics, y_valid, y_pred)
    if evaluate_test:
        X_test, y_test, _ = load_split("test", resize)
        metrics, y_pred = evaluate(model, X_test, y_test, class_names, config["batch_size"])
        save_outputs(partial_dir, "test", metrics, y_test, y_pred)

    # 6 - Weights, learning curves (stages one after the other), config.yaml last
    model.save_weights(str(partial_dir / WEIGHT_FILES[0]))

    def merge(key):
        return [v for h in histories for v in h[key]]

    stage_of_epoch = [i + 1 for i, h in enumerate(histories) for _ in h["loss"]]
    n_epochs = len(stage_of_epoch)
    for file_name, prefix in (("train_loss.csv", ""), ("valid_loss.csv", "val_")):
        pd.DataFrame({
            "epoch": range(1, n_epochs + 1), "stage": stage_of_epoch,
            "loss": merge(f"{prefix}loss"), "accuracy": merge(f"{prefix}accuracy"),
        }).to_csv(partial_dir / file_name, index=False)

    full_config = {
        **config,
        "run_name": name,
        "pretrained": getattr(track_module(config["track"]), "PRETRAINED", False),
        "optimizer": "Adam",
        "polluted_images": n_polluted,
        "total_params": int(model.count_params()),
        "trainable_params": int(sum(np.prod(tuple(w.shape)) for w in model.trainable_weights)),
        "epochs_run": n_epochs,
        "training_time_s": round(training_time, 1),
    }
    with (partial_dir / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(full_config, file, sort_keys=False, allow_unicode=True)

    # 7 - The run is complete: the folder takes its final name
    partial_dir.rename(final_dir)
    free_memory()
    return name
