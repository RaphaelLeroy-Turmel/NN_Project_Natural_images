"""Track B: transfer learning by feature extraction (MobileNetV2 frozen + new head)."""
from tensorflow import keras
from tensorflow.keras import layers

from src.data_load import IMAGE_SIZE  # récupère la taille normée (128)

PRETRAINED = True


def build_model_b(weights="imagenet", num_classes=8):
    backbone = keras.applications.MobileNetV2(  # Création du MobileNetV2
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        weights=weights,
        include_top=False,  # Retire tete de classification imagenet pour pouvoir ajouter la notre
    )

    backbone.trainable = False  # Gel des params de MobileNetV2

    model = keras.Sequential([
        layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        layers.Rescaling(1 / 127.5, offset=-1),  # standardisation [0,255] -> [-1,1]
        backbone,  # params gelés mobilenetV2
        layers.GlobalAveragePooling2D(),
        # softmax transforme les scores en valeurs de proba dont la somme fait 1
        layers.Dense(num_classes, activation="softmax"),
    ])

    return model


# ---------------------------------------------------------------- common pipeline (src/training.py)

def make_config(resize="padding", learning_rate=1e-3, max_epochs=15, patience=3):
    """Config of one track B run (without the seed). Same names as the old runs of track B."""
    from src.training import base_config

    return {
        **base_config("B", f"mobilenetv2_frozen_{resize}", patience=patience, resize=resize),
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
    }


def build_for_run(config, n_classes, pretrained=True):
    """Model and training stages of a run. pretrained=False: no download (weights loaded later)."""
    model = build_model_b(weights="imagenet" if pretrained else None, num_classes=n_classes)
    stages = [{"lr": config.get("learning_rate", 1e-3), "epochs": config.get("max_epochs", 15)}]
    return model, stages
