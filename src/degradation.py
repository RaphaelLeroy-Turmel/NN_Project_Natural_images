"""Image and label degradation, shared by the three tracks.

Every track imports these functions, so the same pollution is applied in every
experiment. All image functions work on raw uint8 pixels (0-255): degrade BEFORE
any normalization.

Levels (one number per method):
    "flou"         : radius of the gaussian blur, in pixels (0 = no blur)
    "pixelisation" : intermediate size in pixels (64 = 128 -> 64 -> 128; 128 = no change)
    "masque"       : fraction of the image area hidden by a black square (0.25 = 25 %)
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

METHODS = ("flou", "pixelisation", "masque")

# Default levels = the values used before the levels became a parameter.
# With these defaults, the old runs are reproduced exactly.
DEFAULT_LEVELS = {
    "flou": 1,                       # radius of 1 px
    "pixelisation": 64,              # 128 -> 64 -> 128
    "masque": (40 / 128) ** 2,       # square of 40 px on 128 px, about 9.8 % of the image
}


def resolve_level(method, level=None):
    """Level actually used: the given one, or the default level of the method."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}. Choose among {METHODS}.")
    return DEFAULT_LEVELS[method] if level is None else level


def mask_side(area_fraction, image_size):
    """Side in pixels of a square that hides area_fraction of a square image."""
    return int(round(image_size * np.sqrt(area_fraction)))


def degrade_images(images, method, level=None, position="center", seed=0):
    """Degrade every image of a (N, H, W, 3) uint8 array. Returns a new array.

    position is only used by "masque": "center" (same place for every image) or
    "random" (a different place per image, drawn with `seed`, so it is reproducible).
    """
    assert images.dtype == np.uint8, f"degrade_images needs uint8 images, got {images.dtype}"
    level = resolve_level(method, level)
    if position not in ("center", "random"):
        raise ValueError(f"Unknown position: {position}")
    rng = np.random.default_rng(seed)  # only used for random mask positions
    degraded = np.empty_like(images)

    for i, pixels in enumerate(images):
        image = Image.fromarray(pixels)
        width, height = image.size

        if method == "flou":
            if level > 0:
                image = image.filter(ImageFilter.GaussianBlur(radius=level))

        elif method == "pixelisation":
            if level < width:
                image = image.resize((level, level), Image.Resampling.BILINEAR)  # shrink
                image = image.resize((width, height), Image.Resampling.NEAREST)  # enlarge back

        elif method == "masque":
            side = mask_side(level, width)
            if side > 0:
                if position == "center":
                    left, top = (width - side) // 2, (height - side) // 2
                else:
                    left = int(rng.integers(0, width - side + 1))
                    top = int(rng.integers(0, height - side + 1))
                ImageDraw.Draw(image).rectangle(
                    (left, top, left + side - 1, top + side - 1), fill="black"
                )

        degraded[i] = np.array(image)

    return degraded


def _polluted_indices(n_images, fraction, seed):
    """Indices of the polluted images: the start of ONE random permutation.

    With the same seed, the images polluted at 10 % are also polluted at 30 %
    (nested subsets), so a pollution curve is not disturbed by a new draw at each level.
    """
    n_polluted = int(round(fraction * n_images))
    rng = np.random.default_rng(seed)
    return rng.permutation(n_images)[:n_polluted], rng


def pollute_train(X, method, fraction, seed, level=None, position="center"):
    """Degrade a random fraction of the images (TRAIN set only). Returns a new array."""
    assert X.dtype == np.uint8, f"pollute_train needs uint8 images, got {X.dtype}"
    X_out = X.copy()
    idx, _ = _polluted_indices(len(X), fraction, seed)
    if len(idx) > 0:
        # Mask positions use another seed than the permutation, and are drawn in the
        # permutation order: nested subsets also keep the same mask positions.
        X_out[idx] = degrade_images(X[idx], method, level, position, seed=seed + 1)
    return X_out


def pollute_labels(y, fraction, n_classes, seed):
    """Replace the label of a random fraction of the images by ANOTHER class (TRAIN only).

    The wrong class is drawn uniformly among the n_classes - 1 other classes.
    Subsets are nested like in pollute_train: with the same seed, a label changed at
    10 % is changed to the same wrong class at 30 %.
    """
    y = np.asarray(y)
    y_out = y.copy()
    idx, rng = _polluted_indices(len(y), fraction, seed)
    # One offset per image, drawn for all images: the first k stay the same for every fraction
    offsets = rng.integers(1, n_classes, size=len(y))
    y_out[idx] = (y[idx] + offsets[: len(idx)]) % n_classes
    return y_out
