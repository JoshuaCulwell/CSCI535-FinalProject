"""Loading images, and turning segmentation results into colored images (files or arrays)."""
from pathlib import Path

import matplotlib
import numpy as np
from skimage import color, io, util
from skimage.transform import resize

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def normalize_to_unit_range(image: np.ndarray) -> np.ndarray:
    # Darkest pixel becomes 0 and brightest becomes 1, so persistence thresholds mean the same
    # thing on every image. The 1e-12 avoids dividing by zero on a flat image
    return (image - image.min()) / (np.ptp(image) + 1e-12)


def prepare_gray(image: np.ndarray, max_side: int | None = None, invert: bool = False) -> np.ndarray:
    # Drops the alpha channel if there is one, then converts color to grayscale
    if image.ndim == 3 and image.shape[2] == 4:
        image = color.rgba2rgb(image)
    gray = color.rgb2gray(image) if image.ndim == 3 else util.img_as_float(image)

    # Optional downscale so the longest side is max_side, keeping the aspect ratio
    if max_side is not None and max(gray.shape) > max_side:
        scale = max_side / max(gray.shape)
        new_shape = tuple(max(1, round(s * scale)) for s in gray.shape)
        gray = resize(gray, new_shape, anti_aliasing=True, preserve_range=True)

    gray = normalize_to_unit_range(gray.astype(np.float64))

    # Watershed floods from dark minima. For bright objects on a dark background (e.g. nuclei),
    # invert so the objects become basins
    return 1.0 - gray if invert else gray


def load_gray(path: Path, max_side: int | None = None, invert: bool = False) -> np.ndarray:
    return prepare_gray(io.imread(path), max_side=max_side, invert=invert)


def region_rgb(labels: np.ndarray) -> np.ndarray:
    # Fills each region with its own random color. Watershed can produce thousands of regions, so
    # a fixed colormap would give neighboring labels (which are often neighboring regions) nearly
    # the same color. Random colors make neighbors almost always look different. The fixed seed
    # keeps colors the same between runs. Colors stay above 40 so no region is near-black
    colors = np.random.default_rng(0).integers(40, 256, size=(labels.max() + 1, 3), dtype=np.uint8)
    return colors[labels]


def class_rgb(class_map: np.ndarray, n_classes: int) -> np.ndarray:
    # One fixed viridis color per Otsu class, from dark (class 0) to bright (class n - 1)
    cmap = matplotlib.colormaps["viridis"].resampled(n_classes)
    return util.img_as_ubyte(cmap(class_map)[..., :3])


def _save(path: Path, image: np.ndarray) -> None:
    io.imsave(path, image, check_contrast=False)


def save_gray(path: Path, gray: np.ndarray) -> None:
    _save(path, util.img_as_ubyte(color.gray2rgb(gray)))


def save_watershed_preview(path: Path, labels: np.ndarray) -> None:
    _save(path, region_rgb(labels))


def save_class_preview(path: Path, class_map: np.ndarray, n_classes: int) -> None:
    _save(path, class_rgb(class_map, n_classes))
