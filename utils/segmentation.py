from pathlib import Path
from typing import Callable, Iterator
import numpy as np
from skimage import io, color
from skimage.transform import resize
import matplotlib.pyplot as plt


# Longest side (in pixels) every image is shrunk to before segmenting. The persistence code is pure
# Python, so keeping images small keeps run times reasonable
DEFAULT_MAX_SIDE = 128


def normalize_to_unit_range(image: np.ndarray) -> np.ndarray:
    # Shifts and scales the image so the darkest pixel is 0 and the brightest is 1. The 1e-12 avoids
    # dividing by zero on a perfectly flat image
    return (image - image.min()) / (np.ptp(image) + 1e-12)


def prepare_grayscale(image: np.ndarray, max_side: int = DEFAULT_MAX_SIDE) -> np.ndarray:
    # Drops the alpha channel if there is one (PNG uploads are often RGBA)
    if image.ndim == 3 and image.shape[2] == 4:
        image = color.rgba2rgb(image)

    # Converts to grayscale
    gray = color.rgb2gray(image) if image.ndim == 3 else image.astype(np.float64)
    gray = normalize_to_unit_range(gray)

    # Shrinks the image so its longest side is max_side, keeping the aspect ratio so shapes in the
    # image are not stretched. Images that are already small enough are left alone
    height, width = gray.shape
    scale = max_side / max(height, width)
    if scale < 1.0:
        new_shape = (max(1, round(height * scale)), max(1, round(width * scale)))
        gray = resize(
            gray,
            output_shape=new_shape,
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float64)

    # Resizing can shift the range slightly, so normalize to (0, 1) again
    return normalize_to_unit_range(gray)


def load_normalized_grayscale(image_path: Path, max_side: int = DEFAULT_MAX_SIDE) -> np.ndarray:
    # Reads the image from disk and runs the same preprocessing as the web app
    raw = io.imread(image_path)
    return prepare_grayscale(raw, max_side=max_side)


def cardinal_neighbors(row: int, col: int, height: int, width: int) -> Iterator[tuple[int, int]]:
    # Yields the up / down / left / right neighbors of (row, col) that lie inside the image.
    # Everything in this project uses this same 4-connectivity, so it lives in one place
    for n_row, n_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
        if 0 <= n_row < height and 0 <= n_col < width:
            yield n_row, n_col


def colorize_labels(
    labels: np.ndarray,
    cmap_name: str = "tab20",
    zero_as_black: bool = False,
) -> np.ndarray:
    # Lists every distinct region label in the image
    unique_ids = np.unique(labels)

    # Maps arbitrary label values to consecutive indices 0, 1, 2, ... so each one can pick a color
    mapped = np.searchsorted(unique_ids, labels)
    n_labels = max(len(unique_ids), 1)

    # Samples one color per label from the colormap
    cmap = plt.get_cmap(cmap_name, n_labels)
    colors = (cmap(np.linspace(0.0, 1.0, n_labels))[:, :3] * 255).astype(np.uint8)

    # Shuffles the colors (with a fixed seed) so neighboring labels don't get near-identical colors
    rng = np.random.default_rng(seed=42)
    perm = rng.permutation(n_labels)
    colors = colors[perm]

    rgb = colors[mapped]

    # Label 0 means "unlabeled". Optionally paint it black so it stands out
    if zero_as_black and 0 in unique_ids:
        rgb[labels == 0] = (0, 0, 0)

    return rgb


def save_viewable_segmentation(
    seg_path: Path,
    cmap_name: str = "tab20",
    zero_as_black: bool = True,
) -> Path:
    # Reads the raw label image and saves a colored copy next to it
    labels = io.imread(seg_path)
    rgb = colorize_labels(labels, cmap_name=cmap_name, zero_as_black=zero_as_black)

    out_path = seg_path.with_name(f"{seg_path.stem}_viewable.png")
    io.imsave(out_path, rgb, check_contrast=False)
    return out_path


def process_dataset(
    input_dir: str,
    output_dir: str,
    segment_function: Callable[[Path, float], np.ndarray],
    segment_parameter: float,  # min_persistence, min_depth, or n_classes, depending on the method
    output_suffix: str,
) -> None:
    # Runs segment_function on every image in input_dir, saving the raw labels and a viewable copy
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    for image_path in sorted(Path(input_dir).iterdir()):
        if image_path.suffix.lower() not in extensions: continue

        print(f"--- {image_path.name} ---")
        segments = segment_function(image_path, segment_parameter)

        raw_output_path = out_path / f"{image_path.stem}{output_suffix}.png"
        io.imsave(
            raw_output_path,
            segments.astype(np.uint16),
            check_contrast=False,
        )
        save_viewable_segmentation(raw_output_path)
