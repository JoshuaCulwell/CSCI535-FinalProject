"""
Baseline: the classic marker-controlled watershed, built entirely from scikit-image.

This is the "textbook" image-processing version of what watershed_segmentation.py does by hand:
  1. Flood the GRADIENT MAGNITUDE of the image (not the raw intensity), so region boundaries land
     on edges in the image.
  2. Pick markers with the h-minima transform: keep only the minima of the gradient that are at
     least h deep. A minimum's depth is its "dynamic", which is the same thing as its H0
     persistence, so h plays the same role as min_persistence in our H0 code.
  3. Let skimage.segmentation.watershed flood from those markers.
"""
from pathlib import Path
import numpy as np
from skimage import filters, measure, morphology, segmentation

from utils.segmentation import (
    colorize_labels,
    load_normalized_grayscale,
    normalize_to_unit_range,
    prepare_grayscale,
    process_dataset as process_dataset_with,
)


def compute_gradient(gray: np.ndarray) -> np.ndarray:
    # Sobel filter estimates how fast the intensity changes at each pixel. Edges in the image become
    # ridges in the gradient, and flat regions become basins
    gradient = filters.sobel(gray)

    # Rescales to (0, 1) so the h parameter means the same thing for every image
    return normalize_to_unit_range(gradient)


def build_markers_from_h_minima(gradient: np.ndarray, min_depth: float) -> np.ndarray:
    # h_minima returns a binary mask of the regional minima that are at least min_depth deep.
    # Shallower minima (noise) are filled in and disappear
    minima_mask = morphology.h_minima(gradient, min_depth)

    # Gives each connected blob of minima its own label (1, 2, 3, ...). 4-connectivity matches the
    # rest of the project
    markers = measure.label(minima_mask, connectivity=1)
    return markers


def segment_grayscale(gray: np.ndarray, min_depth: float, verbose: bool = False) -> np.ndarray:
    if verbose: print("Computing gradient magnitude...")
    gradient = compute_gradient(gray)

    if verbose: print("Finding h-minima markers...")
    markers = build_markers_from_h_minima(gradient, min_depth)

    if verbose: print("Running scikit-image watershed...")
    labels = segmentation.watershed(gradient, markers=markers, connectivity=1)

    if verbose: print("Done!")
    return labels


def segment_single_image_web(image: np.ndarray, min_depth: float) -> np.ndarray:
    # Used by the web previewer: takes a raw image array and returns a colored segmentation
    gray = prepare_grayscale(image)
    labels = segment_grayscale(gray, min_depth)
    return colorize_labels(labels)


def segment_single_image(image_path: Path, min_depth: float) -> np.ndarray:
    print("Creating grayscale image...")
    gray = load_normalized_grayscale(image_path)
    return segment_grayscale(gray, min_depth, verbose=True)


def process_dataset(input_dir: str, output_dir: str, min_depth: float = 0.1) -> None:
    process_dataset_with(
        input_dir,
        output_dir,
        segment_function=segment_single_image,
        segment_parameter=min_depth,
        output_suffix="_skimage_ws_seg",
    )


if __name__ == "__main__":
    process_dataset("./test_images", "./output_skimage_watershed", 0.1)
