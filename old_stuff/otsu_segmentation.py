"""
Baseline: Otsu thresholding, built entirely from scikit-image.

Otsu's method picks the intensity threshold that best splits the image's histogram into two classes
(dark and bright), by maximizing the variance between the classes. Multi-Otsu generalizes this to
n_classes classes using n_classes - 1 thresholds. n_classes = 2 is classic Otsu.

Thresholding only says which class each pixel is in. To turn that into a segmentation with separate
regions, each connected blob of same-class pixels gets its own label. Unlike persistence, Otsu only
looks at the histogram, so it knows nothing about where pixels are in the image.
"""
from pathlib import Path
import numpy as np
from skimage import filters, measure

from utils.segmentation import (
    colorize_labels,
    load_normalized_grayscale,
    prepare_grayscale,
    process_dataset as process_dataset_with,
)


def compute_class_map(gray: np.ndarray, n_classes: int) -> np.ndarray:
    # Finds the n_classes - 1 thresholds that best separate the histogram
    if n_classes == 2:
        thresholds = [filters.threshold_otsu(gray)]
    else:
        thresholds = filters.threshold_multiotsu(gray, classes=n_classes)

    # np.digitize returns, for each pixel, how many thresholds it is above: 0 for the darkest class,
    # up to n_classes - 1 for the brightest
    return np.digitize(gray, bins=thresholds)


def label_connected_regions(class_map: np.ndarray) -> np.ndarray:
    # measure.label treats 0 as background, so shift every class up by 1 to make sure every pixel
    # gets a region. 4-connectivity matches the rest of the project
    return measure.label(class_map + 1, connectivity=1)


def segment_grayscale(gray: np.ndarray, n_classes: int, verbose: bool = False) -> np.ndarray:
    if verbose: print(f"Computing {n_classes}-class Otsu thresholds...")
    class_map = compute_class_map(gray, n_classes)

    if verbose: print("Labeling connected regions...")
    labels = label_connected_regions(class_map)

    if verbose: print("Done!")
    return labels


def segment_single_image_web(image: np.ndarray, n_classes: int) -> np.ndarray:
    # Used by the web previewer: takes a raw image array and returns a colored segmentation
    gray = prepare_grayscale(image)
    labels = segment_grayscale(gray, int(n_classes))
    return colorize_labels(labels)


def segment_single_image(image_path: Path, n_classes: int) -> np.ndarray:
    print("Creating grayscale image...")
    gray = load_normalized_grayscale(image_path)
    return segment_grayscale(gray, int(n_classes), verbose=True)


def process_dataset(input_dir: str, output_dir: str, n_classes: int = 2) -> None:
    process_dataset_with(
        input_dir,
        output_dir,
        segment_function=segment_single_image,
        segment_parameter=n_classes,
        output_suffix="_otsu_seg",
    )


if __name__ == "__main__":
    process_dataset("./test_images", "./output_otsu", 2)
