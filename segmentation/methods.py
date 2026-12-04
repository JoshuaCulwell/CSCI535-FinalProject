"""
The five segmentation methods, built from scikit-image. See PLAN.md for the reasoning.

Every function takes a grayscale image scaled to [0, 1] and returns an integer array of the same
shape. Watershed functions return region labels (1, 2, 3, ...). Otsu returns class indices
(0 = darkest class, n_classes - 1 = brightest).

connectivity: 1 means 4 neighbors (up, down, left, right), 2 means 8 neighbors (adds diagonals).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation

MAX_OTSU_CLASSES = 5


def _footprint(connectivity: int) -> np.ndarray:
    # 1 gives a 3x3 cross (4 neighbors), 2 gives a full 3x3 square (8 neighbors). h_minima only
    # accepts a footprint, not a connectivity, and defaults to the full square, so the 4-neighbor
    # version has to pass the cross explicitly
    return ndi.generate_binary_structure(2, connectivity)


def _flood(gray: np.ndarray, marker_mask: np.ndarray, connectivity: int) -> np.ndarray:
    # Gives each connected blob of marker pixels its own label, using the same connectivity as the
    # flooding so the 4- and 8-neighbor variants never mix
    markers = measure.label(marker_mask, connectivity=connectivity)
    return segmentation.watershed(gray, markers=markers, connectivity=connectivity)


def watershed_all_minima(gray: np.ndarray, connectivity: int) -> np.ndarray:
    # Plain watershed: every local minimum (or flat minimum plateau) starts its own region
    minima = morphology.local_minima(gray, connectivity=connectivity)
    return _flood(gray, minima, connectivity)


def persistent_markers(gray: np.ndarray, connectivity: int, h: float) -> np.ndarray:
    # One marker label per basin whose minimum has H0 persistence (depth, or "dynamic") > h.
    #
    # Raising every pixel by h and reconstructing by erosion (the h-minima transform) fills every
    # basin shallower than h. Each basin deeper than h becomes one flat plateau, which is a
    # regional minimum of the filled image. We label those plateaus and give each original local
    # minimum the label of the plateau it sits in.
    #
    # Why not skimage.morphology.h_minima directly? It returns only the lowest pixels of each deep
    # basin. If two separate pixels in one basin share that lowest value (common in 8-bit images),
    # it reports two markers where persistence (and GUDHI) counts one basin
    footprint = _footprint(connectivity)
    filled = morphology.reconstruction(gray + h, gray, method="erosion", footprint=footprint)
    plateaus = measure.label(morphology.local_minima(filled, connectivity=connectivity), connectivity=connectivity)
    return np.where(morphology.local_minima(gray, connectivity=connectivity), plateaus, 0)


def watershed_persistent(gray: np.ndarray, connectivity: int, h: float) -> np.ndarray:
    # Persistence-filtered watershed: flood only from basins whose minimum has persistence > h.
    # The global minimum has infinite persistence and is always kept. Minima that share a plateau
    # label are flooded as one region
    markers = persistent_markers(gray, connectivity, h)
    return segmentation.watershed(gray, markers=markers, connectivity=connectivity)


def multi_otsu(gray: np.ndarray, n_classes: int) -> np.ndarray:
    # Otsu (1979): choose the n_classes - 1 thresholds that maximize the between-class variance of
    # the gray-level histogram. threshold_multiotsu finds the exact optimum (Liao et al. 2001), and
    # with n_classes = 2 it gives the same threshold as threshold_otsu
    #
    # The search tries every combination of thresholds, so the cost grows roughly 100x per extra
    # class (on a 481x321 image: 4 classes 0.03s, 5 classes 3s). More than 5 would effectively hang
    if not 2 <= n_classes <= MAX_OTSU_CLASSES:
        raise ValueError(f"n_classes must be between 2 and {MAX_OTSU_CLASSES}, got {n_classes}")
    thresholds = filters.threshold_multiotsu(gray, classes=n_classes)

    # right=True puts a pixel equal to a threshold in the lower class, as in Otsu's paper
    # (class C0 holds levels 1..k)
    return np.digitize(gray, bins=thresholds, right=True)
