from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage import io, color
from skimage.transform import resize
import heapq
import matplotlib.pyplot as plt

def load_normalized_grayscale(image_path: Path) -> np.ndarray:
    #Read image
    raw = io.imread(image_path)
    
    #Converte to grayscale
    gray = color.rgb2gray(raw) if raw.ndim == 3 else raw.astype(np.float64)

    #Return normalized grayscale (0, 1)
    gray = (gray - gray.min()) / (np.ptp(gray) + 1e-12)

    gray = resize(gray, output_shape=(125, 128), order=1, mode="reflect", anti_aliasing=True, preserve_range=True).astype(np.float64)
    return (gray - gray.min()) / (np.ptp(gray) + 1e-12)


def save_viewable_segmentation(
    seg_path: Path,
    cmap_name: str = "tab20",
    zero_as_black: bool = True,
) -> Path:
    labels = io.imread(seg_path)
    unique_ids = np.unique(labels)

    mapped = np.searchsorted(unique_ids, labels)
    n_labels = max(len(unique_ids), 1)

    cmap = plt.get_cmap(cmap_name, n_labels)
    colors = (cmap(np.linspace(0.0, 1.0, n_labels))[:, :3] * 255).astype(np.uint8)

    rng = np.random.default_rng(seed=42)
    perm = rng.permutation(n_labels)
    colors = colors[perm]

    rgb = colors[mapped]

    if zero_as_black and 0 in unique_ids:
        rgb[labels == 0] = (0, 0, 0)

    out_path = seg_path.with_name(f"{seg_path.stem}_viewable.png")
    io.imsave(out_path, rgb, check_contrast=False)
    return out_path
