"""
Renders the two Otsu examples for the slides into slides/figs/otsu/: one image where a single
global threshold segments well and one where it clearly fails.

Each figure has three panels: the grayscale image Otsu sees, its intensity histogram with the Otsu
threshold marked (bars colored by the class they fall in), and the resulting two-class mask (dark
class in black). The script also prints how well the dark class matches the ground-truth object
(intersection over union), so the slide captions can quote it.

  success  DIBCO 2017 page 6: ink and paper form two separate histogram peaks
  failure  Weizmann london_zoo3: a meerkat on gravel, one broad histogram hump

Uses only evaluation/samples/, so the full datasets are not needed. From the project root:
  venv/bin/python evaluation/otsu_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import filters, io

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "segmentation"))
from io_utils import load_gray  # noqa: E402
from methods import multi_otsu  # noqa: E402

SAMPLES = REPO_ROOT / "evaluation" / "samples"
OUT = REPO_ROOT / "slides" / "figs" / "otsu"

# name -> (sample folder, how to read the ground-truth object from gt_average.png)
EXAMPLES = {
    "success": ("dibco2017/6", lambda gt: gt < 128),             # ink is black in the GT
    "failure": ("weizmann1obj/london_zoo3", lambda gt: gt > 127),  # object marked white
}
DARK, LIGHT, LINE = "#3b3b3b", "#c9c9c9", "#d62728"


def gt_object(folder: Path, to_mask) -> np.ndarray:
    gt = io.imread(folder / "gt_average.png").astype(float)
    return to_mask(gt[..., 0] if gt.ndim == 3 else gt)


def render(gray: np.ndarray, threshold: float, dark_class: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))

    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Grayscale input", fontsize=11)

    ax = axes[1]
    counts, edges = np.histogram(gray, bins=128, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    colors = np.where(centers <= threshold, DARK, LIGHT)
    ax.bar(centers, counts, width=edges[1] - edges[0], color=colors, edgecolor="none")
    ax.axvline(threshold, color=LINE, lw=2)
    ax.text(threshold, counts.max() * 0.97, f"  Otsu $t={threshold:.2f}$", color=LINE,
            fontsize=10, va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_title("Histogram", fontsize=11)
    ax.set_xlabel("intensity", fontsize=9)
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    # Dark class (C0) in black, bright class (C1) in white, as on the 3x3 example slides
    axes[2].imshow(~dark_class, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Otsu mask", fontsize=11)

    for ax in (axes[0], axes[2]):
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (sample, to_mask) in EXAMPLES.items():
        folder = SAMPLES / sample
        gray = load_gray(folder / "input_gray.png")
        threshold = filters.threshold_otsu(gray)
        dark_class = multi_otsu(gray, 2) == 0
        obj = gt_object(folder, to_mask)
        iou = (obj & dark_class).sum() / (obj | dark_class).sum()
        render(gray, threshold, dark_class, OUT / f"{name}.png")
        print(f"{name}: {sample}  t = {threshold:.2f}  dark class vs. GT object IoU = {iou:.0%}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
