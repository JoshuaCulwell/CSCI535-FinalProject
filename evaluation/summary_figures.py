"""
Renders the figure for the one-page summary into one_page_summary/figs/summary.png.

Panels: (a) BSDS300 image 2092 as the watershed sees it, (b) its H0 persistence diagram for the
sublevel-set filtration of intensity, computed with GUDHI, (c) the 8-connectivity watershed at
h = 0.3, (d) dataset-average Segmentation Covering against h for all three datasets.

GUDHI's CubicalComplex with the pixels as top-dimensional cells joins pixels that share a corner, so
its H0 matches the 8-connectivity watershed. The script prints, for each tested h, how many H0
classes have persistence > h next to the region count the pipeline recorded, as a check.

Run evaluate.py first, then from the project root:
  venv/bin/python evaluation/summary_figures.py
"""
import sys

import gudhi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import io

from covering_report import BASELINE_KEY, DATASETS, H_ORDER, H_VALUE, key_for, load, mean_by_key
from evaluate import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "segmentation"))
from io_utils import load_gray  # noqa: E402

OUT = REPO_ROOT / "one_page_summary" / "figs"
IMAGE_ID = "2092"
SHOW_H = "0.3"
DATASET_COLORS = {"bsds300": "#257de0", "weizmann1obj": "#e07b25", "dibco2017": "#2a9d55"}


def h0_diagram(gray: np.ndarray) -> np.ndarray:
    cc = gudhi.CubicalComplex(top_dimensional_cells=gray)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    return cc.persistence_intervals_in_dimension(0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gray = load_gray(REPO_ROOT / "datasets" / "BSDS300" / "images" / "train" / f"{IMAGE_ID}.jpg")
    dgm = h0_diagram(gray)
    finite = dgm[np.isfinite(dgm[:, 1])]
    pers = finite[:, 1] - finite[:, 0]

    _, regions, _ = load("bsds300")
    print(f"BSDS300 {IMAGE_ID}: {len(dgm)} H0 classes")
    for h in H_ORDER[1:]:
        print(f"  h = {h}: persistence > h: {1 + int((pers > float(h)).sum())}, "
              f"watershed c8 regions: {regions[IMAGE_ID][key_for(8, h)]}")

    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.95),
                             gridspec_kw=dict(width_ratios=[1.05, 0.95, 1.05, 1.15]))

    ax = axes[0]
    ax.imshow(gray, cmap="gray")
    ax.set_title("(a) BSDS300 image 2092", fontsize=7)
    ax.axis("off")

    ax = axes[1]
    order = np.argsort(pers)
    keep = pers[order] > float(SHOW_H)
    ax.scatter(finite[order, 0][~keep], finite[order, 1][~keep], s=2, c="#999999", lw=0, label=f"pers. $\\leq {SHOW_H}$")
    ax.scatter(finite[order, 0][keep], finite[order, 1][keep], s=9, c="#d62728", lw=0, label=f"pers. $> {SHOW_H}$")
    ess = dgm[~np.isfinite(dgm[:, 1]), 0]
    ax.scatter(ess, np.full_like(ess, 1.04), s=14, marker="^", c="#d62728", lw=0, clip_on=False)
    xs = np.linspace(0, 1, 2)
    ax.plot(xs, xs, color="black", lw=0.6)
    for h, ls in (("0.1", ":"), (SHOW_H, "--")):
        ax.plot(xs, xs + float(h), color="black", lw=0.6, ls=ls)
        ax.text(0.86 - float(h), 0.86 + 0.03, f"$h={h}$", fontsize=5.5, rotation=45,
                ha="center", va="bottom", rotation_mode="anchor")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.set_aspect("equal")
    ax.set_xlabel("birth (intensity)", fontsize=6, labelpad=1)
    ax.set_ylabel("death (intensity)", fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5.5, length=2, pad=1)
    ax.set_title(f"(b) $H_0$ diagram ({len(dgm):,} classes)", fontsize=7)
    ax.legend(fontsize=5, loc="lower right", handletextpad=0.1, borderpad=0.3, frameon=False)

    ax = axes[2]
    preview = io.imread(REPO_ROOT / "results" / "bsds300" / IMAGE_ID / "previews" / f"ws_c8_h{SHOW_H}.png")
    ax.imshow(preview)
    ax.set_title(f"(c) watershed, $h={SHOW_H}$: {regions[IMAGE_ID][key_for(8, SHOW_H)]} regions", fontsize=7)
    ax.axis("off")

    ax = axes[3]
    xs = [H_VALUE[h] for h in H_ORDER]
    for ds, name in DATASETS.items():
        scores, _, _ = load(ds)
        means = mean_by_key(scores)
        color = DATASET_COLORS[ds]
        ax.plot(xs, [100 * means[key_for(8, h)] for h in H_ORDER], color=color, marker="o", ms=2.5, lw=1.2,
                label=name.replace(" 1-object", "").replace(" 2017", ""))
        ax.axhline(100 * means[BASELINE_KEY], color=color, lw=0.8, ls="--")
    ax.set_xlabel("persistence threshold $h$", fontsize=6, labelpad=1)
    ax.set_ylabel("covering (%)", fontsize=6, labelpad=1)
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(labelsize=5.5, length=2, pad=1)
    ax.set_title("(d) dataset avg., 8-conn.", fontsize=7)
    ax.plot([], [], color="#777777", lw=0.8, ls="--", label="one region")
    ax.legend(fontsize=5, loc="upper left", frameon=False, handlelength=1.5, borderaxespad=0.1, ncol=2, columnspacing=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout(pad=0.2, w_pad=0.6)
    fig.savefig(OUT / "summary.png", dpi=300)
    print(f"wrote {OUT / 'summary.png'}")


if __name__ == "__main__":
    main()
