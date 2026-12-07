"""
Builds evaluation/samples/COVERING_RESULTS.md and its figures from the Segmentation Covering scores that
evaluation/evaluate.py wrote to results/<dataset>/covering.csv. Run evaluate.py first.

Writes:
  evaluation/samples/covering_explainer.png             one real true region and its best match at 3 thresholds
  evaluation/samples/<dataset>/dataset_covering.png     covering vs threshold, dataset average
  evaluation/samples/<dataset>/<id>/gt_average.png      ground truth, averaged over annotators where there are several
  evaluation/samples/<dataset>/<id>/covering.png        this image (left) next to the dataset average (right)

Every number in the markdown comes from covering.csv and runs.csv, so rerunning this script after
evaluate.py regenerates the report exactly.

Example:
  venv/bin/python evaluation/evaluate.py && venv/bin/python evaluation/covering_report.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.ndimage import binary_dilation
from skimage import io, segmentation, util

from evaluate import BASELINE_KEY, REPO_ROOT, TRUTHS, best_overlaps, read_seg

RESULTS = REPO_ROOT / "results"
SAMPLES = Path(__file__).resolve().parent / "samples"
REPORT = SAMPLES / "COVERING_RESULTS.md"

DATASETS = {"bsds300": "BSDS300", "weizmann1obj": "Weizmann 1-object", "dibco2017": "DIBCO 2017"}
TRUTH_TEXT = {
    "bsds300": "every region drawn by a grayscale annotator; the score is averaged over the annotators",
    "weizmann1obj": "the object only, as in the dataset's own protocol; averaged over the 3 annotators",
    "dibco2017": "every connected blob of ink (a letter or a joined group of letters), counting ink pixels only",
}
GT_CAPTION = {
    "bsds300": "Ground truth: boundaries from {n} annotators (darker = more agree)",
    "weizmann1obj": "Ground truth: object marked by {n} annotators (white = all agree)",
    "dibco2017": "Ground truth: ink (black) vs. paper (white)",
}

# The explainer uses one real region: BSDS image 2092, annotator 1106's field (true region 18)
EXPLAINER = dict(image="2092", seg="datasets/BSDS300/human/gray/1106/2092.seg", region=18,
                 conn=8, hs=["0.1", "0.3", "0.5"])

# Categorical slots 1 and 2 of the reference palette, plus distinct marker shapes
STYLE = {4: dict(color="#257de0", marker="o", label="4-connectivity"),
         8: dict(color="#f47230", marker="s", label="8-connectivity")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
H_ORDER = ["all", "0.1", "0.15", "0.2", "0.25", "0.3", "0.5"]
H_VALUE = {h: (0.0 if h == "all" else float(h)) for h in H_ORDER}  # all minima = no filtering = h 0


def key_for(conn: int, h: str) -> str:
    return f"ws_c{conn}" if h == "all" else f"ws_c{conn}_h{h}"


def h_label(h: str) -> str:
    return "all minima (h = 0)" if h == "all" else f"h = {h}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

def load(dataset: str):
    scores, splits = defaultdict(dict), {}
    with open(RESULTS / dataset / "covering.csv", newline="") as f:
        for r in csv.DictReader(f):
            scores[r["image_id"]][r["run_key"]] = float(r["covering"])
            splits[r["image_id"]] = r["split"]
    regions = defaultdict(dict)
    with open(RESULTS / dataset / "runs.csv", newline="") as f:
        for r in csv.DictReader(f):
            regions[r["image_id"]][r["run_key"]] = int(r["n_regions"])
    return scores, regions, splits


def mean_by_key(scores: dict) -> dict:
    keys = next(iter(scores.values())).keys()
    return {k: float(np.mean([scores[i][k] for i in scores])) for k in keys}


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------

def style_axes(ax) -> None:
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(0, 100)
    ax.set_xticks([H_VALUE[h] for h in H_ORDER], ["0\n(all\nminima)", "0.1", "0.15", "0.2", "0.25", "0.3", "0.5"])
    ax.set_xlabel("persistence threshold h", color=TEXT)
    ax.set_ylabel("covering (%)  — higher is better", color=TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def draw_lines(ax, values: dict, title: str) -> None:
    style_axes(ax)
    xs = [H_VALUE[h] for h in H_ORDER]
    for conn in (4, 8):
        st = STYLE[conn]
        ax.plot(xs, [100 * values[key_for(conn, h)] for h in H_ORDER], color=st["color"], lw=2,
                marker=st["marker"], ms=7, markeredgecolor="white", markeredgewidth=1.2,
                label=st["label"], zorder=3)
    base = 100 * values[BASELINE_KEY]
    ax.axhline(base, color=MUTED, lw=1.5, ls="--", zorder=2, label="whole image as one region")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")


def legend_below(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)


def explainer() -> None:
    gray = io.imread(SAMPLES / "bsds300" / EXPLAINER["image"] / "input_gray.png")
    gray = gray[..., 0] if gray.ndim == 3 else gray
    truth = read_seg(REPO_ROOT / EXPLAINER["seg"])
    region = truth == EXPLAINER["region"]
    runs = np.load(RESULTS / "bsds300" / EXPLAINER["image"] / "labels.npz")
    outline = binary_dilation(segmentation.find_boundaries(region, mode="inner"), iterations=1)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))
    for ax, h in zip(axes, EXPLAINER["hs"]):
        ours = runs[key_for(EXPLAINER["conn"], h)]
        _, best = best_overlaps(truth, ours, ignore_zero=False)
        # The region of ours that matches the true region best (highest IoU)
        inside = ours[region]
        candidates = np.unique(inside)
        ious = [np.sum(inside == c) / np.sum(region | (ours == c)) for c in candidates]
        match = ours == candidates[int(np.argmax(ious))]

        rgb = np.stack([gray / 255 * 0.55 + 0.45] * 3, axis=-1)  # faded image
        orange = np.array([0xf4, 0x72, 0x30]) / 255
        rgb[match] = rgb[match] * 0.35 + orange * 0.65
        rgb[outline] = (0.05, 0.05, 0.05)
        ax.imshow(rgb)
        ax.set_axis_off()
        n = int(ours.max())
        ax.set_title(f"h = {h}  ({n} regions):  overlap = {pct(best[EXPLAINER['region']])}",
                     color=TEXT, fontsize=11, loc="left")
    handles = [plt.Line2D([], [], color="#0d0d0d", lw=3, label="true region (one annotator's 'field')"),
               plt.Rectangle((0, 0), 1, 1, color="#f47230", alpha=0.8,
                             label="our region that overlaps it best")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(SAMPLES / "covering_explainer.png", dpi=160, facecolor="white")
    plt.close(fig)


def gt_average(dataset: str, gt_paths: list[Path]) -> tuple[np.ndarray, int]:
    truths = TRUTHS[dataset](gt_paths)
    if dataset == "bsds300":
        # Fraction of annotators with a boundary at each pixel; thickened 1 px for display only
        frac = np.zeros(truths[0].shape)
        for t in truths:
            edge = np.zeros(t.shape, bool)
            edge[:, :-1] |= t[:, :-1] != t[:, 1:]
            edge[:-1, :] |= t[:-1, :] != t[1:, :]
            frac += binary_dilation(edge)
        return 1.0 - frac / len(truths), len(truths)
    if dataset == "weizmann1obj":
        return np.mean([t == 1 for t in truths], axis=0), len(truths)
    return (truths[0] == 0).astype(float), len(truths)


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------

def paired_c4_c8(scores: dict, h: str) -> dict:
    # Per-image difference in covering, 8- minus 4-connectivity (positive = c8 better). Two-sided
    # Wilcoxon signed-rank test; ties are dropped by the test, so outcome counts are reported too
    d = np.round(np.array([scores[i][key_for(8, h)] - scores[i][key_for(4, h)] for i in scores]), 4)
    p, favors = 1.0, None
    if np.any(d != 0):
        p = float(stats.wilcoxon(d).pvalue)
        favors = 8 if stats.wilcoxon(d, alternative="greater").pvalue < \
            stats.wilcoxon(d, alternative="less").pvalue else 4
    return {"mean": float(np.mean(d)), "c8": int(np.sum(d > 0)), "tie": int(np.sum(d == 0)),
            "c4": int(np.sum(d < 0)), "p": p, "favors": favors}


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def share_worse(scores: dict, image_id: str, key: str) -> float:
    v = scores[image_id][key]
    return float(np.mean([scores[i][key] < v for i in scores if i != image_id]))


# ---------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------

INTRO = """\
# Segmentation Covering: watershed vs. ground truth

Generated by `evaluation/covering_report.py` from `results/<dataset>/covering.csv` (written by
`evaluation/evaluate.py`). The segmentations are the existing `results/` runs with the parameters
fixed in `run_datasets.py` (4- and 8-connectivity; all minima, and persistence thresholds h = 0.1,
0.15, 0.2, 0.25, 0.3, 0.5); nothing was rerun or retuned.

## The measure: Segmentation Covering

Segmentation Covering is the region score of the Berkeley segmentation benchmark (Arbeláez, Maire,
Fowlkes & Malik, *PAMI* 2011). It asks one question:

> **For each region a human drew, how well does our best-matching region line up with it?**

"How well" is the **overlap**: the area the two regions share, divided by the area they cover
together (intersection over union). 100% means the two regions are identical. The overlaps of all
the true regions are then averaged, with big regions counting more.

![How covering scores one true region](./covering_explainer.png)

The figure scores one real region, the field in BSDS image 2092 (black outline), against our
8-connectivity watershed at three thresholds. The orange region is the watershed region that
overlaps it best:

- **h too low:** the field is shattered into many small basins. The best one is only a sliver,
  so the overlap is low.
- **h about right:** one basin is almost exactly the field. The overlap is high.
- **h too high:** the field has been merged with its neighbors. The best region contains the field
  but much else too, so the overlap drops again.

So the score **penalizes both over-segmentation and under-segmentation**, and plotting it against h
shows where the threshold is best. The gap between the two lines is the effect of 4- vs.
8-connectivity.

**Comparison line:** each chart also shows the score of treating the whole image as a single region
(dashed line). A setting is only useful if it is clearly above that line.

## What counts as a true region

| Dataset | True regions |
|---|---|
""" + "\n".join(f"| {DATASETS[d]} | {TRUTH_TEXT[d].capitalize()} |" for d in DATASETS) + """

- **Weizmann:** the dataset's own protocol (Alpert, Galun, Basri & Brandt, *CVPR* 2007) scores only
  the object, as the best single region's match to it. They report that region's F-measure; it is
  2·overlap / (1 + overlap), so both pick the same region and rank settings the same way.
- **DIBCO:** each watershed basin holds a letter plus the paper around it. Counting paper would only
  measure how much paper each basin holds, so only ink pixels count. This is the same as ignoring a
  background label, as the CREMI segmentation challenge does.
- **Why not a boundary score:** our watershed floods the raw intensity, so region borders run along
  bright ridges between dark basins, not along object edges. A boundary score would penalize
  something the method does not try to do.

## How to read the per-image results

The samples were picked by hand to show the method, so they are illustrations, not evidence. Each
sample's table also gives the dataset average and the share of the dataset's images that score
lower than this one. Claims about which connectivity or threshold is better rest on the dataset
sections, which use every image and a paired test (Wilcoxon signed-rank on each image's
8- minus 4-connectivity difference).
"""


def dataset_section(dataset: str, scores, regions, splits, means) -> list[str]:
    name = DATASETS[dataset]
    n = len(scores)
    base = means[BASELINE_KEY]
    best = {c: max(H_ORDER, key=lambda h: means[key_for(c, h)]) for c in (4, 8)}
    top = max(means[key_for(c, best[c])] for c in (4, 8))
    lines = [f"## {name}", "", f"### Dataset average ({n} images)", "",
             f"True regions: {TRUTH_TEXT[dataset]}.", "",
             f"![{name} dataset average](./{dataset}/dataset_covering.png)", ""]

    lines.append("- Best average covering: " + "; ".join(
        f"**{pct(means[key_for(c, best[c])])}** with {c}-connectivity at {h_label(best[c])}" for c in (4, 8))
        + f". Whole image as one region: **{pct(base)}**.")
    margin = top - base
    if margin < 0.05:
        lines.append(f"- **The best setting is only {100 * margin:.0f} percentage points above treating the "
                     f"whole image as one region.** On this dataset, watershed on raw intensity barely "
                     f"recovers the human regions at any threshold.")
    else:
        lines.append(f"- The best setting is {100 * margin:.0f} percentage points above treating the whole "
                     f"image as one region.")
    if all(best[c] == H_ORDER[-1] for c in (4, 8)):
        lines.append(f"- The best score is at the largest threshold tested (h = {H_ORDER[-1]}), so the "
                     f"tested range does not show where covering peaks.")
    if dataset == "bsds300":
        picks = {}
        for s in ("train", "test"):
            ids = [i for i in scores if splits[i] == s]
            picks[s] = {c: max(H_ORDER, key=lambda h: np.mean([scores[i][key_for(c, h)] for i in ids]))
                        for c in (4, 8)}
        same = all(picks["train"][c] == picks["test"][c] for c in (4, 8))
        lines.append(f"- Train/test check: the best threshold on the 200 training images "
                     f"{'is also the best' if same else 'is not the best'} on the 100 test images "
                     f"(train: c4 {h_label(picks['train'][4])}, c8 {h_label(picks['train'][8])}; "
                     f"test: c4 {h_label(picks['test'][4])}, c8 {h_label(picks['test'][8])}).")
    tests = {h: paired_c4_c8(scores, h) for h in H_ORDER}
    for conn in (8, 4):
        wins = [h for h, t in tests.items() if t["p"] < 0.05 and t["favors"] == conn]
        lines.append(f"- {conn}-connectivity scores significantly higher (paired Wilcoxon, p < 0.05) at "
                     f"{len(wins)} of {len(H_ORDER)} settings"
                     + (f": {', '.join(h_label(h) for h in wins)}." if wins else "."))
    lines.append("")

    lines += ["| Setting | Avg. regions c4 / c8 | **Covering c4** | **Covering c8** | c8 − c4 (points) "
              "| Images: c8 higher / tied / c4 higher | Wilcoxon p |",
              "|---|---|---|---|---|---|---|"]
    for h in H_ORDER:
        k4, k8 = key_for(4, h), key_for(8, h)
        t = tests[h]
        r4 = np.mean([regions[i][k4] for i in scores])
        r8 = np.mean([regions[i][k8] for i in scores])
        sig = f"{fmt_p(t['p'])} (c{t['favors']} higher)" if t["p"] < 0.05 else fmt_p(t["p"])
        lines.append(f"| {h_label(h)} | {r4:,.0f} / {r8:,.0f} | **{pct(means[k4])}** | **{pct(means[k8])}** "
                     f"| {100 * t['mean']:+.1f} | {t['c8']} / {t['tie']} / {t['c4']} | {sig} |")
    lines += [f"| whole image as one region | 1 | {pct(base)} | | | | |", ""]
    return lines


def sample_section(dataset: str, image_id: str, scores, regions, means, n_truths: int) -> list[str]:
    rel = f"./{dataset}/{image_id}"
    img = scores[image_id]
    best = {c: max(H_ORDER, key=lambda h: img[key_for(c, h)]) for c in (4, 8)}
    lines = [f"### {DATASETS[dataset]} sample: `{image_id}`", "",
             f"| Grayscale input (what the watershed sees) | {GT_CAPTION[dataset].format(n=n_truths)} |",
             "|---|---|",
             f"| ![input]({rel}/input_gray.png) | ![ground truth]({rel}/gt_average.png) |", "",
             f"![{image_id} covering]({rel}/covering.png)", "",
             "- Best for this image: " + "; ".join(
                 f"**{pct(img[key_for(c, best[c])])}** with {c}-connectivity at {h_label(best[c])}"
                 for c in (4, 8)) + f". Whole image as one region: {pct(img[BASELINE_KEY])}.", "",
             "| Setting | Regions c4 / c8 | **Covering c4** | **Covering c8** | c8 − c4 (points) "
             "| Dataset average c4 / c8 | Dataset images scoring lower c4 / c8 |",
             "|---|---|---|---|---|---|---|"]
    for h in H_ORDER:
        k4, k8 = key_for(4, h), key_for(8, h)
        lines.append(f"| {h_label(h)} | {regions[image_id][k4]:,} / {regions[image_id][k8]:,} "
                     f"| **{pct(img[k4])}** | **{pct(img[k8])}** | {100 * (img[k8] - img[k4]):+.1f} "
                     f"| {pct(means[k4])} / {pct(means[k8])} "
                     f"| {pct(share_worse(scores, image_id, k4))} / {pct(share_worse(scores, image_id, k8))} |")
    lines += [f"| whole image as one region | 1 | {pct(img[BASELINE_KEY])} | | | {pct(means[BASELINE_KEY])} | |", ""]
    return lines


def main() -> None:
    explainer()
    md = [INTRO]
    for dataset in DATASETS:
        scores, regions, splits = load(dataset)
        means = mean_by_key(scores)
        with open(RESULTS / dataset / "manifest.csv", newline="") as f:
            manifest = {r["image_id"]: r for r in csv.DictReader(f)}

        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        draw_lines(ax, means, f"{DATASETS[dataset]}: dataset average ({len(scores)} images)")
        legend_below(fig, ax)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(SAMPLES / dataset / "dataset_covering.png", dpi=160, facecolor="white")
        plt.close(fig)

        md += dataset_section(dataset, scores, regions, splits, means)

        for image_id in sorted(p.name for p in (SAMPLES / dataset).iterdir() if p.is_dir()):
            folder = SAMPLES / dataset / image_id
            avg, n_truths = gt_average(dataset, [REPO_ROOT / p for p in manifest[image_id]["gt_paths"].split(";")])
            io.imsave(folder / "gt_average.png", util.img_as_ubyte(np.clip(avg, 0, 1)), check_contrast=False)

            fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), sharey=True)
            draw_lines(axes[0], scores[image_id], f"This image: {image_id}")
            draw_lines(axes[1], means, f"Dataset average ({len(scores)} images)")
            legend_below(fig, axes[0])
            fig.tight_layout(rect=(0, 0.07, 1, 1))
            fig.savefig(folder / "covering.png", dpi=160, facecolor="white")
            plt.close(fig)

            md += sample_section(dataset, image_id, scores, regions, means, n_truths)

    REPORT.write_text("\n".join(md) + "\n")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
