"""
Scores every watershed run in results/ against the human ground truth with Segmentation Covering
(Arbelaez, Maire, Fowlkes & Malik, "Contour Detection and Hierarchical Image Segmentation",
PAMI 2011), the region measure of the Berkeley segmentation benchmark:

  overlap(R, S) = |R and S| / |R or S|                  (intersection over union, IoU)
  covering      = sum over true regions R of  |R| / N * max over our regions S of overlap(R, S)

In words: every true region is matched with the one watershed region that overlaps it best, and
the overlaps are averaged, weighted by the true region's size. 1.0 means every true region is
exactly one of our regions. Splitting a true region lowers it (the best match is only a piece),
and so does merging (the best match is much larger than the true region).

What counts as the truth on each dataset:
  bsds300       each grayscale-annotator .seg file is one partition (our methods see the gray image,
                so the gray annotators are the matching comparison); covering is averaged over them
  weizmann1obj  the object only, as in the dataset's own protocol (Alpert, Galun, Basri & Brandt,
                CVPR 2007): the score is the overlap of the object with the single watershed region
                that matches it best. Averaged over the 3 annotators. Alpert et al. report the
                F-measure of that region; F = 2*IoU / (1 + IoU), so both pick the same region
  dibco2017     each 8-connected blob of ink is one true region, and only ink pixels are counted
                (background ignored, as the CREMI challenge ignores its background label). Every
                basin contains paper around its stroke; counting paper would only measure that

One reference row per image, run_key "one_region", scores the whole image as a single region.

Only the watershed runs (ws_*) are scored; segmentations are read from the existing labels.npz
files and nothing is rerun.

Output: results/<dataset>/covering.csv, one row per (image, run).

Example:
  venv/bin/python evaluation/evaluate.py
  venv/bin/python evaluation/evaluate.py --datasets weizmann1obj
"""
import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from skimage import color, io, measure
from skimage.metrics import contingency_table

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_KEY = "one_region"
FIELDS = ["image_id", "split", "run_key", "n_truths", "covering"]


# ---------------------------------------------------------------------------------------------
# Ground truth loaders: each returns a list of label images, one per annotator. Label 0 is never
# a true region: on DIBCO it marks paper (ignored), on Weizmann it marks background
# ---------------------------------------------------------------------------------------------

def read_seg(path: Path) -> np.ndarray:
    # BSDS .seg format: a text header ending in "data", then one line per horizontal run of
    # pixels: "<segment> <row> <first col> <last col>", all 0-based and inclusive
    lines = path.read_text().splitlines()
    header = {}
    i = 0
    while lines[i].strip() != "data":
        key, _, value = lines[i].partition(" ")
        header[key] = value.strip()
        i += 1
    labels = np.zeros((int(header["height"]), int(header["width"])), dtype=np.int32)
    for line in lines[i + 1:]:
        if line.strip():
            s, r, c1, c2 = map(int, line.split())
            labels[r, c1:c2 + 1] = s + 1  # +1 so every pixel's true region is >= 1
    return labels


def bsds300_truths(gt_paths: list[Path]) -> list[np.ndarray]:
    return [read_seg(p) for p in gt_paths if p.parent.parent.name == "gray"]


def weizmann1obj_truths(gt_paths: list[Path]) -> list[np.ndarray]:
    # Object painted pure red over a gray copy of the image -> object = 1, background = 0
    truths = []
    for p in gt_paths:
        rgb = io.imread(p)[..., :3].astype(int)
        red = (rgb[..., 0] == 255) & (rgb[..., 1] == 0) & (rgb[..., 2] == 0)
        truths.append(red.astype(np.int32))
    return truths


def dibco2017_truths(gt_paths: list[Path]) -> list[np.ndarray]:
    # Pure black ink on white -> each 8-connected ink blob gets its own label, paper = 0
    truths = []
    for p in gt_paths:
        image = io.imread(p)
        gray = color.rgb2gray(image[..., :3]) if image.ndim == 3 else image / image.max()
        truths.append(measure.label(gray < 0.5, connectivity=2).astype(np.int32))
    return truths


TRUTHS = {"bsds300": bsds300_truths, "weizmann1obj": weizmann1obj_truths,
          "dibco2017": dibco2017_truths}


# ---------------------------------------------------------------------------------------------
# Covering
# ---------------------------------------------------------------------------------------------

def best_overlaps(truth: np.ndarray, ours: np.ndarray, ignore_zero: bool) -> tuple[np.ndarray, np.ndarray]:
    # For every true region: its size, and the IoU of its best-matching region of ours.
    # With ignore_zero, pixels where truth == 0 are left out of everything, including the sizes
    # of our regions (DIBCO: only ink counts). Without it, label 0 is still counted in our region
    # sizes but is not itself a true region (Weizmann: background makes our regions bigger)
    table = contingency_table(truth, ours, ignore_labels=(0,) if ignore_zero else None)
    table.eliminate_zeros()  # ignored pixels leave explicit zeros, e.g. basins with no ink
    table = table.tocoo()
    truth_size = np.asarray(table.sum(axis=1)).ravel()
    ours_size = np.asarray(table.sum(axis=0)).ravel()
    iou = table.data / (truth_size[table.row] + ours_size[table.col] - table.data)
    best = np.zeros(table.shape[0])
    np.maximum.at(best, table.row, iou)
    best[0], truth_size[0] = 0, 0  # label 0 is never a true region
    return truth_size, best


def covering(truth: np.ndarray, ours: np.ndarray, ignore_zero: bool) -> float:
    size, best = best_overlaps(truth, ours, ignore_zero)
    return float(np.sum(size * best) / np.sum(size))


IGNORE_ZERO = {"bsds300": False, "weizmann1obj": False, "dibco2017": True}


def score_image(task: tuple[str, dict, Path]) -> list[dict]:
    dataset, row, results_dir = task
    truths = TRUTHS[dataset]([REPO_ROOT / p for p in row["gt_paths"].split(";")])
    runs = np.load(results_dir / row["image_id"] / "labels.npz")
    shape = runs[runs.files[0]].shape
    candidates = [(k, runs[k]) for k in runs.files if k.startswith("ws_")]
    candidates.append((BASELINE_KEY, np.ones(shape, dtype=np.int32)))

    out = []
    for key, ours in candidates:
        values = []
        for truth in truths:
            if truth.shape != ours.shape:
                raise ValueError(f"{dataset}/{row['image_id']}: truth {truth.shape} vs {ours.shape}")
            values.append(covering(truth, ours, IGNORE_ZERO[dataset]))
        out.append({"image_id": row["image_id"], "split": row["split"], "run_key": key,
                    "n_truths": len(truths), "covering": f"{np.mean(values):.4f}"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--datasets", nargs="+", default=list(TRUTHS), choices=list(TRUTHS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    for dataset in args.datasets:
        results_dir = args.results / dataset
        with open(results_dir / "manifest.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        with Pool(args.workers) as pool:
            scored = [r for rs in pool.imap(score_image, [(dataset, r, results_dir) for r in rows])
                      for r in rs]
        with open(results_dir / "covering.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(scored)
        print(f"{dataset}: {len(rows)} images, {len(scored)} rows -> {results_dir / 'covering.csv'}")


if __name__ == "__main__":
    main()
