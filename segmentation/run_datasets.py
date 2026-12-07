"""
Runs the five segmentation methods on every image of the evaluation datasets and stores the raw
results, so they can be scored against ground truth later without rerunning anything.

Datasets (extracted under --data-root, default datasets/):
  bsds300       BSDS300/images/{train,test}/<iid>.jpg     GT: BSDS300/human/{gray,color}/<user>/<iid>.seg
  dibco2017     DIBCO2017/Dataset/<n>.bmp                 GT: DIBCO2017/GT/<n>_gt.bmp
  weizmann1obj  Weizmann1obj/1obj/<name>/src_color/*.png  GT: Weizmann1obj/1obj/<name>/human_seg/*.png

Runs per image (17 with the default thresholds), named like run_pipeline.py's files:
  ws_c4, ws_c8                       watershed from every local minimum
  ws_c{4,8}_h<h> for each --thresholds  persistence-filtered watershed
  otsu_k<k> for each --otsu-classes     multi-Otsu class map

Output (default results/):
  <dataset>/config.json       parameters, git commit, library versions
  <dataset>/manifest.csv      one row per image: id, split, image path, GT paths, size
  <dataset>/runs.csv          one row per (image, run): region count and time
  <dataset>/<id>/labels.npz   one full-resolution array per run key (watershed uint32, Otsu uint8)
  <dataset>/<id>/original.png and previews/<run key>.png

Images whose labels.npz already exists are skipped, so an interrupted run can just be restarted.

Example (smoke test, then the full run):
  venv/bin/python segmentation/run_datasets.py --limit 2
  venv/bin/python segmentation/run_datasets.py
"""
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import numpy as np
import scipy
import skimage

from io_utils import load_gray, save_class_preview, save_gray, save_watershed_preview
from methods import MAX_OTSU_CLASSES, multi_otsu, watershed_all_minima, watershed_persistent

REPO_ROOT = Path(__file__).resolve().parent.parent

# connectivity value passed to scikit-image -> number of neighbors, used in run keys
CONNECTIVITIES = {1: 4, 2: 8}


class Item(NamedTuple):
    image_id: str
    split: str
    image_path: Path
    gt_paths: list[Path]


# ---------------------------------------------------------------------------------------------
# Dataset registry: each function lists (image id, split, image path, ground-truth paths)
# ---------------------------------------------------------------------------------------------

def bsds300(root: Path) -> Iterator[Item]:
    base = root / "BSDS300"
    for split in ("train", "test"):
        for image_path in sorted((base / "images" / split).glob("*.jpg")):
            iid = image_path.stem
            # Records the grayscale and color human segmentations. Our methods see a grayscale
            # image, so the gray ones are the natural comparison, but both are kept
            gt = sorted((base / "human" / "gray").glob(f"*/{iid}.seg"))
            gt += sorted((base / "human" / "color").glob(f"*/{iid}.seg"))
            yield Item(iid, split, image_path, gt)


def dibco2017(root: Path) -> Iterator[Item]:
    base = root / "DIBCO2017"
    images = sorted((base / "Dataset").glob("*.bmp"), key=lambda p: int(p.stem))
    for image_path in images:
        yield Item(image_path.stem, "all", image_path, [base / "GT" / f"{image_path.stem}_gt.bmp"])


def weizmann1obj(root: Path) -> Iterator[Item]:
    base = root / "Weizmann1obj" / "1obj"
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        image_path = next((folder / "src_color").glob("*.png"))
        yield Item(folder.name, "all", image_path, sorted((folder / "human_seg").glob("*.png")))


DATASETS: dict[str, Callable[[Path], Iterator[Item]]] = {
    "bsds300": bsds300,
    "dibco2017": dibco2017,
    "weizmann1obj": weizmann1obj,
}


# ---------------------------------------------------------------------------------------------
# Running the methods
# ---------------------------------------------------------------------------------------------

class Run(NamedTuple):
    key: str
    method: str
    neighbors: int | str
    param: float | int | str
    segment: Callable[[np.ndarray], np.ndarray]


def build_runs(thresholds: list[float], otsu_classes: list[int]) -> list[Run]:
    runs = []
    for connectivity, neighbors in CONNECTIVITIES.items():
        runs.append(Run(f"ws_c{neighbors}", "watershed_all_minima", neighbors, "",
                        lambda g, c=connectivity: watershed_all_minima(g, c)))
        for h in thresholds:
            runs.append(Run(f"ws_c{neighbors}_h{h:g}", "watershed_persistent", neighbors, h,
                            lambda g, c=connectivity, h=h: watershed_persistent(g, c, h)))
    for k in otsu_classes:
        runs.append(Run(f"otsu_k{k}", "multi_otsu", "", k, lambda g, k=k: multi_otsu(g, k)))
    return runs


def process_image(
    item: Item, out_dir: Path, runs: list[Run], previews: bool
) -> tuple[list[dict], tuple[int, int]]:
    gray = load_gray(item.image_path, max_side=None, invert=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    if previews:
        (out_dir / "previews").mkdir(exist_ok=True)
        save_gray(out_dir / "original.png", gray)

    arrays, rows = {}, []
    for run in runs:
        start = time.perf_counter()
        result = run.segment(gray)
        seconds = time.perf_counter() - start

        if run.method == "multi_otsu":
            arrays[run.key] = result.astype(np.uint8)
            n_regions = len(np.unique(result))
            if previews:
                save_class_preview(out_dir / "previews" / f"{run.key}.png", result, run.param)
        else:
            arrays[run.key] = result.astype(np.uint32)
            n_regions = int(result.max())
            if previews:
                save_watershed_preview(out_dir / "previews" / f"{run.key}.png", result)

        rows.append({
            "image_id": item.image_id, "run_key": run.key, "method": run.method,
            "neighbors": run.neighbors, "param": run.param,
            "n_regions": n_regions, "seconds": f"{seconds:.4f}",
        })

    # Writes to a temporary name first, so a crash never leaves a half-written labels.npz that
    # would be mistaken for a finished image on the next run
    tmp_path = out_dir / "labels.tmp.npz"
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, out_dir / "labels.npz")
    return rows, gray.shape


# ---------------------------------------------------------------------------------------------
# Bookkeeping files
# ---------------------------------------------------------------------------------------------

MANIFEST_FIELDS = ["image_id", "split", "image_path", "gt_paths", "height", "width"]
RUNS_FIELDS = ["image_id", "run_key", "method", "neighbors", "param", "n_regions", "seconds"]


def rel(path: Path) -> str:
    # Paths in the CSVs are relative to the repo root, so they work on every teammate's machine
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_config(path: Path, args: argparse.Namespace, runs: list[Run]) -> None:
    config = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "thresholds": args.thresholds,
        "otsu_classes": args.otsu_classes,
        "connectivities": {str(c): n for c, n in CONNECTIVITIES.items()},
        "run_keys": [run.key for run in runs],
        "max_side": None,
        "invert": False,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-image": skimage.__version__},
    }
    path.write_text(json.dumps(config, indent=2) + "\n")


def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def drop_rows(path: Path, image_id: str) -> None:
    # Removes an image's old rows before it is rerun with --force, so the CSV never has duplicates
    if not path.exists():
        return
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, [r for r in reader if r["image_id"] != image_id]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------------------------

def run_dataset(name: str, args: argparse.Namespace, runs: list[Run]) -> None:
    items = list(DATASETS[name](args.data_root))
    if not items:
        print(f"[{name}] no images found under {args.data_root}, skipping")
        return
    if args.limit is not None:
        items = items[:args.limit]

    out_root = args.out / name
    out_root.mkdir(parents=True, exist_ok=True)
    write_config(out_root / "config.json", args, runs)
    manifest_path, runs_path = out_root / "manifest.csv", out_root / "runs.csv"

    print(f"\n[{name}] {len(items)} images -> {out_root}")
    for i, item in enumerate(items, 1):
        out_dir = out_root / item.image_id
        if (out_dir / "labels.npz").exists() and not args.force:
            print(f"  [{i}/{len(items)}] {item.image_id}: already done, skipping")
            continue
        drop_rows(manifest_path, item.image_id)
        drop_rows(runs_path, item.image_id)

        start = time.perf_counter()
        rows, (height, width) = process_image(item, out_dir, runs, previews=not args.no_previews)
        seconds = time.perf_counter() - start

        append_rows(manifest_path, MANIFEST_FIELDS, [{
            "image_id": item.image_id, "split": item.split, "image_path": rel(item.image_path),
            "gt_paths": ";".join(rel(p) for p in item.gt_paths), "height": height, "width": width,
        }])
        append_rows(runs_path, RUNS_FIELDS, rows)

        counts = " ".join(f"{r['run_key']}={r['n_regions']}" for r in rows if r["run_key"] in
                          ("ws_c4", "ws_c4_h0.2", "ws_c8_h0.2", "otsu_k2"))
        print(f"  [{i}/{len(items)}] {item.image_id} ({width}x{height}) {seconds:.1f}s  {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.5],
                        help="persistence thresholds on the [0, 1] intensity scale")
    parser.add_argument("--otsu-classes", type=int, nargs="+", default=[2, 3, 4],
                        choices=range(2, MAX_OTSU_CLASSES + 1), metavar=f"2..{MAX_OTSU_CLASSES}")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images per dataset")
    parser.add_argument("--no-previews", action="store_true", help="save labels.npz only")
    parser.add_argument("--force", action="store_true", help="rerun images that are already done")
    args = parser.parse_args()

    runs = build_runs(args.thresholds, args.otsu_classes)
    for name in args.datasets:
        run_dataset(name, args, runs)
    print("\nDone.")


if __name__ == "__main__":
    main()
