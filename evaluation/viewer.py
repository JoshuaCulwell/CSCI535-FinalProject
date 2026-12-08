"""
Interactive viewer for the evaluation datasets: pick any image from BSDS300, Weizmann 1-object or
DIBCO 2017, choose any persistence threshold and connectivity, and see the watershed output next to
the original, the grayscale input and the ground truth, with its Segmentation Covering score.

The covering chart shows this image's scores at every threshold in results/<dataset>/covering.csv
next to the dataset average at the same thresholds, plus a live point for the threshold you chose.
Run run_datasets.py and evaluate.py first; when they are rerun with more thresholds, the chart picks
them up automatically.

Run from the project root:  venv/bin/python evaluation/viewer.py
Then open http://127.0.0.1:5001
"""
import argparse
import base64
import csv
import sys
import time
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image
from skimage import io

from covering_report import DATASETS, GT_CAPTION, gt_average
from evaluate import BASELINE_KEY, IGNORE_ZERO, REPO_ROOT, TRUTHS, covering

# The segmentation code lives in segmentation/; the viewer calls the same functions run_datasets.py
# used, so a live result matches the stored one
sys.path.insert(0, str(REPO_ROOT / "segmentation"))
from io_utils import load_gray, region_rgb  # noqa: E402
from methods import watershed_all_minima, watershed_persistent  # noqa: E402

RESULTS = REPO_ROOT / "results"
SAMPLES = Path(__file__).resolve().parent / "samples"
HTML = Path(__file__).with_name("viewer.html")
CONNECTIVITY = {4: 1, 8: 2}  # neighbors -> scikit-image connectivity
DISPLAY_MAX_SIDE = 1600      # large DIBCO pages are shown downscaled; scores always use full size
THUMB_SIDE = 200

app = Flask(__name__)


# ---------------------------------------------------------------------------------------------
# Data loading (cached: the datasets do not change while the viewer runs)
# ---------------------------------------------------------------------------------------------

def parse_key(key: str) -> tuple[int, float]:
    # ws_c8 -> (8, 0.0), ws_c4_h0.25 -> (4, 0.25). All minima is the same as h = 0
    parts = key.split("_")
    return int(parts[1][1:]), (float(parts[2][1:]) if len(parts) == 3 else 0.0)


@lru_cache(maxsize=None)
def manifest(dataset: str) -> dict[str, dict]:
    with open(RESULTS / dataset / "manifest.csv", newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


@lru_cache(maxsize=None)
def scores(dataset: str) -> dict:
    # {image_id: {"c4": {h: covering}, "c8": {...}, "one_region": covering}}, or {} before evaluate.py
    path = RESULTS / dataset / "covering.csv"
    if not path.exists():
        return {}
    out = defaultdict(lambda: {"c4": {}, "c8": {}})
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["run_key"] == BASELINE_KEY:
                out[r["image_id"]][BASELINE_KEY] = float(r["covering"])
            else:
                conn, h = parse_key(r["run_key"])
                out[r["image_id"]][f"c{conn}"][h] = float(r["covering"])
    return dict(out)


def curve(per_h: dict[float, float]) -> list[list[float]]:
    return [[h, per_h[h]] for h in sorted(per_h)]


@lru_cache(maxsize=None)
def dataset_summary(dataset: str) -> dict:
    s = scores(dataset)
    samples = {p.name for p in (SAMPLES / dataset).iterdir() if p.is_dir()} if (SAMPLES / dataset).exists() else set()
    images = []
    for image_id, row in manifest(dataset).items():
        best = max(s[image_id]["c8"].values()) if image_id in s else None
        images.append({"id": image_id, "width": int(row["width"]), "height": int(row["height"]),
                       "sample": image_id in samples, "best_c8": best})
    mean = {}
    if s:
        for conn in ("c4", "c8"):
            hs = sorted(next(iter(s.values()))[conn])
            mean[conn] = [[h, float(np.mean([s[i][conn][h] for i in s]))] for h in hs]
        mean[BASELINE_KEY] = float(np.mean([s[i][BASELINE_KEY] for i in s]))
    return {"name": DATASETS[dataset], "images": images, "mean": mean, "n": len(images)}


def item(dataset: str, image_id: str) -> dict:
    if dataset not in DATASETS or image_id not in manifest(dataset):
        abort(404)
    return manifest(dataset)[image_id]


@lru_cache(maxsize=8)
def gray_image(dataset: str, image_id: str) -> np.ndarray:
    # Exactly the input run_datasets.py used: full size, normalized to [0, 1], not inverted
    return load_gray(REPO_ROOT / item(dataset, image_id)["image_path"], max_side=None, invert=False)


@lru_cache(maxsize=8)
def truths(dataset: str, image_id: str) -> tuple:
    paths = [REPO_ROOT / p for p in item(dataset, image_id)["gt_paths"].split(";")]
    return tuple(TRUTHS[dataset](paths))


# ---------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------

def to_png(image: np.ndarray, max_side: int | None = DISPLAY_MAX_SIDE, nearest: bool = False) -> BytesIO:
    pil = Image.fromarray(image)
    if max_side and max(pil.size) > max_side:
        scale = max_side / max(pil.size)
        size = (max(1, round(pil.width * scale)), max(1, round(pil.height * scale)))
        pil = pil.resize(size, Image.NEAREST if nearest else Image.LANCZOS)
    out = BytesIO()
    pil.save(out, format="PNG")
    out.seek(0)
    return out


def as_uint8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


@lru_cache(maxsize=1024)  # enough for every thumbnail plus the open images
def picture(dataset: str, image_id: str, kind: str) -> bytes:
    if kind == "original":
        image = io.imread(REPO_ROOT / item(dataset, image_id)["image_path"])
        image = image[..., :3] if image.ndim == 3 else image
        return to_png(image).getvalue()
    if kind == "gray":
        return to_png(as_uint8(gray_image(dataset, image_id))).getvalue()
    if kind == "truth":
        paths = [REPO_ROOT / p for p in item(dataset, image_id)["gt_paths"].split(";")]
        avg, _ = gt_average(dataset, paths)
        return to_png(as_uint8(avg)).getvalue()
    if kind == "thumb":
        image = io.imread(REPO_ROOT / item(dataset, image_id)["image_path"])
        image = image[..., :3] if image.ndim == 3 else image
        return to_png(image, max_side=THUMB_SIDE).getvalue()
    abort(404)


# ---------------------------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------------------------

@app.route("/")
def index():
    return send_file(HTML)


@app.route("/api/datasets")
def api_datasets():
    return jsonify({d: dataset_summary(d) for d in DATASETS})


@app.route("/api/image/<dataset>/<image_id>")
def api_image(dataset: str, image_id: str):
    row = item(dataset, image_id)
    s = scores(dataset).get(image_id)
    return jsonify({
        "id": image_id, "dataset": dataset, "width": int(row["width"]), "height": int(row["height"]),
        "split": row["split"], "n_truths": len(truths(dataset, image_id)),
        "truth_caption": GT_CAPTION[dataset].format(n=len(truths(dataset, image_id))),
        "curve": {"c4": curve(s["c4"]), "c8": curve(s["c8"]), BASELINE_KEY: s[BASELINE_KEY]} if s else None,
    })


@app.route("/img/<dataset>/<image_id>/<kind>.png")
def img(dataset: str, image_id: str, kind: str):
    return send_file(BytesIO(picture(dataset, image_id, kind)), mimetype="image/png", max_age=3600)


@app.route("/api/segment/<dataset>/<image_id>")
def api_segment(dataset: str, image_id: str):
    item(dataset, image_id)
    conn = int(request.args.get("conn", 8))
    h = float(request.args.get("h", 0.1))
    if conn not in CONNECTIVITY or not 0 <= h <= 1:
        abort(400)

    gray = gray_image(dataset, image_id)
    start = time.perf_counter()
    # h = 0 keeps every local minimum, which is the plain watershed (ws_c4 / ws_c8 in results/)
    labels = (watershed_all_minima(gray, CONNECTIVITY[conn]) if h == 0
              else watershed_persistent(gray, CONNECTIVITY[conn], h))
    seconds = time.perf_counter() - start
    score = float(np.mean([covering(t, labels, IGNORE_ZERO[dataset]) for t in truths(dataset, image_id)]))
    png = to_png(region_rgb(labels), nearest=True).getvalue()
    return jsonify({"conn": conn, "h": h, "regions": int(labels.max()), "covering": score,
                    "seconds": seconds, "image": base64.b64encode(png).decode("ascii")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()
    app.run(port=args.port, threaded=True)
