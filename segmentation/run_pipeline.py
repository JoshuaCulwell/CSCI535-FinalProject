"""
Runs every image in a folder through the five segmentation methods and saves PNG previews.

  1-2. Watershed from every local minimum, with 4 and 8 neighbors
  3-4. Persistence-filtered watershed, with 4 and 8 neighbors, once per threshold in --thresholds
  5.   Multi-Otsu with --otsu-classes classes

Output: <output>/<image name>/{original, ws_c4, ws_c8, ws_c4_h<h>, ws_c8_h<h>, otsu_k<n>}.png

Example:
  python segmentation/run_pipeline.py --input old_stuff/test_images --output segmentation/output \
      --thresholds 0.01 0.02 0.05 0.1 0.2 --otsu-classes 3
"""
import argparse
from pathlib import Path

import numpy as np

from io_utils import (
    IMAGE_EXTENSIONS,
    load_gray,
    save_class_preview,
    save_gray,
    save_watershed_preview,
)
from methods import MAX_OTSU_CLASSES, multi_otsu, watershed_all_minima, watershed_persistent

# connectivity value passed to scikit-image -> number of neighbors, used in file names
CONNECTIVITIES = {1: 4, 2: 8}


def process_image(path: Path, out_root: Path, args: argparse.Namespace) -> None:
    gray = load_gray(path, max_side=args.max_side, invert=args.invert)
    out_dir = out_root / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    save_gray(out_dir / "original.png", gray)
    print(f"\n{path.name}  ({gray.shape[1]}x{gray.shape[0]})")

    for connectivity, neighbors in CONNECTIVITIES.items():
        labels = watershed_all_minima(gray, connectivity)
        save_watershed_preview(out_dir / f"ws_c{neighbors}.png", labels)
        print(f"  ws_c{neighbors:<10} {labels.max():>7} regions")

        for h in args.thresholds:
            labels = watershed_persistent(gray, connectivity, h)
            name = f"ws_c{neighbors}_h{h:g}"
            save_watershed_preview(out_dir / f"{name}.png", labels)
            print(f"  {name:<14} {labels.max():>7} regions")

    class_map = multi_otsu(gray, args.otsu_classes)
    save_class_preview(out_dir / f"otsu_k{args.otsu_classes}.png", class_map, args.otsu_classes)
    print(f"  otsu_k{args.otsu_classes:<9} {len(np.unique(class_map)):>7} classes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="folder of images")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2],
                        help="persistence thresholds on the [0, 1] intensity scale")
    parser.add_argument("--otsu-classes", type=int, default=3, choices=range(2, MAX_OTSU_CLASSES + 1),
                        metavar=f"2..{MAX_OTSU_CLASSES}", help="2 = classic Otsu")
    parser.add_argument("--max-side", type=int, default=None, help="downscale so the longest side is at most this")
    parser.add_argument("--invert", action="store_true", help="use 1 - gray, for bright objects on a dark background")
    args = parser.parse_args()

    images = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        parser.error(f"no images found in {args.input}")
    for path in images:
        process_image(path, args.output, args)
    print(f"\nSaved previews to {args.output}")


if __name__ == "__main__":
    main()
