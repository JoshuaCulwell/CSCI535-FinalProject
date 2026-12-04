"""
Checks that our hand-written persistence code computes the right diagrams.

  1. H0 check:  our union-find H0 (watershed_segmentation.py) vs GUDHI's cubical complex
                built with pixels as vertices (4-connectivity, the "V-construction").
  2. H1 check:  our boundary-matrix H1 (h1_segmentation.py) vs GUDHI's cubical complex
                built with pixels as top-dimensional cells (the "T-construction").
  3. Duality:   by Alexander duality, the H1 loops in the sublevel sets of f should match the H0
                components in the superlevel sets of f (that is, sublevel sets of -f), for regions
                not touching the image border. We check this using only our own code.
  4. Regions:   for every H1 pair, the boundary of the pixels we label as "enclosed" should be
                exactly the loop's cycle of edges.

Run with:  python verify_persistence.py
"""
from pathlib import Path
import time
import numpy as np
from scipy import ndimage as ndi
import gudhi

from watershed_segmentation import find_local_minima, compute_persistence_pairs
from h1_segmentation import build_cubical_filtration, compute_h1_persistence_pairs
from utils.segmentation import load_normalized_grayscale


# Pairs shorter than this are treated as noise from tied values and are not compared
PERSISTENCE_TOLERANCE = 1e-9


def keep_nonzero_pairs(pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    # Drops zero-length pairs and sorts the rest so two diagrams can be compared entry by entry
    nonzero = [(birth, death) for birth, death in pairs if (death - birth) > PERSISTENCE_TOLERANCE]
    return sorted(nonzero)


def diagrams_match(ours: list[tuple[float, float]], theirs: list[tuple[float, float]]) -> bool:
    if len(ours) != len(theirs): return False
    return bool(np.allclose(np.array(ours), np.array(theirs), atol=1e-9)) if ours else True


def our_h0_diagram(image: np.ndarray) -> list[tuple[float, float]]:
    coords, heights = find_local_minima(image)
    pairs = compute_persistence_pairs(image, coords, heights)
    return keep_nonzero_pairs([(birth, death) for birth, death, row, col in pairs])


def gudhi_h0_diagram(image: np.ndarray) -> list[tuple[float, float]]:
    # vertices=image puts one vertex per pixel. Edges join 4-neighbors and get the max of their
    # endpoints, which is exactly the filtration our union-find sweeps
    complex_ = gudhi.CubicalComplex(vertices=image)
    complex_.compute_persistence()
    pairs = complex_.persistence_intervals_in_dimension(0)

    # GUDHI reports the class that never dies with death = infinity. Our code reports it with
    # death = image.max(), so convert to match
    image_max = float(image.max())
    return keep_nonzero_pairs([
        (float(birth), image_max if np.isinf(death) else float(death))
        for birth, death in pairs
    ])


def our_h1_diagram(image: np.ndarray):
    cells = build_cubical_filtration(image)
    pairs = compute_h1_persistence_pairs(cells)
    diagram = keep_nonzero_pairs([(birth, death) for birth, death, _, _ in pairs])
    return diagram, pairs


def gudhi_h1_diagram(image: np.ndarray) -> list[tuple[float, float]]:
    # top_dimensional_cells=image puts one 2-cube per pixel. Lower cells get the min of the pixels
    # they touch, which is exactly the filtration build_cubical_filtration builds
    complex_ = gudhi.CubicalComplex(top_dimensional_cells=image)
    complex_.compute_persistence()
    pairs = complex_.persistence_intervals_in_dimension(1)
    return keep_nonzero_pairs([(float(birth), float(death)) for birth, death in pairs])


def dual_h1_diagram_from_h0(image: np.ndarray) -> list[tuple[float, float]]:
    # Flips the image upside down (-f), so bright regions become basins, and pads it with a border
    # lower than every pixel. Any basin that touches the image border then merges into the border
    # component, matching the fact that a region touching the border is not enclosed by a loop
    flipped = -image
    border_value = float(flipped.min()) - 1.0
    padded = np.pad(flipped, pad_width=1, mode="constant", constant_values=border_value)

    coords, heights = find_local_minima(padded)
    pairs = compute_persistence_pairs(padded, coords, heights)

    # An H0 pair (birth b', death d') of -f corresponds to an H1 pair (birth -d', death -b') of f.
    # The border component never dies, so it is skipped
    dual_pairs = []
    for birth, death, row, col in pairs:
        if birth == border_value: continue
        dual_pairs.append((-death, -birth))

    return keep_nonzero_pairs(dual_pairs)


def region_boundaries_match_cycles(pairs) -> bool:
    # For each loop, XORs together the 4 edges of every enclosed pixel. Interior edges cancel out
    # (each is shared by 2 enclosed pixels), leaving only the boundary of the region, which must be
    # the loop's cycle
    for birth, death, cycle_edges, region_pixels in pairs:
        region_boundary = set()
        for row, col in region_pixels:
            for edge in (
                ("edge_h", row, col),
                ("edge_h", row + 1, col),
                ("edge_v", row, col),
                ("edge_v", row, col + 1),
            ):
                region_boundary ^= {edge}

        if region_boundary != set(cycle_edges): return False

    return True


def make_ring_image() -> np.ndarray:
    # A bright square inside a dark ring on a medium background, which should give exactly one long
    # H1 bar: born at 0.2 (the ring closes), dying at 1.0 (the bright center fills in)
    image = np.full((15, 15), 0.5)
    image[3:12, 3:12] = 0.2
    image[5:10, 5:10] = 1.0
    return image


def build_test_images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed=0)
    test_images = {"ring": make_ring_image()}

    # Pure noise: lots of tiny features, which is a stress test for pairing logic
    for seed in range(3):
        test_images[f"noise_{seed}"] = np.random.default_rng(seed).random((18, 23))

    # Smoothed noise: a few large features, which looks more like a real image
    for seed in range(3):
        noise = rng.random((30, 26))
        test_images[f"smooth_{seed}"] = ndi.gaussian_filter(noise, sigma=2.0)

    # The real test images, shrunk so the pure-Python code runs quickly
    for image_path in sorted(Path("./test_images").glob("*.jpg")):
        test_images[image_path.stem] = load_normalized_grayscale(image_path, max_side=40)

    return test_images


def main() -> None:
    all_passed = True

    for name, image in build_test_images().items():
        start = time.perf_counter()

        h0_ours = our_h0_diagram(image)
        h0_gudhi = gudhi_h0_diagram(image)

        h1_ours, h1_pairs = our_h1_diagram(image)
        h1_gudhi = gudhi_h1_diagram(image)
        h1_dual = dual_h1_diagram_from_h0(image)

        checks = {
            "H0 vs GUDHI": diagrams_match(h0_ours, h0_gudhi),
            "H1 vs GUDHI": diagrams_match(h1_ours, h1_gudhi),
            "H1 vs dual H0": diagrams_match(h1_ours, h1_dual),
            "regions": region_boundaries_match_cycles(h1_pairs),
        }
        elapsed = time.perf_counter() - start

        status = "PASS" if all(checks.values()) else "FAIL"
        all_passed = all_passed and status == "PASS"

        details = ", ".join(f"{check}: {'ok' if passed else 'MISMATCH'}" for check, passed in checks.items())
        print(
            f"[{status}] {name:16s} {str(image.shape):10s} "
            f"#H0={len(h0_ours):3d} #H1={len(h1_ours):3d}  ({elapsed:.2f}s)  {details}"
        )

        if not checks["H0 vs GUDHI"]:
            print("    ours :", h0_ours[:5], "...")
            print("    gudhi:", h0_gudhi[:5], "...")
        if not checks["H1 vs GUDHI"]:
            print("    ours :", h1_ours[:5], "...")
            print("    gudhi:", h1_gudhi[:5], "...")

    print()
    print("All checks passed." if all_passed else "Some checks FAILED (see above).")


if __name__ == "__main__":
    main()
