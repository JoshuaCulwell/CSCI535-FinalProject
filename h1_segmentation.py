from pathlib import Path
import numpy as np

from utils.segmentation import (
    colorize_labels,
    load_normalized_grayscale,
    prepare_grayscale,
    process_dataset as process_dataset_with,
)


# A cell's ID is (kind, row, col) with kind one of "vertex", "edge_h", "edge_v", "face".
# A filtration entry is (filtration value, dimension, cell ID, boundary cell indices)
CellId = tuple[str, int, int]
FiltrationCell = tuple[float, int, CellId, tuple[int, ...]]

# An H1 pair is (birth, death, cycle edges, enclosed pixels)
H1Pair = tuple[float, float, list[CellId], list[tuple[int, int]]]


def lowest_adjacent_pixel_value(
    image: np.ndarray,
    adjacent_pixels: list[tuple[int, int]],
) -> float:
    # A lower-dimensional cell (vertex or edge) touches up to 4 / 2 pixels. Drops the ones that fall
    # outside the image and returns the smallest intensity among the rest
    height, width = image.shape
    values = [
        float(image[row, col])
        for row, col in adjacent_pixels
        if 0 <= row < height and 0 <= col < width
    ]
    return min(values)


def build_cubical_filtration(image: np.ndarray) -> list[FiltrationCell]:
    # Builds the sublevel-set filtration of the image as a cubical complex using the standard
    # "T-construction" (top-cell construction), the same one GUDHI uses for top_dimensional_cells:
    #   - every pixel (row, col) is a 2-cube (a unit square "face") with value image[row, col]
    #   - every edge and vertex gets the smallest value of the pixels it touches
    # So the sublevel set {x : f(x) <= a} is exactly the union of the closed pixel squares with
    # intensity <= a. Each cell's value is <= the values of the cells it bounds, so every cell
    # enters the filtration no earlier than its boundary.
    height, width = image.shape
    raw_cells = []

    # 0-cubes: grid corner vertices on an (H + 1) x (W + 1) grid. Vertex (row, col) is the top-left
    # corner of pixel (row, col), and touches the 4 pixels around it
    for row in range(height + 1):
        for col in range(width + 1):
            cell_id = ("vertex", row, col)
            adjacent_pixels = [(row - 1, col - 1), (row - 1, col), (row, col - 1), (row, col)]
            value = lowest_adjacent_pixel_value(image, adjacent_pixels)
            raw_cells.append((value, 0, cell_id, []))

    # 1-cubes: horizontal edges. Edge_h (row, col) runs from vertex (row, col) to (row, col + 1)
    # and separates the pixel above it, (row - 1, col), from the pixel below it, (row, col)
    for row in range(height + 1):
        for col in range(width):
            cell_id = ("edge_h", row, col)
            left_vertex = ("vertex", row, col)
            right_vertex = ("vertex", row, col + 1)
            value = lowest_adjacent_pixel_value(image, [(row - 1, col), (row, col)])
            raw_cells.append((value, 1, cell_id, [left_vertex, right_vertex]))

    # 1-cubes: vertical edges. Edge_v (row, col) runs from vertex (row, col) to (row + 1, col)
    # and separates the pixel to its left, (row, col - 1), from the pixel to its right, (row, col)
    for row in range(height):
        for col in range(width + 1):
            cell_id = ("edge_v", row, col)
            top_vertex = ("vertex", row, col)
            bottom_vertex = ("vertex", row + 1, col)
            value = lowest_adjacent_pixel_value(image, [(row, col - 1), (row, col)])
            raw_cells.append((value, 1, cell_id, [top_vertex, bottom_vertex]))

    # 2-cubes: pixel squares bounded by 4 edges. Their value is just the pixel intensity
    for row in range(height):
        for col in range(width):
            cell_id = ("face", row, col)
            boundary_edges = [
                ("edge_h", row, col),      # top
                ("edge_h", row + 1, col),  # bottom
                ("edge_v", row, col),      # left
                ("edge_v", row, col + 1),  # right
            ]
            value = float(image[row, col])
            raw_cells.append((value, 2, cell_id, boundary_edges))

    # Sort by filtration value ascending, then dimension (0 -> 1 -> 2) so that when values tie, a
    # cell's boundary still comes before the cell itself
    raw_cells.sort(key=lambda cell: (cell[0], cell[1], cell[2]))

    # Convert boundary cell IDs into sorted integer indices (positions in the sorted filtration)
    index_lookup = {cell[2]: idx for idx, cell in enumerate(raw_cells)}
    sorted_cells = []
    for value, dimension, cell_id, boundary_ids in raw_cells:
        boundary_indices = tuple(sorted(index_lookup[b_id] for b_id in boundary_ids))
        sorted_cells.append((value, dimension, cell_id, boundary_indices))

    return sorted_cells


def compute_h1_persistence_pairs(cells: list[FiltrationCell]) -> list[H1Pair]:
    # Standard Z_2 boundary matrix reduction. Each column is a cell's boundary, stored as the set of
    # row indices with a 1 in them. Adding two columns over Z_2 is the symmetric difference (XOR) of
    # the two sets.
    if not cells: return []

    # Maps a pivot ("lowest one", the largest row index in a reduced column) to the column that owns it
    lowest_row_to_column = {}

    # The reduced boundary of every column processed so far (the R in R = D * V)
    reduced_boundaries = {}

    # Which original columns were added together to make each reduced column (the column of V).
    # For a face column this is a set of faces, a 2-chain, whose boundary is the reduced column
    column_origins = {}

    pairs = []

    for col_idx, (value, dimension, cell_id, boundary_indices) in enumerate(cells):
        current_boundary = set(boundary_indices)
        origin_columns = {col_idx}

        # Keeps adding earlier columns with the same pivot until this column's pivot is new or the
        # column is empty
        while current_boundary:
            lowest_row = max(current_boundary)
            if lowest_row not in lowest_row_to_column: break

            partner_col = lowest_row_to_column[lowest_row]
            current_boundary ^= reduced_boundaries[partner_col]
            origin_columns ^= column_origins[partner_col]

        reduced_boundaries[col_idx] = current_boundary
        column_origins[col_idx] = origin_columns

        # An empty reduced column means this cell creates a new class (a "birth"); there is nothing
        # more to do until some later cell kills it
        if not current_boundary: continue

        # Otherwise this cell kills the class that was born at the pivot cell
        lowest_row = max(current_boundary)
        lowest_row_to_column[lowest_row] = col_idx
        birth_value, birth_dimension, _, _ = cells[lowest_row]

        # A 2-cube (face) killing a 1-cube (edge) closes off an H1 loop. (Edges killing vertices are
        # H0 merges, which watershed_segmentation.py already handles.)
        if not (birth_dimension == 1 and dimension == 2): continue

        # The reduced column is a cycle of edges that represents the loop that just died
        cycle_edges = [cells[idx][2] for idx in sorted(current_boundary)]

        # The origin columns are the faces (pixels) whose combined boundary is exactly that cycle.
        # The image grid is contractible (it has no 2D voids), so this 2-chain is the one and only
        # region that the loop encloses. These are the pixels the loop "segments"
        region_pixels = [
            (cells[idx][2][1], cells[idx][2][2])
            for idx in sorted(origin_columns)
        ]

        pairs.append((float(birth_value), float(value), cycle_edges, region_pixels))

    # No "essential" (never-dying) H1 classes need handling: the full image grid is contractible, so
    # by the end of the filtration every loop has been filled in by faces
    return pairs


def label_regions_from_h1_pairs(
    shape: tuple[int, int],
    pairs: list[H1Pair],
    min_persistence: float,
) -> np.ndarray:
    # 0 means "not inside any persistent loop"
    labels = np.zeros(shape, dtype=np.int32)

    # Keeps only the loops that persist for at least min_persistence
    persistent_pairs = [pair for pair in pairs if (pair[1] - pair[0]) >= min_persistence]

    # Loops can be nested (a bright spot inside a bright region inside a dark ring). Painting the
    # biggest regions first and the smallest last means an inner region overwrites the part of its
    # outer region that it covers, so both stay visible
    persistent_pairs.sort(key=lambda pair: len(pair[3]), reverse=True)

    current_label = 1
    for birth, death, cycle_edges, region_pixels in persistent_pairs:
        for row, col in region_pixels:
            labels[row, col] = current_label

        current_label += 1

    return labels


def segment_grayscale(
    gray: np.ndarray,
    min_persistence: float,
    verbose: bool = False,
) -> tuple[np.ndarray, list[H1Pair]]:
    # The full H1 pipeline on an already prepared grayscale image. Returns both the region labels and
    # the persistence pairs, so later code (diagrams, barcodes, verification) can reuse the pairs
    if verbose: print("Building cubical filtration...")
    cells = build_cubical_filtration(gray)

    if verbose: print("Finding H1 persistence pairs...")
    pairs = compute_h1_persistence_pairs(cells)

    if verbose: print("Labeling regions from persistent H1 loops...")
    labels = label_regions_from_h1_pairs(gray.shape, pairs, min_persistence)

    if verbose: print("Done!")
    return labels, pairs


def segment_single_image_web(image: np.ndarray, min_persistence: float) -> np.ndarray:
    # Used by the web previewer: takes a raw image array and returns a colored segmentation
    gray = prepare_grayscale(image)
    labels, _ = segment_grayscale(gray, min_persistence)
    return colorize_labels(labels)


def segment_single_image_h1(image_path: Path, min_persistence: float) -> np.ndarray:
    print("Creating grayscale image...")
    gray = load_normalized_grayscale(image_path)
    segmented_image, _ = segment_grayscale(gray, min_persistence, verbose=True)
    return segmented_image


def process_dataset_h1(input_dir: str, output_dir: str, min_persistence: float = 0.1) -> None:
    process_dataset_with(
        input_dir,
        output_dir,
        segment_function=segment_single_image_h1,
        segment_parameter=min_persistence,
        output_suffix="_h1_seg",
    )


if __name__ == "__main__":
    process_dataset_h1("./test_images", "./output_h1", 0.13)
