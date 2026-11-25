from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color
from skimage.transform import resize
from utils.segmentation import (
    load_normalized_grayscale,
    save_viewable_segmentation,
)


def build_cubical_filtration(image: np.ndarray) -> list[tuple[float, int, tuple[str, int, int], tuple[int, ...]]]:
    height, width = image.shape

    # Compute corner vertex values on an (H + 1, W + 1) grid by averaging neighboring pixels
    padded = np.pad(image, pad_width=1, mode="edge")
    vertex_values = np.zeros((height + 1, width + 1), dtype=np.float64)
    for row in range(height + 1):
        for col in range(width + 1):
            vertex_values[row, col] = float(np.mean(padded[row : row + 2, col : col + 2]))

    raw_cells = []
    filtration_lookup = {}

    # 0-cubes: grid corner vertices
    for row in range(height + 1):
        for col in range(width + 1):
            cell_id = ("vertex", row, col)
            value = float(vertex_values[row, col])
            raw_cells.append((value, 0, cell_id, []))
            filtration_lookup[cell_id] = value

    # 1-cubes: horizontal edges
    for row in range(height + 1):
        for col in range(width):
            cell_id = ("edge_h", row, col)
            left_vertex = ("vertex", row, col)
            right_vertex = ("vertex", row, col + 1)
            value = max(filtration_lookup[left_vertex], filtration_lookup[right_vertex])
            raw_cells.append((value, 1, cell_id, [left_vertex, right_vertex]))
            filtration_lookup[cell_id] = value

    # 1-cubes: vertical edges
    for row in range(height):
        for col in range(width + 1):
            cell_id = ("edge_v", row, col)
            top_vertex = ("vertex", row, col)
            bottom_vertex = ("vertex", row + 1, col)
            value = max(filtration_lookup[top_vertex], filtration_lookup[bottom_vertex])
            raw_cells.append((value, 1, cell_id, [top_vertex, bottom_vertex]))
            filtration_lookup[cell_id] = value

    # 2-cubes: pixel squares bounded by 4 edges
    for row in range(height):
        for col in range(width):
            cell_id = ("face", row, col)
            boundary_edges = [
                ("edge_h", row, col),      # top
                ("edge_h", row + 1, col),  # bottom
                ("edge_v", row, col),      # left
                ("edge_v", row, col + 1),  # right
            ]
            max_edge_value = max(filtration_lookup[edge] for edge in boundary_edges)
            value = max(float(image[row, col]), max_edge_value)
            raw_cells.append((value, 2, cell_id, boundary_edges))
            filtration_lookup[cell_id] = value

    # Sort by filtration value ascending, then dimension (0 -> 1 -> 2)
    raw_cells.sort(key=lambda cell: (cell[0], cell[1], cell[2]))

    # Convert boundary cell IDs into sorted integer indices
    index_lookup = {cell[2]: idx for idx, cell in enumerate(raw_cells)}
    sorted_cells = []
    for value, dimension, cell_id, boundary_ids in raw_cells:
        boundary_indices = tuple(sorted(index_lookup[b_id] for b_id in boundary_ids))
        sorted_cells.append((value, dimension, cell_id, boundary_indices))

    return sorted_cells


def compute_h1_persistence_pairs(
    cells: list[tuple[float, int, tuple[str, int, int], tuple[int, ...]]]
) -> list[tuple[float, float, list[tuple[str, int, int]]]]:
    if not cells:
        return []

    lowest_row_to_column = {}
    reduced_boundaries = {}
    column_origins = {}
    killed_edges = set()
    pairs = []

    max_height = max(cell[0] for cell in cells)

    # Standard Z_2 boundary matrix reduction (XOR on index sets)
    for col_idx, (value, dimension, cell_id, boundary_indices) in enumerate(cells):
        current_boundary = set(boundary_indices)
        origin_columns = {col_idx}

        while current_boundary:
            lowest_row = max(current_boundary)
            if lowest_row not in lowest_row_to_column:
                break

            partner_col = lowest_row_to_column[lowest_row]
            current_boundary ^= reduced_boundaries[partner_col]
            origin_columns ^= column_origins[partner_col]

        reduced_boundaries[col_idx] = current_boundary
        column_origins[col_idx] = origin_columns

        if current_boundary:
            lowest_row = max(current_boundary)
            lowest_row_to_column[lowest_row] = col_idx

            birth_value, birth_dimension, _, _ = cells[lowest_row]

            # A 2-cube (face) killing a 1-cube (edge) records a finite H1 loop
            if birth_dimension == 1 and dimension == 2:
                killed_edges.add(lowest_row)

                cycle_boundary = set()
                for idx in origin_columns:
                    for boundary_idx in cells[idx][3]:
                        if boundary_idx in cycle_boundary:
                            cycle_boundary.remove(boundary_idx)
                        else:
                            cycle_boundary.add(boundary_idx)

                cycle_edges = [
                    cells[idx][2]
                    for idx in sorted(cycle_boundary)
                    if cells[idx][1] == 1
                ]

                print(
                    "H1 pair:",
                    "birth =", birth_value,
                    "death =", value,
                    "persistence =", value - birth_value,
                    "cycle edges =", len(cycle_edges),
                )
                pairs.append((float(birth_value), float(value), cycle_edges))

    # Any 1-cube never killed by a 2-cube persists until the end of filtration
    for idx, (value, dimension, cell_id, _) in enumerate(cells):
        if dimension == 1 and idx not in killed_edges and idx not in lowest_row_to_column.values():
            pairs.append((float(value), float(max_height), [cell_id]))

    return pairs


def label_regions_from_h1_pairs(
    shape: tuple[int, int],
    pairs: list[tuple[float, float, list[tuple[str, int, int]]]],
    minimum_persistence: float,
) -> np.ndarray:
    height, width = shape
    labels = np.zeros((height, width), dtype=np.int32)
    current_label = 1

    for birth, death, cycle_edges in pairs:
        if (death - birth) < minimum_persistence:
            continue

        # Track horizontal and vertical edges that form this closed loop
        horizontal_walls = np.zeros((height + 1, width), dtype=bool)
        vertical_walls = np.zeros((height, width + 1), dtype=bool)

        for edge_type, row, col in cycle_edges:
            if edge_type == "edge_h":
                horizontal_walls[row, col] = True
            elif edge_type == "edge_v":
                vertical_walls[row, col] = True

        # Flood-fill from the outside of a 1-pixel padded grid to find enclosed pixels
        padded_height, padded_width = height + 2, width + 2
        visited_outside = np.zeros((padded_height, padded_width), dtype=bool)
        stack = [(0, 0)]
        visited_outside[0, 0] = True

        while stack:
            cur_r, cur_c = stack.pop()

            # Check up, down, left, right neighbors and block crossing any loop wall
            neighbors = [
                (cur_r - 1, cur_c, cur_r > 0 and 1 <= cur_c <= width and horizontal_walls[cur_r - 1, cur_c - 1]),
                (cur_r + 1, cur_c, cur_r <= height and 1 <= cur_c <= width and horizontal_walls[cur_r, cur_c - 1]),
                (cur_r, cur_c - 1, cur_c > 0 and 1 <= cur_r <= height and vertical_walls[cur_r - 1, cur_c - 1]),
                (cur_r, cur_c + 1, cur_c <= width and 1 <= cur_r <= height and vertical_walls[cur_r - 1, cur_c]),
            ]

            for next_r, next_c, is_blocked in neighbors:
                if not (0 <= next_r < padded_height and 0 <= next_c < padded_width):
                    continue
                if visited_outside[next_r, next_c] or is_blocked:
                    continue

                visited_outside[next_r, next_c] = True
                stack.append((next_r, next_c))

        enclosed_mask = ~visited_outside[1 : height + 1, 1 : width + 1]

        if np.any(enclosed_mask):
            labels[enclosed_mask] = current_label
            current_label += 1

    return labels

def segment_single_image_web(image, minimum_persistence):
    print("Making grayscale")
    gray = color.rgb2gray(image) if image.ndim == 3 else image.astype(np.float64)
    gray = (gray - gray.min()) / (np.ptp(gray) + 1e-12)

    print("Resizing")
    width, height = gray.shape
    print(width, height)
    scale = 128 / width if width > height else 128 / height
    new_size = (int(width * scale), int(height * scale))
    gray = resize(gray, output_shape=new_size, order=1, mode="reflect", anti_aliasing=True, preserve_range=True).astype(np.float64)

    print("Building cells")
    cells = build_cubical_filtration(gray)
    print("Computing pairs")
    pairs = compute_h1_persistence_pairs(cells)
    print("Making labels")
    labels = label_regions_from_h1_pairs(gray.shape, pairs, minimum_persistence)
    print("Creating new image")
    unique_ids = np.unique(labels)

    mapped = np.searchsorted(unique_ids, labels)
    n_labels = max(len(unique_ids), 1)

    cmap = plt.get_cmap("tab20", n_labels)
    colors = (cmap(np.linspace(0.0, 1.0, n_labels))[:, :3] * 255).astype(np.uint8)

    rng = np.random.default_rng(seed=42)
    perm = rng.permutation(n_labels)
    colors = colors[perm]

    rgb = colors[mapped]

    zero_as_black = False
    if zero_as_black and 0 in unique_ids:
        rgb[labels == 0] = (0, 0, 0)

    return rgb

def segment_single_image_h1(image_path: Path, minimum_persistence: float) -> np.ndarray:
    print("Creating grayscale image...")
    gray = load_normalized_grayscale(image_path)
    print("Building cubical filtration...")
    cells = build_cubical_filtration(gray)
    print("Finding H1 persistence pairs...")
    pairs = compute_h1_persistence_pairs(cells)
    print("Labeling regions from persistent H1 loops...")
    segmented_image = label_regions_from_h1_pairs(gray.shape, pairs, minimum_persistence)
    print("Done!")
    return segmented_image


def process_dataset_h1(input_directory: str, output_directory: str, minimum_persistence: float = 0.1) -> None:
    out_path = Path(output_directory)
    out_path.mkdir(parents=True, exist_ok=True)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    for image_path in sorted(Path(input_directory).iterdir()):
        if image_path.suffix.lower() not in extensions:
            continue

        segments = segment_single_image_h1(image_path, minimum_persistence=minimum_persistence)

        raw_output_path = out_path / f"{image_path.stem}_h1_seg.png"
        io.imsave(
            raw_output_path,
            segments.astype(np.uint16),
            check_contrast=False,
        )
        save_viewable_segmentation(raw_output_path)


if __name__ == "__main__":
    process_dataset_h1("./test_images", "./output_h1", 0.13)
