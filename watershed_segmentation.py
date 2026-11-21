from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage import io, color
import heapq
import matplotlib.pyplot as plt

def load_normalized_grayscale(image_path: Path) -> np.ndarray:
    #Read image
    raw = io.imread(image_path)
    
    #Converte to grayscale
    gray = color.rgb2gray(raw) if raw.ndim == 3 else raw.astype(np.float64)

    #Return normalized grayscale (0, 1)
    return (gray - gray.min()) / (np.ptp(gray) + 1e-12)

def find_local_minima(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Neighborhood comparison: computes the minimum intensity in each 3x3 window
    # Any pixel in image equal to that minimum is flagged in minima_mask
    minima_mask = image == ndi.minimum_filter(image, size=3, mode="nearest")

    # Ordering by birth height: np.argwhere(minima_mask) extracts (row, col) coordinates
    coords = np.argwhere(minima_mask)

    # If an image has no minima it returns empty arrays of matching shapes/dtypes
    if len(coords) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.float64)

    # Looks up each pixel's intensity as its birth height in sublevel-set filtration
    heights = image[coords[:, 0], coords[:, 1]]

    # Sorts from lowest to highest intensity. Lower minima are "older" because they appear
    # earlier as the threshold rises
    order = np.argsort(heights)

    return coords[order], heights[order]

def compute_persistence_pairs(
    image: np.ndarray,
    coords: np.ndarray,
    heights: np.ndarray
) -> list[tuple[float, float, int, int]]:
    # Counts how many local minima there are
    n_minima = len(coords)
    if n_minima == 0: return []

    height, width = image.shape

    # Implements path-compressed Union-Find over flattened pixel indices: 0 ... H*W - 1
    # -1 means not assigned yet
    parent = np.full(image.size, -1, dtype=np.int32)

    # Tracks which pixels have entered the current sublevel set: {x: f(x) <= a}
    # /Weather a pixel has ben visited ("activated") as the sublevel threshold rises
    active = np.zeros(image.size, dtype=bool)

    # Maps each connected component's root to the index of the oldest local minimum
    # (lowest birth height) contained within that component.
    # /It stores, for a component's root pixel, the index of the oldest local minimum
    # currently inside that connected component (-1 if none yet)
    comp_oldest_minima = np.full(image.size, -1, dtype=np.int32)

    # Initializes each minimum's death height to image.max() (fallback for if a minimum never
    # dies before the filtration finishes)
    death_heights = np.full(n_minima, float(image.max()), dtype=np.float64)

    # 2D grid initialized to -1, each minimum's sorted index 'idx' used to lookup if
    # (r, c) is a local minimum
    minima_id_map = np.full(image.shape, -1, dtype=np.int32)
    for idx, (r, c) in enumerate(coords): minima_id_map[r, c] = idx

    # Union-Find helper and pixel sweep order
    # Walks up parent pointers to find the root of pixel x's connected component
    # while apploying path halving (parent[x] = parent[parent[x]]), keeping Union-Find
    # operations nearly constant time
    def find(x: int) -> int:
        if parent[x] == -1: return x

        parent[x] = find(parent[x])
        return parent[x]

    # image.ravel() flattens the 2D image into 1D and np.argsort() returns pixel indices
    # sorted from lowest to highest intensity using a stable sort so ties are handled
    # deterministically
    flat_order = np.argsort(image.ravel(), kind="mergesort")

    # For each flattened pixel in ascending intensity order
    for pixel in flat_order:
        # Find pixel coordinates in image
        row, col = divmod(int(pixel), width)

        # Grab the pixel value
        value = float(image[row, col])

        #Marks pixel as part of the current sublevel set
        active[pixel] = True

        # Makes pixel its own Union-Find root initally
        parent[pixel] = -1

        # Looks up the minima id for the pixel. If it's a local minimum (minima_id != -1),
        # pixel's component starts out associated with a minimum minima_id
        minima_id = minima_id_map[row, col]
        if minima_id != -1: comp_oldest_minima[pixel] = minima_id

        # Loops over the 4 candinal neighbors of pixel
        for n_row, n_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            # Skip out of bound coordinates
            if not (0 <= n_row < height and 0 <= n_col < width): continue

            # Computes the flattened index and skips neighbor if it hasn't entered the sublevel set
            # yet (not active[neighbor])
            neighbor = n_row * width + n_col
            if not active[neighbor]: continue

            # Finds the connected component roots of pixel and neighbor
            root_a, root_b = find(pixel), find(neighbor)

            # If they share the same root, they are already connected, so nothing merges
            if root_a == root_b: continue

            # Grabs the oldest minima tracked at root_a and root_b
            minima_a, minima_b = comp_oldest_minima[root_a], comp_oldest_minima[root_b]

            # When 2 distinct minima occur:
            if minima_a != -1 and minima_b != -1 and minima_a != minima_b:
                # Compare birth heights of the minima. Because lower intensity means earlier birth
                # in sublevel-set filtration, the lower height is the "elder" minimum (survivor) and
                # the higher height is the younger minimum (dying)
                if heights[minima_a] <= heights[minima_b]:
                    survivor, dying = minima_a, minima_b
                else:
                    survivor, dying = minima_b, minima_a

                # Records the current pixel intensity (the saddle height) as the death height of the
                # younger minimum
                death_heights[dying] = value

            # When only 1 (or neither) side has a minimum yet:
            else:
                # Survivor is whichever minimum id is non-negative or is -1
                survivor = minima_a if minima_a != -1 else minima_b

            # Merges the two components
            parent[root_b] = root_a

            # Stores survivor on comp_oldest_minima[root_a] so the merged component's root continues
            # tracking the oldest surviving minimum
            comp_oldest_minima[root_a] = survivor

    # Builds and returns a list of (birth, death, row, col) tuples, one for each local minimum i from
    # 0 to n_minima - 1.
    return [
        (float(heights[i]), float(death_heights[i]), int(coords[i, 0]), int(coords[i, 1]))
        for i in range(n_minima)
    ]
            
def build_markers_from_persistence(
    shape: tuple[int, int],
    pairs: list[tuple[float, float, int, int]],
    min_persistence: float, # Persistence threshold
) -> np.ndarray:
    # Allocates in integer label grid of the same shape as image, filled with 0s. In scikit-image's
    # watershed, 0 marks unlabeled pixels that will be flooded into regions
    markers = np.zeros(shape, dtype=np.int32)

    # Initialize a counter for unique positive region IDs starting at 1 so every marker is distinct
    # from the background/unlabeled 0
    label_idx = 1

    # Iterates over birth/death pairs from compute_persistence_pairs
    for birth, death, row, col in pairs:
        # If the minimums persistence exceeds min_persistence threshold:
        if (death - birth) >= min_persistence:
            # The pixel at (row, col) gets label_idx.
            markers[row, col] = label_idx

            # Increment label_idx so each surviving minimum gets a unique label
            label_idx += 1

    # Returns the 2D markers array ready to seed watershed region growing
    return markers

def watershed(image: np.ndarray, markers: np.ndarray) -> np.ndarray:
    height, width = image.shape

    #Copies the marker grid so we don't mutate markers in place
    labels = markers.astype(np.int32, copy=True)

    # Tracks pixels that have already been claimed by a basin or queued as a seed so a pixel
    # is never pushed onto the heap multiple times
    visited = labels > 0

    heap: list[tuple[float, int, int, int]] = []

    # Finds every marker pixel (row, col) created by bild_markers_from_persistence
    seed_coords = np.argwhere(labels > 0)

    # Iterate over each marker pixel
    for row, col in seed_coords:
        row_int, col_int = int(row), int(col)

        # Seeds the priority queue with each marker's height coordinates, and region label. Putting
        # height first means heappop always extracts the lowest-elevation candidate pixel next 
        heapq.heappush(
            heap,
            (float(image[row_int, col_int]),
            row_int,
            col_int, 
            int(labels[row_int, col_int]))
        )

    # Repeatedly pulls the lowest pixel currently on the "wavefront"
    while heap:
        _, row, col, label = heapq.heappop(heap)

        # Iterate through cardinal neighbors of the lowest pixel
        for n_row, n_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            # Skip out of bounds pixels or already visited pixels
            if not (0 <= n_row < height and 0 <= n_col < width) or visited[n_row, n_col]: continue

            # Update visited
            visited[n_row, n_col] = True

            # Assign the current region label to the neighbor as it enters the flooded region
            labels[n_row, n_col] = label

            # Adds the newly flooded pixel's height and coordinates so its own neighbors can be
            # explored once its elevation is reached
            heapq.heappush(heap, (float(image[n_row, n_col]), n_row, n_col, label))

    return labels

def segment_single_image_web(image, min_persistence):
    gray = color.rgb2gray(image) if image.ndim == 3 else image.astype(np.float64)
    gray = (gray - gray.min()) / (np.ptp(gray) + 1e-12)

    coords, heights = find_local_minima(gray)
    pairs = compute_persistence_pairs(gray, coords, heights)
    markers = build_markers_from_persistence(gray.shape, pairs, min_persistence)
    labels = watershed(gray, markers=markers)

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

def segment_single_image(image_path: Path, min_persistence: float) -> np.ndarray:
    print("Creating grayscale image...")
    gray = load_normalized_grayscale(image_path)
    print("Finding local minima...")
    coords, heights = find_local_minima(gray)
    print("Finding persistence pairs...")
    pairs = compute_persistence_pairs(gray, coords, heights)
    print("Building markers form persistence pairs...")
    markers = build_markers_from_persistence(gray.shape, pairs, min_persistence)
    print("Running watershed on grayscale image and markers...")
    segmented_image = watershed(gray, markers=markers)
    print("Done!")
    return segmented_image

def save_viewable_segmentation(
    seg_path: Path,
    cmap_name: str = "tab20",
    zero_as_black: bool = True,
) -> Path:
    labels = io.imread(seg_path)
    unique_ids = np.unique(labels)

    mapped = np.searchsorted(unique_ids, labels)
    n_labels = max(len(unique_ids), 1)

    cmap = plt.get_cmap(cmap_name, n_labels)
    colors = (cmap(np.linspace(0.0, 1.0, n_labels))[:, :3] * 255).astype(np.uint8)

    rng = np.random.default_rng(seed=42)
    perm = rng.permutation(n_labels)
    colors = colors[perm]

    rgb = colors[mapped]

    if zero_as_black and 0 in unique_ids:
        rgb[labels == 0] = (0, 0, 0)

    out_path = seg_path.with_name(f"{seg_path.stem}_viewable.png")
    io.imsave(out_path, rgb, check_contrast=False)
    return out_path

def process_dataset(input_dir: str, output_dir: str, min_persistence: float = 0.1) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    for image_path in sorted(Path(input_dir).iterdir()):
        if image_path.suffix.lower() not in extensions: continue

        segments = segment_single_image(image_path, min_persistence=min_persistence)
        
        io.imsave(
            out_path / f"{image_path.stem}_seg.png",
            segments.astype(np.uint16),
            check_contrast=False,
        )
        save_viewable_segmentation(out_path / f"{image_path.stem}_seg.png")


if __name__ == "__main__":
    process_dataset("./test_images", "./output", 0.13)
