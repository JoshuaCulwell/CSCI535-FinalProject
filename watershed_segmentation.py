from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import heapq

from utils.segmentation import (
    cardinal_neighbors,
    colorize_labels,
    load_normalized_grayscale,
    prepare_grayscale,
    process_dataset as process_dataset_with,
)


def find_local_minima(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Neighborhood comparison: computes the minimum intensity over each pixel and its 4 cardinal
    # neighbors (a "plus"-shaped window). Any pixel in image equal to that minimum is flagged in
    # minima_mask.
    # NOTE: this must use the same 4-connectivity as the union-find sweep below. With a full 3x3
    # window, a pixel could be lower than its 4 cardinal neighbors but not its diagonals. That pixel
    # starts a new component in the sweep without being recorded as a minimum, so its H0 class
    # would be lost.
    four_connectivity = ndi.generate_binary_structure(2, 1)
    minima_mask = image == ndi.minimum_filter(image, footprint=four_connectivity, mode="nearest")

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
    # operations nearly constant time.
    # Written as a loop rather than recursion: long parent chains can otherwise exceed
    # Python's recursion limit (1000) on larger images
    def find(x: int) -> int:
        while parent[x] != -1:
            # Path halving: point x at its grandparent (if it has one) before stepping up
            grandparent = parent[parent[x]]
            if grandparent != -1: parent[x] = grandparent

            x = parent[x]

        return x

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

        # Loops over the in-bounds 4 cardinal neighbors of pixel
        for n_row, n_col in cardinal_neighbors(row, col, height, width):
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

        # Iterate through the in-bounds cardinal neighbors of the lowest pixel
        for n_row, n_col in cardinal_neighbors(row, col, height, width):
            # Skip already visited pixels
            if visited[n_row, n_col]: continue

            # Update visited
            visited[n_row, n_col] = True

            # Assign the current region label to the neighbor as it enters the flooded region
            labels[n_row, n_col] = label

            # Adds the newly flooded pixel's height and coordinates so its own neighbors can be
            # explored once its elevation is reached
            heapq.heappush(heap, (float(image[n_row, n_col]), n_row, n_col, label))

    return labels

def segment_grayscale(
    gray: np.ndarray,
    min_persistence: float,
    verbose: bool = False,
) -> tuple[np.ndarray, list[tuple[float, float, int, int]]]:
    # The full H0 pipeline on an already prepared grayscale image. Returns both the region labels and
    # the persistence pairs, so later code (diagrams, barcodes, verification) can reuse the pairs
    if verbose: print("Finding local minima...")
    coords, heights = find_local_minima(gray)

    if verbose: print("Finding persistence pairs...")
    pairs = compute_persistence_pairs(gray, coords, heights)

    if verbose: print("Building markers from persistence pairs...")
    markers = build_markers_from_persistence(gray.shape, pairs, min_persistence)

    if verbose: print("Running watershed on grayscale image and markers...")
    labels = watershed(gray, markers=markers)

    if verbose: print("Done!")
    return labels, pairs


def segment_single_image_web(image: np.ndarray, min_persistence: float) -> np.ndarray:
    # Used by the web previewer: takes a raw image array and returns a colored segmentation
    gray = prepare_grayscale(image)
    labels, _ = segment_grayscale(gray, min_persistence)
    return colorize_labels(labels)


def segment_single_image(image_path: Path, min_persistence: float) -> np.ndarray:
    print("Creating grayscale image...")
    gray = load_normalized_grayscale(image_path)
    segmented_image, _ = segment_grayscale(gray, min_persistence, verbose=True)
    return segmented_image


def process_dataset(input_dir: str, output_dir: str, min_persistence: float = 0.1) -> None:
    process_dataset_with(
        input_dir,
        output_dir,
        segment_function=segment_single_image,
        segment_parameter=min_persistence,
        output_suffix="_seg",
    )


if __name__ == "__main__":
    process_dataset("./test_images", "./output", 0.13)
