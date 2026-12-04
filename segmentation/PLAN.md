# Segmentation Pipeline Plan

**Goal:** one script that runs every image in a folder through 5 segmentation methods and saves colored PNG previews. The watershed methods that use persistence are run once for each threshold in a list.

**Rule:** use library functions (scikit-image, NumPy). Our own code only loads images, loops over the dataset and saves PNGs. The earlier hand-written persistence code stays in `old_stuff/`.

## Decisions so far

| Question | Decision |
|---|---|
| What watershed floods | **Raw grayscale intensity**, normalized to [0, 1]. This is the sublevel-set filtration the slides describe, and it keeps thresholds comparable across images. |
| Dataset | **Not chosen yet.** The loader takes any folder of images, and ground-truth support can be added later. |
| Otsu | **Multi-Otsu with `n_classes` classes, as in Otsu (1979).** Output is the class map, with **no connected components**. |
| Outputs | **Colored PNG previews only.** No `.npy` files or CSV for now. |
| Connectivity | **4 and 8 only.** The book's 6-neighbor triangulation was rejected because it favours one diagonal direction. |

## The 5 methods

`c` is the connectivity: `1` means 4 neighbors and `2` means 8 neighbors. `h` is the persistence threshold.

| # | Name | Markers | Flooding |
|---|---|---|---|
| 1 | Watershed, 4-conn | Every local minimum: `label(local_minima(gray, connectivity=1), connectivity=1)` | `watershed(gray, markers, connectivity=1)` |
| 2 | Watershed, 8-conn | Same with `connectivity=2` | `watershed(gray, markers, connectivity=2)` |
| 3 | Persistent watershed, 4-conn, for each `h` | `persistent_markers(gray, 1, h)` (see below) | `watershed(gray, markers, connectivity=1)` |
| 4 | Persistent watershed, 8-conn, for each `h` | `persistent_markers(gray, 2, h)` | `watershed(gray, markers, connectivity=2)` |
| 5 | Multi-Otsu | `t = threshold_multiotsu(gray, classes=n)` | `class_map = np.digitize(gray, bins=t, right=True)` |

The libraries used are `skimage.segmentation.watershed`, `skimage.morphology.local_minima` and `reconstruction`, `skimage.measure.label`, `skimage.filters.threshold_multiotsu`, and `scipy.ndimage.generate_binary_structure` for the footprints.

**How the persistence markers work.** The *dynamic* (depth) of a minimum is how far the water has to rise before its basin merges with a deeper basin. That is its H0 persistence in the sublevel-set filtration. `persistent_markers` finds the basins whose minimum has persistence > h, using library calls only:
1. Fill every basin shallower than h: `filled = reconstruction(gray + h, gray, method="erosion")`. This is the h-minima transform.
2. Each basin deeper than h becomes one flat plateau, which is a regional minimum of `filled`. Label the plateaus with `label(local_minima(filled))`.
3. Give each original local minimum of `gray` the label of the plateau it sits in.

The global minimum never dies, so it is always kept.

**Why not `skimage.morphology.h_minima`.** It returns only the lowest pixels of each deep basin. When two separate pixels in the same basin share that lowest value, it reports two markers, but persistence counts one basin. Ties like this are common in 8-bit images. Checked on both test images with both connectivities:
- On the float images, `h_minima` over-counted at h = 0.02 and 0.05 (for example 5163 vs 5134), and by up to 2 at h = 0.1.
- On uint8 versions, it over-counted in every case (for example 5542 vs 4825).
- `persistent_markers` matched GUDHI's count of H0 bars with persistence > h **exactly in all 24 cases**. For this comparison, `CubicalComplex(vertices=...)` gives 4-connectivity and `CubicalComplex(top_dimensional_cells=...)` gives 8-connectivity.

**How this compares to Edelsbrunner & Harer, §IX.3 "Persistence for Image Segmentation" (published edition).**

What the book does:
- **Domain.** There is one vertex per pixel center, connected into "a triangulation", which the book doesn't specify further. A dummy vertex is added so the surface becomes a sphere, which means border pixels have no special case. Every pixel value is assumed to be distinct.
- **Classifying vertices** by their *upper link*:
  - minimum: the upper link is the whole link
  - maximum: the upper link is empty
  - k-fold saddle: the upper link has k+1 components
  - regular: a 0-fold saddle
- **Watershed Algorithm.** Sweep from the lowest vertex to the highest:
  - (1) At a saddle, mark the edge to the highest vertex in each component of its upper link.
  - (2) At a regular vertex with an incoming marked edge, mark the edge to the highest vertex in its upper link.
  - (3) Mark each maximum.

  The marked paths are approximations of the ascending 1-manifolds of the saddles. They cut the surface into **one open disk per minimum**. The output is a set of boundary lines. Pixels are not assigned to regions.
- **Simplification.** Persistence pairs are cancelled in order of increasing persistence until a chosen threshold:
  - **Minimum–saddle pair:** remove the watershed line that starts at the saddle. This merges the region of the minimum into the older region.
  - **Saddle–maximum pair:** remove a dangling line. This doesn't change the regions.
  - So only H0 persistence (minimum–saddle pairs) changes which regions exist.

How the scikit-image version compares:

| | Book | Plan (scikit-image) | Same? |
|---|---|---|---|
| Regions before clean-up | One per minimum | One per local minimum (one per minimum blob, since plateaus can happen) | ✓ apart from ties |
| Which regions survive | Minima whose min–saddle persistence is above the threshold | `persistent_markers` keeps basins with persistence > h | ✓ (checked against GUDHI) |
| Neighbors | Triangulation, so 6 neighbors on a regular grid | 4 or 8 | ✗ (by choice, see below) |
| How boundaries are found | Trace upward from saddles along the "highest upper-link vertex" | Meyer flooding with a priority queue | ✗ different algorithm |
| Output | Marked boundary lines | Every pixel labeled (`watershed_line=True` gives 0-labeled boundary pixels) | Close with `watershed_line=True` |
| Merged region after clean-up | Exactly the union of the two original basins | Re-flooding from the surviving markers. Pixels of a removed basin that lie above its second-lowest saddle can go to a neighbor other than its merge partner | ✗ boundaries can shift slightly |
| Ties and borders | Distinct values assumed, dummy vertex | Ties broken by queue order, real image border | ✗ edge cases |

In short:
- **Same:** the number of regions and which minima survive. This is the topology, so the barcode, the persistence cutoff and the region counts carry over directly.
- **Different:** exactly where the boundary lines land. Tracing from saddles and flooding agree for a smooth Morse function, because both give the ascending manifolds of the saddles. On pixel grids they can differ by a few pixels, and after merging the re-flooded boundaries can differ further.
- **On the slides:** the slides describe the book's algorithm, so say in one line that our results use flooding, which produces the same regions in the continuous limit.

**Why not the book's 6 neighbors.** A triangulation of the pixel grid has to cut every square along the same diagonal, so each pixel gets only one diagonal pair of neighbors (for example up-right and down-left). Boundaries then favour that one direction over the other. We use the symmetric 4- and 8-neighbor versions instead and accept that neither is a triangulation.

**Connectivity gotchas.** All three of these must use the same connectivity, or the 4-conn and 8-conn variants quietly mix:
- `reconstruction` defaults to **8-connectivity** (a full 3×3 footprint). The 4-conn variants have to pass a cross footprint: `generate_binary_structure(2, 1)`. `local_minima` takes `connectivity` directly.
- `label` has to be given the same connectivity.
- Methods 1 and 2 build their markers explicitly. Calling `watershed(gray)` with no markers would leave the choice of minima to skimage's defaults.

**How the library Otsu relates to Otsu (1979).** "A Threshold Selection Method from Gray-Level Histograms" (IEEE Trans. SMC 9(1):62–66) picks the thresholds that maximize the between-class variance σ_B² of the gray-level histogram, and the paper also describes extending this to multiple thresholds.
- `threshold_multiotsu` cites Liao, Chen and Chung (2001), "A fast algorithm for multilevel thresholding". That algorithm maximizes the same criterion with an exhaustive search sped up by lookup tables. It drops the constant term μ_T², which doesn't change which thresholds win, so it returns the global optimum and not an approximation.
- With `classes=2` it gives the same threshold as `threshold_otsu`: both return 102 on `data.camera()`.
- In the paper, class C0 holds levels 1..k, so a pixel equal to the threshold belongs to the **lower** class. That's why method 5 uses `right=True`. The default `np.digitize` would put it in the upper class.
- Float images are binned into 256 bins (`nbins=256`), which matches the paper's L = 256 levels for 8-bit images.

Otsu looks only at the histogram, so it has no connectivity and no threshold list. It runs once per image.

## File layout

```
segmentation/
  PLAN.md
  methods.py        # the 5 functions above, each returning an int label/class array
  io_utils.py       # load_gray(path) -> float [0,1] array; save_preview(...)
  run_pipeline.py   # CLI: loops over images × methods × thresholds
  web_previewer.py  # Flask app: upload/paste an image, see all 5 methods side by side
  output/           # gitignored
    <image_stem>/
      original.png
      ws_c4.png
      ws_c8.png
      ws_c4_h0.05.png, ws_c4_h0.1.png, ...
      ws_c8_h0.05.png, ws_c8_h0.1.png, ...
      otsu_k3.png
```

Example run:

```bash
python segmentation/run_pipeline.py --input data/images --output segmentation/output --thresholds 0.02 0.05 0.1 0.2 --otsu-classes 3
```

## Steps

1. **`io_utils.py`**
   - `load_gray`: `io.imread` → drop alpha → `rgb2gray` → normalize to [0, 1]. Optionally downscale with `--max-side`.
   - `save_preview`, two styles:
     - **Watershed:** each region is filled with its own random color (`region_rgb`, with a fixed seed). A fixed colormap would give neighbouring regions nearly the same color, because neighbouring regions often have consecutive labels.
     - **Otsu:** a fixed colormap with one color per class, for example `viridis` with `n` levels.
2. **`methods.py`**: three small functions:
   - `watershed_all_minima(gray, connectivity)`
   - `watershed_persistent(gray, connectivity, h)`
   - `multi_otsu(gray, n_classes)`

   Each one is a few lines of library calls.
3. **`run_pipeline.py`**: uses `argparse` with `--input`, `--output`, `--thresholds` (a list of floats), `--otsu-classes` and `--max-side`. It loops over images, runs methods 1, 2 and 5 once, and runs methods 3 and 4 once per threshold. Each run prints the region count, which makes it easy to check that a larger `h` gives fewer regions.
4. **Sanity checks**, run on 1–2 images from `old_stuff/test_images/`:
   - The region count should not increase as `h` increases.
   - With a tiny `h`, the region count should match the all-minima version (methods 1 and 2).
   - The number of persistence markers should equal GUDHI's count of H0 bars with persistence > `h`. ✅ Done: exact match in all 24 cases.

**Web previewer:** run `venv/bin/python segmentation/web_previewer.py` and open http://127.0.0.1:5000.
- It works like `old_stuff/web_app_previewer/server_comparison.py`: choose or paste an image, set h for each persistent panel and the number of Otsu classes, then click Segment.
- Watershed panels fill each region with its own random color over the original image, and a slider sets how strongly the overlay shows.
- Max side defaults to 512 px. An Invert checkbox flips the image for bright objects on a dark background.
- Otsu is capped at 5 classes, because each extra class makes the exhaustive search about 100× slower.

## Open questions

- **Dataset:** which one, and where does it live? Does it need preprocessing? For example, nuclei images are bright on dark, so they might need `1 - gray` for the nuclei to become basins.
- **Default threshold list:** something like `0.01 0.02 0.05 0.1 0.2` on the [0, 1] scale?
- **Default `n_classes` for Otsu:** 2 is classic Otsu, 3 or more is multi-level.
- **Downscaling:** the library code is fast, so full resolution is fine unless the images are huge. Keep `--max-side` off by default?
