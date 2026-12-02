# CSCI 535 Final Project Plan: Image Segmentation with Persistence

**Track:** Option 2 (Applied)
**Team:** Joshua, Paul, Wyatt

## What the rubric requires

| Deliverable | Who | What gets graded |
|---|---|---|
| In-class presentation (full or half period) | Group | Clear structure, precise explanations, **visuals that build intuition** |
| One-page summary | Group | **Strictly 1 page.** Dataset, data processing (**filtration choices**), topological summaries (**diagrams/barcodes**), **domain insights** |
| Self-assessment (≤ 2 pages) | Each person | Your own contributions, each teammate's contributions, **sticking points and how you got past them** |
| Peer evaluations | Each person | One up / one down **with reasons**, for **every** presentation including ours |

The pitfall the instructor calls out for the Applied track: **explain what an H0 feature and an H1 feature mean in your dataset**, not just in the math.

## Where the project stands

**Done**
- `watershed_segmentation.py` (H0): sublevel-set persistence of local minima with union-find and the elder rule, persistence-thresholded markers, then a priority-flood watershed.
- `h1_segmentation.py` (H1): cubical filtration, Z/2 boundary-matrix reduction, cycle representatives, and a flood fill that labels the pixels each persistent loop encloses.
- A Flask previewer (`web_app_previewer/`) for comparing H0 and H1 side by side.
- Skeletons: slides (four empty section headers) and a one-page summary (only the compiled PDF and `tda.sty` are in the repo, **no `.tex` source**).

**Missing (in rough priority order)**
1. A real dataset. There are only two test images, and neither has ground truth.
2. Persistence diagrams and barcodes. The rubric names them explicitly, and nothing plots them yet.
3. A check that the computed diagrams are correct.
4. Quantitative results: metrics, a parameter sweep, a baseline.
5. A domain interpretation of H0 and H1.
6. All the written and presented content.

## Things found while reading the code

Fix these first, because the results rest on them.

1. **The connectivity doesn't match in H0** (`watershed_segmentation.py:17`). `ndi.minimum_filter(size=3)` finds minima over 8 neighbors, but union-find and the watershed both use 4 neighbors. A pixel can be a 4-neighbor local minimum without being an 8-neighbor one. Its component then starts with no minimum ID, and that H0 class is never recorded. Fix: use `footprint=ndi.generate_binary_structure(2, 1)`, or skip `find_local_minima` and treat every pixel that starts a new component during the sweep as a birth.
2. **Fixed resize to (125, 128)** (`utils/segmentation.py:20`). This stretches every image. The web path for H1 keeps the aspect ratio, the batch path doesn't, and the web path for H0 doesn't resize at all, so the three pipelines see different inputs. Choose one preprocessing function and use it everywhere.
3. **The H1 region labeling can be simpler and exact.** `column_origins[col]` is already the set of faces (the 2-chain) whose boundary is the loop. The grid is contractible (H2 = 0), so that chain *is* the enclosed region. You can label those faces directly and drop the flood fill. Also, the `cycle_boundary` rebuild duplicates `reduced_boundaries[col]`.
4. **Performance of the H1 code.** `lowest_row_to_column.values()` is scanned once per edge in the essential-class loop, which costs O(n²). On a full rectangle that loop should produce no essential H1 at all, so it can probably be removed. The `print` for every pair will also flood the output. For larger images, add the clearing/twist optimization, or compute the diagram with GUDHI and use your own code only for the representatives.
5. **Nested H1 regions** overwrite each other in pair order, not by persistence. Decide on a rule (for example, the most persistent region wins, or the innermost wins) and state it.
6. **Filtration choice: intensity or gradient.** Both methods filter raw intensity, so H0 finds *dark blobs* and H1 (sublevel) finds *bright blobs ringed by darker pixels*. Classic watershed runs on the **gradient magnitude** (`skimage.filters.sobel`), so that region boundaries fall on edges. Try both. The comparison is a good results slide, and it is exactly the "filtration choices" the summary has to cover.

## Phases

### Phase 1: Correctness and cleanup
- [x] Fix items 1–2 above (connectivity, a shared preprocessing function).
- [x] **Check the diagrams against a library** (`verify_persistence.py`). `pip install gudhi`, build `gudhi.CubicalComplex(top_dimensional_cells=img)`, and compare its H0 and H1 diagrams with ours on small random images. Mismatches will most likely come from the vertex/top-cell construction or 4- vs 8-connectivity. Write up whatever you find. It is a good sticking point for the self-assessments.
- [x] Optional theory check that also makes a good slide: by Alexander duality, the sublevel-set H1 of `f` should match the superlevel-set H0 (that is, H0 of `-f`) with the dual connectivity. Confirm it numerically.
- [x] Have both pipelines return `(labels, pairs)` so plotting and metrics can reuse the pairs.

### Phase 2: Dataset
Choose **one** dataset with ground truth, so the domain story and the metrics both work:
- **BSDS500** (Berkeley Segmentation Dataset): natural images like the elephants, with human segmentations. This is the standard benchmark.
- **Cell or nuclei microscopy** (for example, Kaggle Data Science Bowl 2018 or the Broad BBBC sets). This one is strongest for domain interpretation: an H0 component is a nucleus, and an H1 loop is a cell membrane around a cytoplasm.
- **Satellite imagery** (continuing from `satellite_coast.jpg`): an H0 component is a lake or dark land parcel, and an H1 loop is an island or other enclosed region.

Use 10–30 images. Pure Python at 128 px is slow, so more images only help after the speedups.

### Phase 3: Experiments and figures
- [ ] **Persistence diagrams and barcodes** for H0 and H1 on two or three representative images, with the threshold line drawn. Show the gap between noise near the diagonal and real features. It is the core visual for both the slides and the summary.
- [ ] **Number of segments vs. persistence threshold** (a step plot). A long flat stretch means a natural scale. Use it to justify the threshold instead of hard-coding 0.13.
- [ ] **A rule for choosing the threshold automatically**, such as the largest gap in sorted persistence values. Compare it with the best fixed threshold.
- [ ] **Metrics against ground truth**: `skimage.metrics.adapted_rand_error` and `variation_of_information`, plus IoU or boundary F-score if time allows.
- [ ] **Baselines**: skimage watershed with `h_minima` markers (this is mathematically the same idea, known as "dynamics", which is a good point to make), Otsu threshold, and SLIC or Felzenszwalb. These show where topology helps and where it doesn't.
- [ ] **Intensity vs. gradient filtration** (from item 6).
- [ ] **Robustness**: add Gaussian noise and show that the diagrams change only slightly (the stability theorem: bottleneck distance ≤ ‖f − g‖∞), while the segment count from naive local minima explodes.
- [ ] Save every figure to `figures/` from one script (`make_figures.py`) so it can be rerun.

### Phase 4: Presentation
Fill in the existing sections of `slides.tex`, and add one theory section before "Algorithms":
1. **What is image segmentation?** The task, with the image shown as a height function or terrain.
2. **Topology background**: sublevel-set filtrations on a cubical complex, H0/H1, the elder rule, persistence diagrams, and stability. Use an animated or stepped threshold on a small image.
3. **Algorithms**: H0 = union-find plus marker watershed. H1 = boundary reduction, with the loop representative giving a region. One diagram each.
4. **Compare and contrast**: H0 finds basins (it partitions the whole image), and H1 finds enclosed regions (it labels only part of it). Also cover complexity, duality, and when each method wins.
5. **Results**: diagrams, the threshold sweep, metrics against baselines, the noise test, and failure cases.
6. **Domain interpretation and conclusion**: say what a long bar *means* in the chosen dataset.

Decide early on a full or half period, then do a timed rehearsal.

### Phase 5: One-page summary
Recreate or commit `main.tex` (only the PDF is in the repo). Structure: dataset (1–2 lines), method and filtration choices (cubical complex, sublevel sets of intensity or gradient, 4-connectivity, threshold rule), one figure (image, diagram, segmentation), a metrics table, and 2–3 sentences of domain interpretation. Keep it to one page.

### Phase 6: Individual work (each person)
- [ ] Self-assessment, ≤ 2 pages. Start a running log **now** of who did what and what got stuck. Candidates so far: the connectivity mismatch, the cost of boundary reduction in Python, and building the cubical filtration and turning loop representatives into regions.
- [ ] Peer evaluations during every presentation, one up / one down with reasons. Take notes live.

## Suggested split (adjust as needed)
- **Person A:** H0 fixes, GUDHI check, baselines and metrics.
- **Person B:** H1 cleanup and speedups, duality check, noise and robustness experiment.
- **Person C:** Dataset loading, the figure script (diagrams, barcodes, sweeps), and owning the slides and summary layout.
- Everyone writes the slides for their own part.
