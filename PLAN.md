# CSCI 535 Final Project Plan: Image Segmentation with Persistence

**Track:** Option 2 (Applied)
**Team:** Joshua, Paul, Wyatt
**Last updated:** 2026-12-02

## Focus (decided 2026-12-02)

- **Main story: Otsu vs. watershed with persistence.** Both get covered in depth.
- **H1 (persistent loops) is on hold.** We include it only if it turns out to be interesting on the dataset we choose (see the H1 gate in Phase 2). Otherwise it gets at most one "extension" slide.

The idea that ties the talk together: **Otsu picks one threshold, which is one slice of the sublevel-set filtration. Persistence looks at every slice at once.** Otsu's regions are exactly the H0 components of one sublevel set. Watershed with persistence tracks how those components are born and merge across *all* thresholds, and keeps the ones that last. This turns Otsu from "the non-topology method" into the first step of the topology story.

## What the rubric requires

| Deliverable | Who | What gets graded |
|---|---|---|
| In-class presentation (full or half period) | Group | Clear structure, precise explanations, **visuals that build intuition** |
| One-page summary | Group | **Strictly 1 page.** Dataset, data processing (**filtration choices**), topological summaries (**diagrams/barcodes**), **domain insights** |
| Self-assessment (≤ 2 pages) | Each person | Your own contributions, each teammate's contributions, **sticking points and how you got past them** |
| Peer evaluations | Each person | One up / one down **with reasons**, for **every** presentation including ours |

The pitfall the instructor calls out for the Applied track: **explain what an H0 feature (and H1, if kept) means in your dataset**, not just in the math.

## Where the project stands

**Code**

| File | What it does | Status |
|---|---|---|
| `watershed_segmentation.py` | Our H0: union-find persistence, persistence-filtered markers, priority-flood watershed on **intensity** | Done, checked against GUDHI |
| `skimage_watershed_segmentation.py` | Library watershed on the **Sobel gradient**, with `h_minima` markers | Done, **not committed** |
| `otsu_segmentation.py` | Library Otsu / multi-Otsu, then connected-component labels | Done, **not committed** |
| `h1_segmentation.py` | Our H1: cubical boundary reduction, enclosed regions | Done, checked against GUDHI. **On hold** |
| `verify_persistence.py` | Checks H0 and H1 against GUDHI, plus the duality check | All pass |
| `web_app_previewer/server_comparison.py` | Four-panel previewer (H0, H1, skimage watershed, Otsu) | Done, **not committed** |

> **Commit these.** `git status` on `main` shows `otsu_segmentation.py`, `skimage_watershed_segmentation.py` and `web_app_previewer/server_comparison.py` as untracked. Commit c163428 ("Claude made more segmentations") didn't include them, so Paul and Wyatt don't have them yet.

**Slides** (`slides/main.tex`, Paul)

- **Done and solid:**
  - *What is segmentation* (including the motivating examples).
  - *Otsu:* a worked 3×3 example. The S(1), S(2), S(3) and S(7) scores check out, and so does the Θ(N + L) complexity.
  - *Watershed:* critical points, a boundary-tracing animation, and a persistence barcode. The synthetic image goes from 18 basins to 8 after persistence filtering. The section ends with complexity.
- **Still empty:** *Comparing/Contrasting* and *Results*. The subtitle is still the placeholder `subtitle`.
- `slides/main.pdf` is the old skeleton from Nov 25, so it needs recompiling. No LaTeX is installed in this environment, so compile in Overleaf or locally.

**One-page summary:** still only a compiled `main.pdf` (Nov 25) and `tda.sty`. **There's no `.tex` source in the repo.**

**Dataset:** still just two test images with no ground truth. **This is now the biggest blocker:** results, the comparison and the domain interpretation all depend on it.

## Slide issues to fix (found while reading `main.tex`)

1. **The watershed the slides describe isn't the one we run.**
   - The slides trace ridges upward from saddles on a "triangulation".
   - Our code and scikit-image **flood basins from markers** with a priority queue. This is the standard Meyer flooding algorithm.
   - The two produce the same basins, but the Results slides will show flooding output. Fix it one of two ways: add one slide saying "in practice we flood from markers, which gives the same basins as tracing ridges", or switch the explanation to flooding. The "water rising" language on the persistence slide already matches flooding.
2. **Connectivity isn't stated consistently.**
   - The saddle examples use a 3×3 (8-neighbor) window but talk about "edges of the triangulation" (6 neighbors).
   - Our code uses 4 neighbors.
   - Choose one connectivity, say it once, and keep the examples consistent with it.
3. **The Otsu section ends with "this does not use computational topology tools. So...".** Replace it with the bridge from the Focus section: Otsu = one sublevel set, and its regions = H0 at that threshold. Then show the **β0 curve** (number of components vs. threshold) with Otsu's threshold marked. It costs one slide, it's a real topology summary (a Betti curve; the Euler characteristic curve is named in the assignment), and it motivates persistence.
4. **The scripts that made the synthetic figures aren't in the repo.** These include the ridge image, the barcode and the sweep frames. Commit them (for example to `figures/`) so the numbers on the slides (18 → 8 basins, the bar from 32.33 to 33.33) can be reproduced.
5. **Optional, for the complexity slide.** Pixel values are 8-bit, so the watershed sort can be a counting sort at Θ(N + L), the same as Otsu. The interesting difference then isn't asymptotic speed. It's that Otsu looks only at the histogram, while watershed uses where the pixels are.

## Phases

### Phase 1: Correctness and cleanup ✅
- [x] H0 connectivity fix, shared preprocessing, refactor into `utils/`.
- [x] `verify_persistence.py`: H0 and H1 match GUDHI, and the duality check passes.
- [x] Pipelines return `(labels, pairs)`.
- [x] Library baselines: `skimage_watershed_segmentation.py` and `otsu_segmentation.py`, plus `server_comparison.py`.

### Phase 2: Dataset (blocker)
Choose **one** dataset with ground-truth masks, where Otsu and watershed **behave differently in ways you can explain**:

- **Recommended: nuclei microscopy** (for example, BBBC039 from the Broad Bioimage Benchmark Collection, or the Kaggle Data Science Bowl 2018 training set). Both have ground-truth masks; check the license before putting images on slides.
  - **Otsu** separates nuclei from background well, but **merges nuclei that touch** into one blob.
  - **Watershed with persistence** splits touching nuclei at the "neck" between them.
  - **Domain meaning:** one long H0 bar = one nucleus, and its persistence = how deep the dip between it and its neighbor is.
  - This is the textbook case where the two methods differ, and it gives a clear domain story.
- **Alternative: BSDS500** (natural images, human segmentations). It's more general, but the domain interpretation is weaker and both methods will score poorly.
- **Alternative: satellite imagery.** Water vs. land works for Otsu, and islands would give H1 something to do. Ground truth is harder to find.

Use 10–30 images.

**H1 gate.** Once the dataset is chosen, run `h1_segmentation.py` on about 5 images. Keep H1 only if its long bars line up with real objects, for example nuclei with bright rims, or islands. Otherwise it gets one slide at most ("extension: enclosed regions via H1, which is the max-tree by duality").

### Phase 3: Experiments and figures
Put everything in one rerunnable script (`make_figures.py`) that writes to `figures/`.

**Core (Otsu vs. watershed):**
- [ ] **Side-by-side segmentations** on 3–4 representative images: original, Otsu, our watershed, skimage watershed, ground truth. Pick a few where Otsu wins and a few where watershed wins.
- [ ] **Metrics against ground truth** for all methods over the whole dataset: `skimage.metrics.adapted_rand_error` and `variation_of_information`, plus per-object IoU / F1 if time allows. Give mean ± standard deviation in a table.
- [ ] **β0 curve with Otsu's threshold marked**, from slide issue 3. Compute β0(t) by labeling `gray <= t` for t in [0, 1].
- [ ] **Persistence barcode or diagram** for one real dataset image, with the cutoff line drawn. Show noise near the diagonal against the real features. This is required for the summary.
- [ ] **Number of regions vs. persistence cutoff** (a step plot). A long flat stretch means a natural scale. Use it to justify the cutoff instead of hard-coding 0.13.
- [ ] **Filtration choice: intensity vs. gradient.** Our watershed floods intensity, skimage floods the gradient. Show where each wins. This is the "filtration choices" item the summary needs.
- [ ] **Equivalence check, which also makes a good slide.** Run `h_minima` + skimage watershed on **intensity** with h = our cutoff. It should match our H0 output, apart from ties, because h-minima depth ("dynamics") is H0 persistence. This links the topology to the standard image-processing tool.

**Optional additions:**
- [ ] **Noise robustness.** Add Gaussian noise and compare. The Otsu threshold and the persistent bars barely move (by the stability theorem), but the number of raw local minima explodes.
- [ ] **A combined pipeline**, the standard nuclei recipe: Otsu foreground mask → distance transform → persistence-filtered watershed. It shows the two methods working together rather than competing.
- [ ] H1 figures, only if H1 passes the gate.

### Phase 4: Presentation
Sections already in `main.tex`, and what each still needs:
1. **What is image segmentation?** Done. Fill in the subtitle.
2. **Otsu.** Done. Replace the last line with the topology bridge and the β0 curve (issue 3).
3. **Watershed + persistence.** Done. Add the flooding/marker slide (issue 1), fix connectivity (issue 2), and optionally add the h-minima equivalence slide.
4. **Compare and contrast** (empty):
   - Histogram-only (Otsu) vs. spatial (watershed).
   - One threshold vs. all thresholds.
   - A summary table:

     | | Otsu | Watershed + persistence |
     |---|---|---|
     | Parameter | Number of classes | Persistence cutoff |
     | Complexity | Θ(N + L) | Θ(N log N) or Θ(N + L) |
     | Touching objects | Merges them | Splits them |
     | Noise | Barely moves the threshold | Many tiny basins until persistence filtering |
     | Uneven lighting | Fails | Copes |
5. **Results** (empty): dataset slide, side-by-side panels, metrics table, barcode, regions-vs-cutoff plot, intensity vs. gradient, failure cases.
6. **Domain interpretation and conclusion** (new): what a long bar means in the dataset, and when to use which method.

Decide on a full or half period, then do a timed rehearsal.

### Phase 5: One-page summary
Commit or recreate `main.tex` (only the PDF is in the repo). Contents:
- Dataset: 1–2 lines.
- Methods: Otsu, plus watershed on a sublevel-set filtration with 4-connectivity and the persistence cutoff rule.
- Filtration choice: intensity vs. gradient.
- One figure: image, barcode and segmentations.
- The metrics table.
- 2–3 sentences of domain interpretation: what H0 bars mean, and why Otsu merges objects.

Keep it to **one page**.

### Phase 6: Individual work (each person)
- [ ] Self-assessment, ≤ 2 pages. Joshua's running log is kept outside the repo. Sticking points so far:
  - The H0 connectivity mismatch, which lost 35 of 93 features.
  - Making the H1 filtration checkable against GUDHI.
  - Deciding to put H1 on hold.
- [ ] Peer evaluations during every presentation, one up / one down with reasons. Take notes live.

## Suggested split (adjust as needed)
- **Joshua (code):** commit the baselines, `make_figures.py`, metrics, the intensity vs. gradient and h-minima equivalence experiments, and the H1 gate.
- **Paul (slides):** slide issues 1–4, the Compare and Results sections once the figures exist, and the final compile.
- **Wyatt (data + summary):** choose and download the dataset, write the loader for images and ground-truth masks, own the one-page summary, and write the domain-interpretation slide.
- Everyone presents their own part, then a timed rehearsal together.

## Open questions
- When is the presentation, and is it a full or half period? This sets how much of Phase 3 is realistic.
- Which dataset? Nuclei is the recommendation.
