"""
Copies and renders the figures the Results slides use into slides/figs/eval/.

Per dataset example it writes the original, the averaged ground truth, the best-scoring watershed
output for that image, and two covering charts: this image alone (<id>_chart.png) and the same chart
with the dataset average added as dashed lines (<id>_chart_avg.png), so a slide can reveal the
average on a second overlay. Also copies the covering explainer and a 4- vs 8-connectivity pair.

Run evaluate.py and covering_report.py first, then from the project root:
  venv/bin/python evaluation/slide_figures.py
"""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from covering_report import (BASELINE_KEY, H_ORDER, H_VALUE, MUTED, SAMPLES, STYLE, draw_lines,
                             key_for, legend_below, load, mean_by_key)
from evaluate import REPO_ROOT

OUT = REPO_ROOT / "slides" / "figs" / "eval"
EXAMPLES = {"bsds300": "2092", "weizmann1obj": "london_zoo3", "dibco2017": "6"}
CONNECTIVITY_PAIR = ("bsds300", "2092", "0.15")


def best_key(values: dict) -> str:
    return max((key_for(c, h) for c in (4, 8) for h in H_ORDER), key=lambda k: values[k])


def chart(values: dict, means: dict | None, n: int, path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    draw_lines(ax, values, "")
    ax.lines[-1].set_label("one region, this image")
    if means is not None:
        xs = [H_VALUE[h] for h in H_ORDER]
        for conn in (4, 8):
            st = STYLE[conn]
            ax.plot(xs, [100 * means[key_for(conn, h)] for h in H_ORDER], color=st["color"], lw=1.6,
                    ls="--", alpha=0.75, label=f"{conn}-conn., dataset average ({n})", zorder=2)
        ax.axhline(100 * means[BASELINE_KEY], color=MUTED, lw=1.2, ls=":", zorder=1,
                   label="one region, dataset average")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.16 if means is not None else 0.1, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(SAMPLES / "covering_explainer.png", OUT / "covering_explainer.png")
    ds, image_id, h = CONNECTIVITY_PAIR
    for conn in (4, 8):
        shutil.copy(SAMPLES / ds / image_id / "outputs" / f"ws_c{conn}_h{h}.png", OUT / f"conn_c{conn}.png")

    for ds, image_id in EXAMPLES.items():
        scores, _, _ = load(ds)
        means = mean_by_key(scores)
        folder = SAMPLES / ds / image_id
        shutil.copy(folder / "original.png", OUT / f"{ds}_original.png")
        shutil.copy(folder / "gt_average.png", OUT / f"{ds}_truth.png")
        best = best_key(scores[image_id])
        shutil.copy(folder / "outputs" / f"{best}.png", OUT / f"{ds}_best.png")
        chart(scores[image_id], None, len(scores), OUT / f"{ds}_chart.png")
        chart(scores[image_id], means, len(scores), OUT / f"{ds}_chart_avg.png")
        print(ds, image_id, "best:", best, f"{100 * scores[image_id][best]:.0f}%")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
