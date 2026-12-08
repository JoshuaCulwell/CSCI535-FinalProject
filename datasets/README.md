# Datasets

The data itself isn't in git; this README is the only tracked file in this folder. Download the archives here, then extract them. `segmentation/run_datasets.py` and `results/viewer.html` expect exactly this layout.

| Dataset | Archives | Source |
|---|---|---|
| BSDS300 | `BSDS300-images.tgz`, `BSDS300-human.tgz` | https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/ |
| DIBCO 2017 | `DIBCO2017_Dataset.7z`, `DIBCO2017_GT.7z` | https://vc.ee.duth.gr/dibco2017/ |
| Weizmann 1-object | `Weizmann_Seg_DB_1obj.ZIP` | https://www.wisdom.weizmann.ac.il/~vision/Seg_Evaluation_DB/ (unreachable when checked on 2026-12-04) |

Run these from this folder. `7z` comes from the `p7zip` package.

```bash
tar -xf BSDS300-images.tgz && tar -xf BSDS300-human.tgz
7z x -oDIBCO2017 DIBCO2017_Dataset.7z && 7z x -oDIBCO2017 DIBCO2017_GT.7z
7z x -oWeizmann1obj Weizmann_Seg_DB_1obj.ZIP
```

The result should look like this:

```
BSDS300/images/{train,test}/<iid>.jpg          BSDS300/human/{gray,color}/<user>/<iid>.seg
DIBCO2017/Dataset/<n>.bmp                      DIBCO2017/GT/<n>_gt.bmp
Weizmann1obj/1obj/<name>/{src_color,src_bw,human_seg}/
```

Then, from the repo root:

```bash
venv/bin/python segmentation/run_datasets.py              # writes results/ (about 500 MB, about 30 min)
venv/bin/python segmentation/run_datasets.py --limit 2    # quick test
```
