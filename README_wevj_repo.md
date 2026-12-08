# Severity-Aware Degradation Synthesis for Adverse-Weather Object Detection

Reproducibility package for the manuscript

> **Enhancing Electric Vehicle Perception Reliability in Simulated Adverse Weather via
> Controllable Degradation Synthesis: When and How Much to Augment**

This repository contains everything needed to rebuild the benchmark from raw public data:
the controllable degradation operators, the temporally purged KITTI partition, all
training and evaluation scripts, the per-run training curves, the aggregated reference
outputs, and the figure-generation code.

---

## Contents

- [1. Repository layout](#1-repository-layout)
- [2. Hardware and software](#2-hardware-and-software)
- [3. Data](#3-data)
- [4. Quick start](#4-quick-start)
- [5. Full reproduction](#5-full-reproduction)
- [6. Expected numbers](#6-expected-numbers)
- [7. Figures](#7-figures)
- [8. Determinism and reproducibility notes](#8-determinism-and-reproducibility-notes)
- [9. Class mapping and reporting](#9-class-mapping-and-reporting)
- [10. Known limitations](#10-known-limitations)
- [11. Citation and license](#11-citation-and-license)

---

## 1. Repository layout

```
.
├── code/
│   ├── scripts/            numbered pipeline scripts (00 … 40)
│   ├── configs/paths.env   every path in one file — edit this, not the scripts
│   └── docs/               design notes and the error log kept during development
├── data/
│   └── meta/               degradation condition tables and scene attributes
├── results/
│   ├── train_*.json        one metadata file per training run (clean mAP, seed, tag)
│   ├── bdd_transfer.csv    BDD100K external-validation summary
│   ├── bdd_per_frame.csv   per-frame BDD predictions (2.4 MB)
│   └── reference/          aggregated tables to check your run against
├── runs/                   one directory per training run, each with results.csv
├── figures/                published figures as PDF + PNG, plus their source
│   ├── code/               make_figs.py + the matplotlib theme it depends on
│   └── samples/            the ten full-resolution frames used in Figure 1
├── requirements.txt
└── README.md
```

Pipeline stages, in order:

| Stage | Script | Purpose |
|---|---|---|
| 0 | `00_setup_env.sh` | check Python / GPU / disk |
| 1 | `01_download_kitti.sh` | fetch KITTI object detection (12.6 GB) |
| 2 | `02_prepare_yolo.py` | KITTI → YOLO format, build the purged split |
| 3 | `03_synthesize.py` | render 13 degradation levels |
| 4 | `29_audit_split.py`, `34_final_audit.py` | verify the partition and the synthesis |
| 5 | `39_build_training_sets.py` | build one dataset directory per training arm |
| 6 | `20_train_detector.py` | train YOLOv8n / YOLOv8s |
| 7 | `25_extract_object_features.py` | per-box predictions on the degraded validation set |
| 8 | `40_aggregate_tables.py` | per-level / per-family / per-class miss rates |
| 9 | `36_bdd_transfer.py` | external validation on BDD100K |
| 10 | `figures/code/make_figs.py` | regenerate Figures 1–4 |

---

## 2. Hardware and software

| Item | Tested on |
|---|---|
| GPU | NVIDIA RTX 4090, 24 GB (any ≥ 8 GB works; reduce `--batch` if you hit OOM) |
| OS | Ubuntu 22.04 (AutoDL image) |
| Python | 3.10 / 3.11 |
| PyTorch | 2.5.1 + cu124 |
| ultralytics | 8.4.215 |
| numpy | **1.26.4 (pinned)** — numpy 2.x breaks the scipy 1.13 wheel bundled with the image |
| opencv-python | 4.10.0.84 (pinned — 5.x is incompatible with the pinned numpy) |
| Disk | ≈ 45 GB (12.6 GB KITTI + ≈ 8 GB synthetic + ≈ 1 GB runs) |
| RAM | 16 GB is enough; 32 GB comfortable |

```bash
# CPU-only work (data preparation, aggregation, figures)
pip install -r requirements.txt

# training additionally needs torch + ultralytics; install them first if absent
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics==8.4.215
pip install numpy==1.26.4 opencv-python==4.10.0.84      # keep these pins
```

> **Do not upgrade numpy.** The image ships scipy 1.13.1, which aborts at import time
> against numpy ≥ 2.0.

---

## 3. Data

### 3.1 KITTI object detection (required)

Downloaded automatically by `01_download_kitti.sh` from the public AWS mirror
(`s3.eu-central-1.amazonaws.com/avg-kitti`), with a US-West fallback. Only two files are
needed: `data_object_image_2.zip` (12.6 GB) and `data_object_label_2.zip` (5.6 MB).

```bash
bash code/scripts/01_download_kitti.sh
```

If you already have KITTI, skip the download and point the config at it:

```bash
export KITTI_DIR=/path/to/kitti          # must contain training/{image_2,label_2}
export DATA_ROOT=/path/to/big/disk       # where derived data will be written
```

### 3.2 BDD100K (only for the external-validation section)

The BDD100K validation split is **not** redistributed here (its licence forbids it).
Download it yourself from <https://bdd-data.berkeley.edu/> and place the extracted
`bdd100k/` directory under `data/bdd/`. Only the images and `labels/det_20/det_val.json`
are used; 4,822 adverse-weather frames are selected by the weather/time-of-day attributes.

Without BDD100K, stages 0–8 and all of the main results still run; only Section 3.5
(external validation) is unavailable.

### 3.3 What is already in this repository

- `data/meta/conditions.csv` — the thirteen-level synthesis plan for the 400 validation
  frames (frame, condition, level, group, output path, split, seed)
- `data/meta/conditions_train.csv` — the same for the 1,412 training frames
- `data/meta/attributes.csv` — per-frame scene attributes
- `results/reference/*.csv` — aggregated per-level / per-family / per-class results
  produced by this code, so you can check your own run without retraining

Synthetic images and trained weights are **not** included (≈ 8 GB and ≈ 300 MB
respectively); both are regenerated by the pipeline below.

---

## 4. Quick start

Smoke-test the whole data pipeline on 2,000 frames (CPU only, ≈ 40 min, mostly download):

```bash
export DATA_ROOT=/root/autodl-tmp/wevj-data      # pick a disk with 45 GB free
bash code/scripts/run_all.sh all 2000
```

`run_all.sh` is idempotent: completed steps are skipped, so you can rerun it after a
failure. Individual steps also run alone:

```bash
bash code/scripts/run_all.sh check
bash code/scripts/run_all.sh download
bash code/scripts/run_all.sh prepare
bash code/scripts/run_all.sh synth
bash code/scripts/run_all.sh smoke
```

---

## 5. Full reproduction

All commands assume you are at the repository root and have sourced the path config:

```bash
export WEVJ_ROOT=$(pwd)
export DATA_ROOT=/root/autodl-tmp/wevj-data
source code/configs/paths.env
```

### Stage 1 — Build the temporally purged partition

```bash
bash code/scripts/01_download_kitti.sh
python code/scripts/02_prepare_yolo.py --subset 2000 --seed 42
```

`02_prepare_yolo.py` assigns 1,600 frames to training and keeps 400 for validation, and
enforces a minimum frame-ID distance between the two sets so that near-duplicate frames
from the same drive cannot straddle the split.

Expected output: `yolo/` with 1,412 training frames (after the purge) and 400 validation
frames, plus `data.yaml`.

Verify:

```bash
python code/scripts/29_audit_split.py
```

### Stage 2 — Synthesise thirteen degradation levels

```bash
python code/scripts/03_synthesize.py --split both
```

Renders fog (β = 0.5 … 2.5), rain (levels 1–4) and night (levels 1–4) for every training
and validation frame. **This runs on the CPU and takes 25–40 min.** Every image is a
deterministic function of `crc32(frame_id + level)`, so repeated runs are byte-identical.

```bash
python code/scripts/34_final_audit.py      # checks counts, sizes, determinism
```

### Stage 3 — Build one dataset directory per training arm

```bash
python code/scripts/39_build_training_sets.py --arm clean --arm six \
       --arm light --arm mid --arm heavy --arm all13 --arm clean7
```

| Arm | Groups | Images |
|---|---|---|
| `clean` | clean | 1,412 |
| `six` | clean + fog1.5, fog2.5, rain2, rain4, night2, night4 | 9,884 |
| `light` | clean + fog1.0, rain2, night2 | 5,648 |
| `mid` | clean + fog2.0, rain3, night3 | 5,648 |
| `heavy` | clean + fog2.5, rain4, night4 | 5,648 |
| `all13` | clean + all thirteen levels | 19,768 |
| `clean7` | clean, each frame listed seven times | 9,884 images, 1,412 unique |

Each arm lands in `data/kitti/yolo_<arm>/` with its own `data.yaml`.

### Stage 4 — Train

```bash
# baseline (clean only), seed 42
YOLO_DIR=data/kitti/yolo python code/scripts/20_train_detector.py \
    --model yolov8n.pt --epochs 100 --seed 42 --tag clean_s42

# six-level arm, three seeds
for s in 42 1 2; do
  YOLO_DIR=data/kitti/yolo_six python code/scripts/20_train_detector.py \
      --model yolov8n.pt --epochs 100 --seed $s --tag six_s$s
done
```

Repeat with `yolo_light`, `yolo_mid`, `yolo_heavy`, `yolo_all13`, `yolo_clean7`.
For the cross-model check use `--model yolov8s.pt`.

| Arm | Runs | Time per run (RTX 4090) |
|---|---|---|
| six-level, three seeds | 3 | ≈ 90 min |
| baseline, three seeds | 3 | ≈ 90 min |
| light / mid / heavy | 5 | ≈ 90 min |
| all-thirteen | 3 | ≈ 2 h |
| clean×7 | 1 | ≈ 90 min |
| YOLOv8s | 4 | ≈ 2 h |
| **Total** | **19** | **≈ 25 GPU-hours** |

### Stage 5 — Evaluate and aggregate

```bash
export YOLO_DIR=data/kitti/yolo
export SYNTH_DIR=data/synth

# per-box predictions on the 400 × 13 degraded validation frames
python code/scripts/25_extract_object_features.py \
    --weights runs/det_clean_s42/weights/best.pt \
    --out data/meta/feat_base.csv

python code/scripts/25_extract_object_features.py \
    --weights runs/det_six_s42/weights/best.pt \
    --out data/meta/feat_six_s42.csv

# aggregate into the tables
python code/scripts/40_aggregate_tables.py \
    --base data/meta/feat_base.csv --aug data/meta/feat_six_s42.csv \
    --outdir results/reference --boot 3000
```

`40_aggregate_tables.py` writes `table5_per_level.csv`, `table6_family.csv` and
`table9_class.csv`. **Note:** in these CSVs `label == 1` means the box was *missed*.

### Stage 6 — External validation on BDD100K (optional)

```bash
python code/scripts/36_bdd_transfer.py \
    --bdd-dir data/bdd --base-tag clean_s42 --aug-tag six_s42
```

### Stage 7 — Figures

```bash
python figures/code/make_figs.py
```

Writes `figures/fig1…fig4` as PDF (vector) and PNG (300+ dpi). Figure 1 reads the ten
full-resolution frames in `figures/samples/`.

---

## 6. Expected numbers

Use these to verify your run. They come from `results/reference/` and were produced with
seed 42 (the single-seed reference run; the manuscript reports three-seed means).

| Level | Baseline miss | Augmented miss | Δ (pt) |
|---|---|---|---|
| fog_b0.5 | 0.1079 | 0.1165 | −0.86 |
| fog_b1.5 | 0.1162 | 0.1174 | −0.12 |
| fog_b2.5 | 0.1504 | 0.1194 | +3.10 |
| rain_l2 | 0.1159 | 0.1139 | +0.19 |
| rain_l4 | 0.2212 | 0.1224 | +9.88 |
| night_l3 | 0.1808 | 0.1247 | +5.61 |
| night_l4 | 0.2500 | 0.1305 | +11.95 |
| **All levels** | **0.1432** | **0.1191** | **+2.42** |

Three-seed means reported in the manuscript: baseline **0.1406 ± 0.0038**, six-level
**0.1172 ± 0.0019**.

Small deviations are expected for re-trained models — seeds, CUDA and cuDNN determinism
settings all move the miss rate by a few tenths of a point.

---

## 7. Figures

`figures/` holds the four published figures in both formats:

| File | Content |
|---|---|
| `fig1_degradation_samples.pdf/.png` | clean frame + nine degradation samples |
| `fig2_severity_response.pdf/.png` | miss rate vs severity, three panels |
| `fig3_ablation.pdf/.png` | severity ablation + clean mAP50 |
| `fig4_threshold.pdf/.png` | per-level gain vs baseline miss rate |

Regeneration uses a self-contained matplotlib theme (`figures/code/mo_theme.py`,
`palettes.py`, `figure_templates.py`): Times New Roman, size ≥ 12 pt, 300+ dpi, one
palette for the whole paper.

---

## 8. Determinism and reproducibility notes

- **Synthesis is bit-reproducible.** The RNG seed for each image is
  `crc32(f"{frame_id}:{level}")`, so re-running `03_synthesize.py` regenerates
  byte-identical files. Verify with `md5sum` on any two runs.
- **Training is not bit-reproducible.** cuDNN autotuning and non-deterministic kernels
  make exact reproduction impossible on GPU; seed-to-seed spread is ≈ 0.2–0.4 pt in
  all-level miss rate, which is why the manuscript reports three seeds.
- **Every number in the manuscript is derived from the CSVs in `results/`.** If you
  disagree with a table, the per-run metadata (`results/train_*.json`) and the aggregated
  reference (`results/reference/`) let you locate the discrepancy without retraining.
- `runs/*/results.csv` contains the per-epoch training curves (loss, mAP50, mAP50-95).

---

## 9. Class mapping and reporting

KITTI's label set is mapped by `02_prepare_yolo.py` to five indices:

| index | KITTI source categories | name in `data.yaml` |
|---|---|---|
| 0 | Car, Van | car |
| 1 | Truck | truck |
| 2 | Pedestrian, Person_sitting | pedestrian |
| 3 | Cyclist | cyclist |
| 4 | Tram | tram |

`Misc` and `DontCare` are dropped. `25_extract_object_features.py` writes the raw index
into the `cls` column without further merging, so a per-class analysis must state which
merge it applies. The per-class table in the manuscript is obtained by grouping these
indices; **the exact grouping should be checked against the released labels before citing
per-class numbers**, because the manuscript's class names were assigned at reporting time
rather than at training time.

---

## 10. Known limitations

These are documented here for transparency; they are also stated in the manuscript.

1. **The fog operator has no airlight.** `atmospheric_light()` normalises an already
   `[0,1]` image a second time, so *A* evaluates to ≈ 0 and the model reduces to
   `I ≈ J·t`. Heavy fog therefore appears *darker* rather than *paler* than in physical
   fog. A corrected operator is kept in `code/scripts/03_synthesize_FIXED_pending.py`
   (not used for the published results); use it only if you intend to re-run the sweep.
2. **The lightest night level is not monotone.** The shot-noise stage multiplies photons
   by `600/L` and divides by `400/L`, a fixed 1.5× gain that nearly cancels the gamma
   term at *L* = 1. The family is monotone from *L* = 2 onward.
3. **All hyper-parameters, level choices and the crossing point were read from the same
   400-frame validation set.** The reported crossing is an in-sample estimate with a
   stated mechanism, not a rule validated on held-out data.
4. **BDD100K lacks video identifiers**, so the external-validation intervals are
   scene-stratified with only seven clusters and may understate true variability.

---

## 11. Citation and license

If you use this code or the benchmark, please cite the manuscript (details to be added
upon acceptance).

Code is released under the MIT License — see `LICENSE`. KITTI and BDD100K remain under
their own licences; this repository redistributes neither dataset, only derived metadata.
