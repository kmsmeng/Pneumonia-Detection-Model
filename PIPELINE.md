# Pipeline and Project Status

How the project works end to end: what each step does, why it's done that way, and where things stand.

- Cluster guide: [`docs/MAGNOLIA_CLUSTER_GUIDE.md`](docs/MAGNOLIA_CLUSTER_GUIDE.md) (raw survey: [`docs/Magnolia_HPC.md`](docs/Magnolia_HPC.md))
- Original critique and phased plan: [`docs/PROJECT_REVIEW.md`](docs/PROJECT_REVIEW.md)

*Last updated: 2026-11-28 (project complete)*

---

## The big picture

```
Kaggle DICOMs ──► 1. make_splits ──► 2. prepare_data ──► 3. train ──► 4. evaluate
 (raw X-rays)      (who goes where)    (convert to YOLO)    (fit model)   (score it honestly)
```

| Step | Script | Runs | Output |
|---|---|---|---|
| 1. Split | `src/make_splits.py` | **Once, ever** | `splits/{train,val,test}.csv` (committed to git) |
| 2. Prepare | `src/prepare_data.py` | Once per machine (laptop, cluster) | `data/yolo/` (PNG images, labels, `data.yaml`) |
| 3. Train | `src/train.py` + `configs/*.yaml` | Once per experiment | `runs/detect/<name>/` |
| 4. Evaluate | `src/evaluate.py` | After each training run | `runs/detect/<name>/eval_<split>.json` |

### Where EDA fits

EDA is **not** part of this pipeline. It was a one-time study, already done in `notebooks/archive/main.ipynb` (class balance, the 3-class detail labels, age/sex/view distributions, bbox sizes and the location heatmap). Its findings shaped decisions below, for example *"stratify on view"* and *"AP vs PA matters"*. It isn't being redone. A separate results-analysis notebook will come later to make charts for the website.

---

## Step 1: Splitting the data (`src/make_splits.py`)

**What it does**

1. Reads `stage_2_train_labels.csv` and collapses it to **one row per patient (X-ray image)**, with `Target` (0/1) and `n_boxes`. A patient with pneumonia can have several boxes, and therefore several rows in the raw CSV.
2. Merges in the 3-class detail label (`Normal`, `Lung Opacity`, `No Lung Opacity / Not Normal`).
3. Reads every DICOM **header** (not the pixels, so it's fast) to get `view` (AP/PA), `age`, `sex`, `rows` and `cols`, and saves them alongside the split. That lets us break results down by view, age or sex later without touching the DICOMs again.
4. Splits **70 / 15 / 15**, **stratified on `Target + view`**, `random_state=42`: first test is carved off, then val from the rest.
5. Asserts that **no patient appears in two splits**.

**Result**

| Split | Images | Pneumonia (Target=1) | % positive | GT boxes | % AP view |
|---|---|---|---|---|---|
| train | 18,678 | 4,208 | 22.5% | 6,680 | 45.6% |
| val | 4,003 | 902 | 22.5% | 1,424 | 45.6% |
| test | 4,003 | 902 | 22.5% | 1,451 | 45.6% |

**Why it's done this way**

- **Per patient:** the same patient in train and val would leak information and inflate the scores.
- **Stratified on Target + view:** each split gets the same disease mix *and* the same mix of AP/PA X-rays. AP views come from sicker, often bedridden patients and look different, so an uneven mix would skew the results.
- **Three sets, each with a role:**
  - **train:** what the model learns from.
  - **val:** for comparing experiments and picking the best checkpoint. Used repeatedly.
  - **test:** **locked until the very end.** Evaluated once, for the final reported numbers. Using it to make decisions would make it optimistic, just like val.
- **Frozen and committed to git:** every model is trained and judged on exactly the same split, so experiments are comparable. The old project's results were invalid partly because the split changed between training and evaluation. The script refuses to overwrite the split unless you pass `--force`.

---

## Step 2: Preparing the data (`src/prepare_data.py`)

**What it does**

1. **DICOM → PNG.** Each X-ray's pixels are saved as an 8-bit grayscale PNG, **lossless** and at **full 1024×1024** resolution. The old pipeline used JPEG (quality 75), which throws away fine texture, and texture is exactly the signal for lung opacities. Full resolution keeps the option of training at 768 or 1024 px later.
2. **Boxes → YOLO format.** RSNA gives `x, y, width, height` in pixels with a top-left origin. YOLO wants `class x_center y_center width height`, normalized to 0–1. Boxes are clipped to the image edges, and images with several boxes keep all of them (one line each).
3. **Healthy images get an empty `.txt` label file.** That tells YOLO "nothing to find in this image". These images teach the model what *not* to flag.
4. **Writes `data/yolo/data.yaml`**, which tells YOLO where train/val/test are, plus `nc: 1` and `names: [pneumonia]`.
5. **Checks itself:** the number of images and of positive (non-empty) label files must match the split CSVs exactly, or it stops. It also deletes stale Ultralytics `*.cache` files.

**Layout produced** (~11 GB):

```
data/yolo/
├── data.yaml
├── images/{train,val,test}/<patientId>.png
└── labels/{train,val,test}/<patientId>.txt     (empty for healthy images)
```

It's safe to re-run: files that already exist are skipped. `--clean` deletes and rebuilds everything.

### What it deliberately does NOT do anymore

**No offline augmentation.** The old pipeline saved 3 edited copies of every pneumonia image to disk. Now augmentation happens **on the fly during training**. Each epoch, Ultralytics randomly:

| Augmentation | Setting | Why |
|---|---|---|
| Horizontal flip | `fliplr: 0.5` | Lungs are roughly symmetric |
| Shift / scale | `translate: 0.1`, `scale: 0.5` | Simulates positioning and patient size |
| Brightness | `hsv_v: 0.4` | Different X-ray machines and exposures |
| Mosaic (4 images tiled) | `mosaic: 1.0`, off for the last 10 epochs | More context variety, good for small objects |
| Hue / saturation | **off** (`hsv_h: 0`, `hsv_s: 0`) | X-rays are grayscale, so colour jitter is meaningless |
| Vertical flip, rotation | **off** | Upside-down lungs aren't realistic, and rotation inflates boxes |

So the model sees slightly different versions of each image every epoch, without extra files on disk.

**No class-imbalance fix (yet).** The baseline trains on the natural mix of **22.5% pneumonia / 77.5% healthy**. This is on purpose:

- In object detection, healthy images aren't wasted. They teach the model what "no pneumonia" looks like, which reduces false alarms.
- Oversampling pneumonia (the old 3× copies) may increase false positives on healthy scans, and nobody has measured whether it helped.

Handling the imbalance is therefore **an experiment, not an assumption**. After the baseline, we train the same setup with oversampling or fewer negatives and compare (see [What's next](#whats-next)).

---

## Step 3: Training (`src/train.py` + `configs/`)

**Image size.** The PNGs stay at full 1024×1024 on disk. Ultralytics resizes each image to the config's `imgsz` (e.g. 640) on the fly, for both training and validation. Labels are normalized (0–1), so they're valid at any size, and predictions are mapped back to original 1024 px coordinates. Trying another resolution is just a config change (`imgsz: 768`), with no data rebuild.

**Configs are the single source of truth.** Each experiment is one YAML file in `configs/`. Everything under `train:` is passed verbatim to Ultralytics `model.train()`.

| Config | Purpose |
|---|---|
| `configs/smoke.yaml` | Pipeline check: 2% of train, 1 epoch, about 2 minutes. Its metrics are meaningless. |
| `configs/baseline.yaml` | First real model: `yolo26n`, 640 px, 30 epochs, early stopping (patience 10), the augmentation above |

**What `train.py` records for every run** (in `runs/detect/<name>/`):

- `config.yaml`: the exact config used, **including** any `--set` overrides
- `provenance.json`: the split fingerprint (a hash of `splits/*.csv`), the git commit, the config file and the overrides
- `wandb_id.txt`: the W&B run ID, so a resumed run and the later evaluation land in the **same** W&B run
- Ultralytics output: `weights/best.pt`, `weights/last.pt`, `results.csv`, curves, sample batches

**Rules it enforces:**

- A run name can't be reused, so a new experiment needs a new config `name`. That way old results are never overwritten.
- `--set key=value` overrides per machine (e.g. `--set workers=8 batch=32`). The override is recorded, so the record always matches what actually ran.
- `--resume runs/detect/<name>` continues an interrupted run (same settings, same W&B run).
- W&B logging: `train.py` starts the W&B run itself (with the config, split fingerprint and git commit), and Ultralytics' built-in logger writes losses, metrics and plots into it. The logged config can't drift from the real one, which was a problem in the old notebook.

---

## Step 4: Evaluating (`src/evaluate.py`)

Run on **val** after every experiment. Run on **test** only once, at the very end (`--split test --confirm-test`).

**What it reports:**

| Level | Metrics | Question it answers |
|---|---|---|
| **Box** | mAP50, mAP50-95, precision, recall | Are the boxes in the right places? |
| **Box** | Confusion matrix (conf 0.25, IoU 0.45): TP / FP / FN | How many boxes were found, false, or missed? |
| **Image** | ROC-AUC, PR-AUC | Overall, how well does it separate pneumonia from healthy X-rays? |
| **Image** | Sensitivity, specificity at a threshold (default 0.25) | Does it **catch** pneumonia patients? Does it avoid **false alarms** on healthy ones? |
| **Image, by view** | The same, split into AP and PA | Does it work equally on both X-ray types? |
| **Image, operating points** | Threshold, sens, spec, precision, F1 at: 90% sensitivity, 80% sensitivity, best F1 (overall, AP, PA) | Which cutoff should we actually use? |

The image-level score is the **highest box confidence in the image** (0 if it found no box). This is the clinically meaningful question: *"does this patient have pneumonia?"*

**Threshold analysis.** A score becomes a yes/no answer through a threshold, and 0.25 (the Ultralytics default) was never chosen for this task. On **val**, `evaluate.py` picks operating points: for each target sensitivity (90%, 80%), the *highest* threshold that reaches it (the best specificity at that sensitivity), plus the threshold with the best F1. It does this overall and separately per view, since PA pneumonia gets lower scores. On **test**, it does **not** pick new thresholds; it applies the val-chosen ones unchanged (and refuses to run until `eval_val.json` exists). Per-image scores are saved to `eval_<split>_scores.csv` (patientId, view, Target, score), so charts and the website's confidence slider can be made without re-running the model.

**Safety checks** (these catch the kinds of bugs that invalidated the old results):

- It refuses to evaluate a run that was trained on a **different split** (via the split fingerprint).
- It warns if the confusion matrix doesn't account for every ground-truth box, or if mAP > 0 while TP = 0 (the old "impossible" matrix).
- It won't touch the test set without `--confirm-test`.

Results are saved to `runs/detect/<name>/eval_<split>.json` (+ `eval_<split>_scores.csv`) and added to the run's W&B summary.

**RSNA competition metric** (`src/rsna_metric.py`, called by `evaluate.py`). mAP50 is not what Kaggle scored.
The competition metric, per image, averages `TP / (TP + FP + FN)` over IoU thresholds 0.40, 0.45, …, 0.75
(predictions matched greedily in confidence order, hit if IoU > threshold), then averages over images:

- a healthy image with **any** predicted box scores **0** (false alarms are punished hard),
- a pneumonia image with no box scores 0,
- a healthy image with no boxes is **skipped** (not counted).

Because every stray box on a healthy image costs a full 0, the **box confidence cutoff** matters a lot. It is swept
(0.02–0.95), chosen on val, and reused unchanged on test, like the image thresholds. All predicted boxes
(conf ≥ 0.01) are saved to `eval_<split>_boxes.csv`, so the metric can be recomputed without the model:
`python src/rsna_metric.py runs/detect/<name>`. Verified on hand-built cases and on val with the ground truth
as predictions (scores exactly 1.0, 902 images counted).

---

## Where training runs: laptop vs. cluster

| | Laptop | Magnolia HPC cluster |
|---|---|---|
| GPU | RTX 3050, 4 GB | Tesla P100, 12 GB (2 available, shared) |
| Used for | Smoke tests, evaluation, the website | Real training runs |
| OS / torch | Windows / torch 2.10 (CUDA 13.0) | CentOS 7 / torch **2.5.1** (CUDA 12.4), the newest torch that runs on CentOS 7 |
| Packages | `requirements.txt` (exact pins) | `requirements-cluster.txt` (pre-built files only), exact versions in `requirements-cluster.lock.txt` |
| Data loading | 2 workers (more ran out of memory) | 8 workers (10 CPU cores per job) |

`ultralytics` and `albumentationsx` are pinned to the **same version** on both, so training behaves identically. A model trained on the cluster loads fine on the laptop.

### Expected training time (baseline: yolo26n, 640 px, 30 epochs)

| | Per epoch | 30 epochs | Basis |
|---|---|---|---|
| Laptop (RTX 3050, 2 workers) | ~20 min | ~10 h | Measured: ~1 s per batch of 16 in the smoke run and earlier runs |
| Cluster (1× P100, 8 workers) | ~6.5 min | ~3.3 h | **Measured** in the cluster smoke run (2026-11-26): 3.2 batches/s at batch 16 + ~20 s validation. Used 2.6 GB of 12 GB GPU memory. |

Estimates for bigger configs on one P100 (not yet measured):

| Config | Per epoch | 30 epochs |
|---|---|---|
| yolo26n, 768 px | ~9 min | ~4.5 h |
| yolo26s, 640 px | **~9.5 min (measured)** | **~4.7 h** (measured 2026-11-26: 2.2 batches/s at batch 16, 5.6 GB GPU memory) |
| yolo26s, 768 px | ~20–28 min | ~10–14 h |

- The cluster measured ~3× faster than the laptop for the same config. Most of the gain is likely from data loading: 8 workers on the cluster vs. 2 on the laptop, where more ran out of RAM.
- The cluster's real advantages are 12 GB VRAM (bigger models and images), **two P100s for parallel experiments**, long uninterrupted runs, and a free laptop.
- A bigger config (e.g. yolo26s at 640 px, ~3× the compute) is roughly 10–18 h on a P100, which is impractical on the laptop.
- Shared GPUs mean a queue wait (check with `squeue -p gpu`). If reading images from the home folder is slow, try `--set cache=ram`.

### Cluster scripts (`slurm/`)

| Script | Where | What it does |
|---|---|---|
| `slurm/setup_env.sh` | Login node, once | Python 3.11 venv, torch 2.5.1 + packages, `data/` link to the data location, downloads base weights |
| `slurm/prepare_data.sbatch` | CPU job | Downloads the dataset from Kaggle (if needed), unzips it, runs `prepare_data.py` |
| `slurm/train.sbatch` | GPU job (1× P100, 10 CPUs, 60 GB, up to 2 days) | Runs `train.py` with a config. **Re-submitting resumes** the run if `last.pt` exists. |

Usage (from the repo root on Magnolia):

```bash
DATA_DIR=$HOME/pneumonia-data bash slurm/setup_env.sh   # once
wandb login                                             # once
sbatch slurm/prepare_data.sbatch                        # once
sbatch slurm/train.sbatch configs/smoke.yaml --no-wandb # pipeline check
sbatch slurm/train.sbatch configs/baseline.yaml         # real run
squeue -u $USER                                         # job status
tail -f slurm/logs/<job>.out                            # live log
```

### Where the data lives

- Code and the venv live in the home folder (`/homes/01/<username>`).
- `data/` is a **link** to wherever the dataset is stored. For now that's `$HOME/pneumonia-data`, because there's no personal scratch folder yet.
- Scratch (`/scratch`, fast, 11 TB free) would be better for heavy image reading. A scratch directory has been requested from the admin (2026-11-14). If it's granted, moving there is just: move the folder, then `ln -sfn <new path> data`.
- If reading from home turns out to be slow, `--set cache=ram` loads all training images into RAM (~23 GB at 640 px, which fits in the job's 60 GB).

---

## Project status

| | Status | Notes |
|---|---|---|
| EDA | ✅ Done | In the archived notebook; not redone |
| Frozen train/val/test split | ✅ Done | `splits/`, committed |
| Data pipeline (`prepare_data.py`) | ✅ Done | Built and verified on the laptop |
| Train / eval scripts | ✅ Done | Tested end to end on the laptop (smoke run) |
| Cluster job scripts | ✅ Written | `slurm/` |
| Cluster software install | ✅ Done | torch 2.5.1, every package, no conflicts |
| Cluster setup (`setup_env.sh`) | ✅ Done 2026-11-25 | `data/` → `$HOME/pneumonia-data`, base weights downloaded. Fixed: SSL certificate errors (scripts now set `SSL_CERT_FILE`). |
| Cluster accounts + data | ✅ Done | `wandb login`, `.env` copied via `scp`, data job finished: `data/` → `~/pneumonia-data` holds `raw/` and `yolo/`. Earlier failed attempts (Windows line endings in `.env`, kaggle's missing `six`) are fixed. |
| Cluster smoke run | ✅ Done 2026-11-26 | Full train + val on a P100 works end to end. Training: 3.2 batches/s (≈3× the laptop). Val pass: 19 s (laptop ~40 s). Inference: 2.3 ms/img (laptop 3.4 ms). 8 workers, AMP on. An earlier attempt failed on OpenCV's GUI build; fixed with `opencv-python-headless`. |
| Baseline training | ✅ Done 2026-11-26 | `baseline_n640`: yolo26n, 640 px, 30 epochs, batch 16, 1 P100, 3.28 h. Ran all 30 epochs (no early stop). Chosen as a fast, cheap reference for later experiments. **Val (best.pt): mAP50 0.383, mAP50-95 0.150, P 0.442, R 0.415.** Trend: mAP50 0.09 → 0.31 by epoch 7, a slow climb to ~0.35, a jump at ~epoch 22 (mosaic off for the last 10 epochs), then flat at ~0.38. Val box loss flat (~1.90) since epoch 10, so it's plateauing, not overfitting. Train box loss is also barely falling (1.86 → 1.80), which suggests the nano model is capacity-limited. Bigger model or resolution are likely better levers than more epochs. |
| Baseline evaluation (`evaluate.py`, val) | ✅ Done 2026-11-26 | See [Results](#results). Consistency checks passed (TP+FN = 1424 GT boxes, no warnings). Test set untouched. |
| Threshold analysis in `evaluate.py` | ✅ Done 2026-11-26 | Operating points (90%/80% sensitivity, best F1; overall + per view) chosen on val, applied unchanged on test; per-image scores CSV. Baseline re-evaluated on the cluster: best-F1 threshold 0.053 gives sens 0.81 / spec 0.82 (vs 0.37 / 0.98 at 0.25). See [Results](#results). |
| yolo26s experiment (`s640`) | ✅ Done 2026-11-27 | `configs/s640.yaml`: baseline with only the model changed (yolo26s). 2.2 batches/s, 5.6 GB GPU memory, ~4.7 h. Speed: only ~1.45× slower than nano (3.2 batches/s), so nano was likely limited by data loading rather than the GPU. **Val: mAP50 0.391 vs 0.383, image AUC 0.902 vs 0.901, best F1 0.670 vs 0.670: no real gain.** Run + eval copied to the laptop. |
| Full-resolution experiment (`n1024`) | ✅ Done 2026-11-27 | `configs/n1024.yaml`: baseline with only `imgsz` 640 → 1024. 7.0 h on a P100 (~14 min/epoch; my 5–6 h estimate was low). **Val: mAP50 0.338 (worse than 0.383); image AUC 0.900 and best F1 0.672 (same).** Resolution is not the lever. |
| Class-balance experiment (`n640_os2`) | ✅ Done 2026-11-28 | `configs/n640_os2.yaml`: baseline + `oversample_positives: 2` (each pneumonia training image listed twice: 22.5% → 36.8% positives, 22,886 entries/epoch). Val/test unchanged. 5.65 h (11 min/epoch, slower than the expected ~8; probably a busy node). **Val: box mAP50 0.409 (best so far, +0.026), box recall 0.458; image AUC 0.900 and best F1 0.667 (unchanged).** Overfits after epoch ~20; best.pt is epoch 20. |
| RSNA competition metric | ✅ Done 2026-11-28 | `src/rsna_metric.py` + `evaluate.py` (box conf cutoff chosen on val, reused on test; boxes saved to `eval_<split>_boxes.csv`). Tested. Val: **n640_os2 0.234** vs baseline 0.200. |
| Final model choice | ✅ 2026-11-28 | **`n640_os2`**: best RSNA score and box mAP50, image AUC tied. See [Results](#results). |
| Results charts | ✅ 2026-11-28 | `python src/make_charts.py` → 6 PNGs in `assets/results/` for the README and portfolio. |
| ONNX export | ✅ 2026-11-28 | `best.onnx` 9.8 MB + `model_meta.json`; matches PyTorch on 200 val images (max score diff 0.0009, box IoU 1.000). |
| Final test evaluation | ✅ 2026-11-28 (once) | `n640_os2` on test with val thresholds: **image AUC 0.880, sens/spec 0.884/0.715 at the 90%-sens threshold, RSNA 0.194, mAP50 0.350.** Test set now spent. |
| Scratch directory / A100 access | ⏳ Waiting | Email sent to the cluster admin 2026-11-14; no reply as of 2026-11-25. Proceeding with the home folder + P100s. |

> On the cluster, `data` inside the repo is a **symlink** to `~/pneumonia-data`: the same files, not a copy.
> Never delete `~/pneumonia-data` thinking it's a duplicate.

## Results

All on the **validation** set (4,003 images, 902 with pneumonia, 1,424 boxes). The test set is untouched until the final evaluation.

### `baseline_n640`: yolo26n, 640 px, 30 epochs (2026-11-26)

| Level | Metric | Value |
|---|---|---|
| Box | mAP50 / mAP50-95 | **0.383** / 0.150 |
| Box | Precision / recall | 0.438 / 0.416 |
| Box | Confusion @ conf 0.25, IoU 0.45 | TP 384 · FP 230 · FN 1040 (27% of boxes found) |
| Image | ROC-AUC / PR-AUC | **0.901** / 0.728 |
| Image | Sensitivity / specificity @ 0.25 | 0.368 / 0.977 (misses 570 of 902 positives; 72 false alarms of 3,101 negatives) |
| Image, AP view (n=1,826) | ROC-AUC · sens · spec | 0.849 · 0.437 · 0.945 |
| Image, PA view (n=2,177) | ROC-AUC · sens · spec | 0.903 · **0.129** · 0.995 |

**Threshold analysis (val, 2026-11-26).** Operating points chosen on val; these thresholds will be applied unchanged to test.

| Group | Point | Threshold | Sens | Spec | Precision | F1 | Missed (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|---|---|
| All | @ 0.25 (default) | 0.25 | 0.368 | 0.977 | — | — | 570 | 72 |
| All | 90% sens | 0.0257 | 0.901 | 0.730 | 0.493 | 0.637 | 89 | 836 |
| All | 80% sens | 0.0548 | 0.800 | 0.824 | 0.569 | 0.665 | 180 | 546 |
| All | **best F1** | **0.0526** | **0.813** | **0.822** | 0.570 | **0.670** | 169 | 553 |
| AP | 90% / 80% / best F1 | 0.042 / 0.072 / 0.080 | 0.900 / 0.800 / 0.786 | 0.579 / 0.714 / 0.742 | 0.571 / 0.635 / 0.655 | 0.698 / 0.708 / 0.714 | 70 / 140 / 150 | 474 / 322 / 290 |
| PA | 90% / 80% / best F1 | 0.010 / 0.022 / 0.043 | 0.901 / 0.802 / 0.688 | 0.772 / 0.851 / 0.907 | 0.288 / 0.355 / 0.432 | 0.436 / 0.492 / 0.531 | 20 / 40 / 63 | 451 / 294 / 183 |

Per-image scores: `runs/detect/baseline_n640/eval_val_scores.csv` (on the cluster).

**Takeaways**

- The model **ranks** images well (AUC 0.90), but the default 0.25 threshold is far too conservative for screening (sensitivity 37%).
- **Threshold tuning more than doubles sensitivity:** at the best-F1 threshold (~0.05), sensitivity goes 0.37 → 0.81 (missed cases 570 → 169), at the cost of specificity 0.98 → 0.82 (false alarms 72 → 553). No retraining needed.
- **The model's confidences are low:** the useful thresholds are 0.01–0.08, not 0.25. Its scores rank well but aren't calibrated probabilities. The website slider should default near 0.05, not 0.25.
- **PA needs a much lower threshold than AP** (80% sens: 0.022 vs 0.072), confirming per-view behaviour. PA precision is low (0.29–0.43) mostly because pneumonia is rarer in PA (~9% of PA images vs ~38% of AP), so the same specificity yields relatively more false alarms. A single overall threshold is simpler (the website won't know the view); per-view thresholds are an option if the view is known.
- **PA vs AP:** PA images rank well (AUC 0.90), but PA pneumonia gets lower confidence scores, so one threshold misses ~87% of PA cases. AP images rank worse (AUC 0.85; busier images, with lines and tubes). This could call for per-view thresholds or analysis.
- From the training curve: the model is plateauing and likely capacity-limited, so a bigger model (yolo26s) is the first experiment. *(Update 2026-11-27: `s640` showed this was mostly wrong; see below.)*

### `s640`: yolo26s, 640 px, 30 epochs (2026-11-27)

**`evaluate.py` on val (best.pt), side by side:**

| Metric | baseline_n640 | s640 |
|---|---|---|
| Box mAP50 / mAP50-95 | 0.383 / 0.150 | 0.391 / 0.153 |
| Box confusion @ 0.25 (TP / FP / FN) | 384 / 230 / 1040 | 377 / 188 / 1047 |
| Image ROC-AUC / PR-AUC | 0.901 / 0.728 | 0.902 / 0.734 |
| AP view AUC · PA view AUC | 0.849 · 0.903 | 0.852 · 0.906 |
| Best F1 (threshold → sens / spec) | **0.670** (0.053 → 0.813 / 0.822) | **0.670** (0.060 → 0.771 / 0.846) |
| 80% sens point: spec (FP) | 0.824 (546) | 0.821 (556) |
| 90% sens point: spec (FP) | 0.730 (836) | 0.736 (820) |

Every difference is within noise (AUC on ~900 positives has a standard error of roughly ±0.005). **At the image level the two models are practically identical**, so the nano model remains the better choice (4× smaller and faster, which also matters for in-browser inference).

Training-curve comparison:

| Metric (training-time val, last/best epoch) | baseline_n640 | s640 | Δ |
|---|---|---|---|
| mAP50 | 0.383 (best, ep 27) | **0.390** (best = ep 30) | +0.007 |
| mAP50-95 | 0.149 | 0.153 | +0.004 |
| Precision / recall | 0.435 / 0.430 | 0.444 / 0.418 | ≈ |
| Final train box loss | 1.749 | 1.794 | none better |
| Final val box loss | 1.902 | 1.928 | ≈ |
| Time (1× P100) | 3.3 h | 4.7 h | +43% |

**Takeaways**

- **~4× the parameters gave ~+0.007 mAP50**, which is within run-to-run noise. Model size is **not** the main bottleneck at 640 px.
- The bigger model doesn't fit the *training* data better either (train box loss 1.79 vs 1.75), so "capacity-limited" was the wrong diagnosis. More likely limits: **resolution** (faint opacities lose detail when 1024 px images shrink to 640) and **label noise** (RSNA radiologists often disagreed on boxes, which caps achievable mAP).
- s640 was still creeping up at epoch 30 (0.386 → 0.390 over the last 5 epochs) while the baseline was flat; more epochs might add a little.
- Early training was noisier (mAP50 bounced 0.13–0.30 in epochs 1–11), and epoch 5 logged a `NaN` val loss (mAP was still computed). It recovered on its own, likely a one-off fp16 overflow in the val loss; harmless here, but worth watching in future runs.
- The image-level evaluation confirms it: same AUC (0.902 vs 0.901), same best F1 (0.670).

### `n1024`: yolo26n, 1024 px (full resolution), 30 epochs (2026-11-27)

| Metric (val, best.pt) | baseline_n640 | s640 | n1024 |
|---|---|---|---|
| Box mAP50 / mAP50-95 | 0.383 / 0.150 | **0.391** / 0.153 | 0.338 / 0.137 |
| Box precision / recall | 0.438 / 0.416 | 0.439 / 0.421 | 0.361 / 0.405 |
| Box confusion @ 0.25 (TP / FP / FN) | 384 / 230 / 1040 | 377 / 188 / 1047 | 273 / 200 / 1151 |
| Image ROC-AUC / PR-AUC | 0.901 / 0.728 | 0.902 / 0.734 | 0.900 / 0.729 |
| AP AUC · PA AUC | 0.849 · 0.903 | 0.852 · 0.906 | 0.849 · 0.901 |
| Best F1 (sens / spec) | 0.670 (0.81 / 0.82) | 0.670 (0.77 / 0.85) | 0.672 (0.76 / 0.86) |
| 90% sens → specificity (FP) | 0.730 (836) | 0.736 (820) | 0.736 (819) |
| Training time (1× P100) | 3.3 h | 4.7 h | 7.0 h |

**Takeaways**

- **Full resolution made box detection worse** (mAP50 0.383 → 0.338) and left image-level performance unchanged (AUC 0.900, best F1 0.672).
- **Why resolution doesn't help: the boxes are big.** Median pneumonia box is 217 × 298 px at 1024 (136 × 186 px at 640); even the 5th percentile is ~78 px at 640. There is no small-object problem for extra pixels to solve. At 1024 the boxes become very large (up to ~940 px tall), and the nano model's largest detection scale and receptive field have a harder time covering them.
- It also learned more slowly: mAP50 stayed below 0.07 for the first 3 epochs (vs. 0.16 for s640) and was still climbing at epoch 30 (0.34). More epochs might close some of the gap, but at 2× the cost of 640 for no image-level gain.
- Box losses vs. confidence: n1024's val box loss is lower (1.83 vs 1.90), but its classification loss is higher (2.18 vs 2.07) and box precision much lower. Boxes it finds are placed fine, but its confidence is worse calibrated.
- **The big picture across all three runs: image AUC is stuck at ~0.90 and best F1 at ~0.67**, whatever we change about model size or resolution. That points to a ceiling set by the data and labels (RSNA readers often disagreed), not by the model. Gains, if any, must come from a different lever (data balance, training recipe) or are simply not available.

### `n640_os2`: yolo26n, 640 px, pneumonia oversampled ×2 (2026-11-28)

| Metric (val, best.pt) | baseline_n640 | n640_os2 | Δ |
|---|---|---|---|
| Box mAP50 / mAP50-95 | 0.383 / 0.150 | **0.409 / 0.157** | **+0.026** / +0.007 |
| Box precision / recall | 0.438 / 0.416 | 0.448 / **0.458** | ≈ / +0.04 |
| Box confusion @ 0.25 (TP / FP / FN) | 384 / 230 / 1040 | **563** / 445 / **861** | +179 boxes found, +215 false boxes |
| Image ROC-AUC / PR-AUC | 0.901 / 0.728 | 0.900 / 0.726 | ≈ |
| AP AUC · PA AUC | 0.849 · 0.903 | 0.842 · 0.904 | ≈ |
| Image sens / spec @ 0.25 | 0.368 / 0.977 | 0.525 / 0.940 | shifted (higher scores) |
| Best F1 (threshold → sens / spec) | 0.670 (0.053 → 0.81 / 0.82) | 0.667 (0.175 → 0.68 / 0.89) | ≈ |
| 90% sens → specificity (FP) | 0.730 (836) | 0.728 (845) | ≈ |
| Training time | 3.3 h | 5.65 h | |

**Takeaways**

- **First real box-level gain:** mAP50 0.383 → 0.409 (3× the s640 difference) and box recall 0.416 → 0.458. At conf 0.25 it finds 179 more pneumonia boxes, at the cost of 215 more false boxes.
- **Image-level ceiling unchanged:** AUC 0.900, best F1 0.667. As predicted, oversampling mostly **shifts the scores up** (useful thresholds move from ~0.05 to ~0.1–0.17; sensitivity at 0.25 rises 0.37 → 0.53) without ranking images any better. Threshold tuning already gave that for free.
- **Overfitting after epoch ~20:** once mosaic switches off (last 10 epochs), train losses fall fast (cls 2.02 → 1.56) while val box loss rises (1.92 → 2.03) and mAP50 falls (0.408 → 0.372). Seeing each positive twice makes it easier to memorise them. best.pt is from epoch 20, so the evaluated model is unaffected; a future os2 run could stop earlier or keep mosaic on longer.
- **Caveat:** best.pt is picked on val by Ultralytics (for every run), so the best-epoch numbers are slightly optimistic; the +0.026 is still well above the ~0.008 run-to-run gap seen between n640 and s640.
- **Which model is better depends on the metric:** os2 for boxes (mAP), tie for "does this X-ray have pneumonia". The RSNA competition metric (box-level, punishes boxes on healthy images) is the natural tie-breaker, and it's the next deliverable anyway.

### RSNA competition metric: the two finalists (val, 2026-11-28)

| | baseline_n640 | **n640_os2** |
|---|---|---|
| **RSNA score** (box conf cutoff chosen on val) | 0.200 @ conf 0.13 | **0.234** @ conf 0.17 |
| AP view · PA view | 0.224 · 0.114 | **0.249 · 0.178** |
| Pneumonia images only | 0.247 | **0.322** |
| Images counted (pneumonia + healthy images that got a box) | 1,113 | 1,242 |
| Score across cutoffs 0.10 / 0.15 / 0.20 / 0.25 / 0.30 | 0.190 / 0.195 / 0.177 / 0.156 / 0.127 | 0.199 / 0.221 / 0.223 / 0.217 / 0.192 |

**Takeaways**

- **`n640_os2` wins clearly:** 0.234 vs 0.200 (+17%). It puts boxes on more healthy images (1,242 vs 1,113 images counted, each such image scores 0), but its boxes on pneumonia images are much better (0.322 vs 0.247), which more than pays for it. The biggest gain is on PA images (0.114 → 0.178).
- Its score is also **flatter around the best cutoff** (≥ 0.217 for any cutoff 0.15–0.25), so the chosen cutoff is less fragile.
- The best RSNA box cutoff (0.17) is close to os2's best-F1 image threshold (0.175): both point at the same operating zone.
- For context: winning Kaggle teams scored roughly 0.25 on the competition's final (private) test set. Different images and labelling, so this is only a ballpark, but 0.23 on val is in the same range for a single 2.5M-parameter nano model.
- **Decision: `n640_os2` is the final model.** Its val-chosen thresholds (image operating points + RSNA box cutoff 0.17) are stored in its `eval_val.json` and will be applied unchanged to test.

### Final test evaluation: `n640_os2` (2026-11-28, run once)

Test split: 4,003 images (902 pneumonia, 1,451 boxes), never used for any decision. All thresholds come from val,
unchanged. Files: `runs/detect/n640_os2/eval_test.json`, `eval_test_scores.csv`, `eval_test_boxes.csv`, `eval_test/` (plots).

| Metric | Val | **Test (headline)** |
|---|---|---|
| **Image ROC-AUC** / PR-AUC | 0.900 / 0.726 | **0.880** / 0.667 |
| AP AUC · PA AUC | 0.842 · 0.904 | 0.828 · 0.864 |
| 90%-sens threshold (0.054): sens / spec | 0.900 / 0.728 | **0.884 / 0.715** |
| 80%-sens threshold (0.108): sens / spec | 0.800 / 0.818 | **0.777 / 0.813** |
| Best-F1 threshold (0.175): sens / spec · F1 | 0.683 / 0.894 · 0.667 | 0.642 / 0.885 · 0.630 |
| **RSNA competition metric** (box conf 0.17) | 0.234 | **0.194** |
| RSNA AP · PA · pneumonia-only | 0.249 · 0.178 · 0.322 | 0.215 · 0.123 · 0.274 |
| Box mAP50 / mAP50-95 | 0.409 / 0.157 | **0.350** / 0.140 |
| Box confusion @ 0.25 (TP / FP / FN) | 564 / 446 / 860 | 508 / 491 / 943 |

Consistency checks passed (TP + FN = 1,451 test boxes, no warnings).

**Takeaways**

- **Test is lower than val on every metric**, as expected and by a meaningful amount (AUC −0.02 is ~3× its standard error). Everything was selected on val: the best epoch (best.pt), the winning run out of four, and every threshold. Each choice fits val's quirks a little, and test exposes that optimism. This is exactly why test was held out, and why the **test numbers are the ones to report**.
- **The thresholds transfer well.** The "90% sensitivity" cutoff from val still catches 88.4% of pneumonia on test (80% → 77.7%), and specificity barely moves (0.715 vs 0.728). The operating points are reliable.
- **Box-level metrics drop most** (mAP50 −0.06, RSNA −0.04). The box-level best epoch was picked on a noisy val curve, so it carries the most selection optimism.
- **PA is the weak spot on test:** AUC 0.864 (vs 0.904 on val), and sensitivity at the 90% threshold is only 0.83. PA pneumonia is rarer (~9% of PA images) and gets lower scores.
- Headline for the write-up: **image-level ROC-AUC 0.88; at a screening threshold it catches 88% of pneumonia cases with 72% specificity; RSNA competition score 0.19 (winning teams ~0.25 on their own test set); a 2.5M-parameter model small enough to run in a browser.**

## What's next

In order, one step at a time:

1. ~~**Cluster data setup**, then the **smoke run** on the cluster.~~ Done.
2. ~~**Choose the baseline config.**~~ Decided: `yolo26n` at 640 px (fast reference). `yolo26s` at 640–768 px is the first bigger-model experiment.
3. ~~**Train the baseline and evaluate it on val.**~~ Done; see [Results](#results).
4. ~~**Threshold analysis.**~~ Done; see [Results](#results).
   ~~**yolo26s 640 px**~~ Done: no real gain over nano (mAP50 0.391 vs 0.383; AUC and best F1 identical). Model size is not the lever at 640 px.
   ~~**`n1024`**~~ Done: worse box mAP (0.338), same image AUC. Resolution isn't the lever, so `s1024` is dropped.
   ~~**`n640_os2`**~~ Done: best box mAP50 (0.409), image-level unchanged. Finalists: `baseline_n640` and `n640_os2`.
   **Now: the deliverables.** Plan (2026-11-28):
   1. ~~RSNA competition metric~~ Done: os2 0.234 vs baseline 0.200.
   2. ~~Pick the final model~~ **`n640_os2`**; thresholds locked in its `eval_val.json`.
   3. ~~Final test evaluation~~ Done 2026-11-28 (see [Results](#results)). **The test set is now spent: no more tuning or model changes.** Rerun skipped by decision.
   4. ~~ONNX export~~ Done 2026-11-28: `runs/detect/n640_os2/weights/best.onnx` (9.8 MB, fp32, opset 17, input 1×3×640×640, output 1×300×6, no NMS needed) + `model_meta.json` (preprocessing recipe, val thresholds, test metrics). **Verified on 200 val images: ONNX with the hand-written preprocessing matches PyTorch** (image score max diff 0.0009, top-box IoU 1.000 on all 67 images with a box ≥ 0.1). The exporter's "aten::index ... negative values" warning is harmless here; the check proves the outputs match.
   5. ~~Results charts~~ Done 2026-11-28: `src/make_charts.py` → `assets/results/` (6 PNGs: `roc_pr`, `threshold_tradeoff`, `roc_by_view`, `experiments`, `training_curves`, `examples`). Built only from saved evaluation files (no model runs); validated colourblind-safe palette, direct labels.
   6. **Next:** the inference website (`web/`). Plan below.

### Website plan (decided 2026-11-28)

**Decisions:** plain HTML/CSS/JS (no framework, no build step) · hosted on **GitHub Pages** from this repo's `web/` folder via a GitHub Action · **4–6 RSNA test X-rays as one-click samples** (with attribution; check Kaggle's data terms before publishing) · PNG/JPG only (DICOM maybe later) · **styled like the portfolio** (kiranmalla.com.np, repo `kmsmeng/Portfolio_Website`): fonts Source Serif 4 / Inter / JetBrains Mono, white background, ink `#111111`, grey `#767676`, lines `#e4e4e4`, accent `#1a3a8f`, 800 px column; light only, like the portfolio.

**Page:** (1) *Try it*: drag-drop or pick a sample → model runs in the browser (nothing uploaded) → X-ray with boxes + overall score; threshold slider with presets *Screening* / *Balanced* / *Strict* (val-chosen thresholds from `model_meta.json`); samples can toggle the radiologist's boxes. (2) *How well it works*: test headline numbers + the charts. (3) *About*: data, method, experiments, limitations (label-noise ceiling, weaker on PA), "not a medical device" disclaimer, links.

**Tech:** ONNX Runtime Web from a CDN (WebGPU when available, else single-threaded WASM: GitHub Pages can't send the cross-origin-isolation headers that multi-threaded WASM needs; expect ~0.5–1 s per image). JS preprocessing = the recipe verified in Python (`export.py`): letterbox to 640 (bilinear, pad 114 centred), RGB, ÷255, NCHW. Output `[1, 300, 6]` → undo letterbox → draw on canvas.

**Layout:** `web/index.html`, `web/style.css`, `web/js/` (`model.js`, `preprocess.js`, `draw.js`, `app.js`), `web/model/` (`best.onnx`, `model_meta.json`), `web/samples/` (images + `samples.json` with ground-truth boxes), `web/assets/` (charts). A small script copies the model, metadata, charts and samples into `web/` so they're reproducible; `web/model/best.onnx` gets un-ignored (9.8 MB). `.github/workflows/pages.yml` deploys `web/` (repo setting: Pages → Source: GitHub Actions).

**Steps (one at a time):**
| Step | What | Check |
|---|---|---|
| W1 | Scaffold + load model + run on one known test X-ray | **Parity:** browser score matches `eval_test_scores.csv` for that image. *Code done 2026-11-28; JS preprocessing verified bit-exact against OpenCV in Node (0 differing pixels on the 6 samples + a non-square crop). Browser check pending.* |
| W2 | Upload / drag-drop, sample gallery, boxes + score | Several images. *Code done 2026-11-28: 6-thumbnail gallery (256 px JPGs), drop zone + file picker (PNG/JPG), canvas with model boxes (orange, confidence tags) at native resolution, verdict + score. One threshold drives both the verdict and which boxes are drawn (default: val "balanced" 0.108), so "pneumonia likely" ⇔ at least one box shown. Parity table moved to a collapsible "Developer check". Restyled after feedback ("too large", "AI-ish") to match the portfolio: 420 px image beside a mono label/value list (like the portfolio's `.facts`), plain serif verdict, no coloured dots or dashed drop box (one-line upload link; the whole section accepts drops), terse mono status; stacks on phones. URL params: `?sample=N` opens a sample, `?parity=1` runs the developer check. Then, at the user's request, a side-by-side workspace: picker (3×2 thumbnails + upload link) on the left (15 rem), result on the right (verdict, X-ray, facts; a quiet placeholder before the first pick); stacked on phones. Then, to avoid scrolling: title shortened to "Finding pneumonia on chest X-rays", and the facts became one horizontal row of label-over-value cells (score · regions · threshold · radiologist · runtime) between the verdict and the image; the whole tool fits a 1280×1000 window. **Verified in headless Edge (WASM): layout at 1280 / 520 px; parity 4 of 6 samples ran (headless time budget), all within 0.0002 of Python.*** |
| W3 | Threshold slider + presets, radiologist-box toggle | Live updates. *Done 2026-11-28 (verified by headless screenshots): controls in the left column under the picker (no extra scrolling). Presets screening / balanced / strict = val thresholds 0.054 / 0.108 / 0.175 (`image_sens90` / `image_sens80` / `image_best_f1`); log-scale slider 0.01–0.6; live line "At t, on the test set: catches X% of pneumonia, clears Y% of healthy", computed exactly from `web/model/test_scores.json` (sorted test scores by label, 28 KB; reporting only). "Radiologist boxes" checkbox draws ground truth in aqua (samples only). Changing either re-renders without re-running the model. URL params: `?sample=N&t=0.05&truth=1`.* |
| W4 | Results + About sections (charts, metrics, disclaimer) | Read-through. *Done 2026-11-28 (checked by full-page headless screenshot): header nav `~/try ~/results ~/method ~/code`; **How well it works** (test headline row: AUC 0.88, screening 88%/72%, balanced 78%/81%, RSNA 0.19; ROC/PR, threshold trade-off, by-view ROC, examples, each with short prose); **How it was built** (data + frozen patient split, model/training on the P100, the four experiments with chart + training curve and the label-noise ceiling, honest val→test evaluation, browser/ONNX parity); **Limitations** (not a medical device, single dataset, scores aren't probabilities, pneumonia-only, uncertain labels); footer with RSNA / NIH ChestX-ray14 attribution. Numbers are hard-coded from `eval_test.json` (final; the test set is spent).* |
| W5 | Polish (mobile, loading states, errors) + deploy via Actions | Live URL on a phone. *Code done 2026-11-28: model download progress in the status (`model: downloading 45%` → `starting runtime`; the model is fetched as bytes and handed to ONNX Runtime, re-verified in headless Edge), portfolio favicon, link-preview meta tags (og:image = examples chart), "model still loading" error. `.github/workflows/pages.yml` publishes `web/` on pushes to main that touch `web/`. **Deployed 2026-11-28: https://kmsmeng.github.io/Pneumonia-Detection-Model/** (the first run failed with "Get Pages site failed / Not Found" because Pages wasn't enabled yet; after Settings → Pages → Source: GitHub Actions, a re-run succeeded). All files serve (model 9.8 MB, `application/octet-stream`); headless Edge shows the live page loading with the download progress. **Phone test found a bug:** every X-ray scored 0 ("no pneumonia" even at threshold 0.01) while the laptop worked, almost certainly the mobile WebGPU backend returning NaN/zeros. Fix: a startup self-check runs sample 01 per backend against its Python score and falls back to WASM if it doesn't match (verified locally). **Phone re-test after redeploy: works (2026-11-28). W5 done.*** |
| W6 | README write-up + update the portfolio's Pneumonia card (currently describes the old YOLOv8m/mAP 0.25 work) + "Live demo" link | *2026-11-28: README rewritten (demo link, test results table + charts, experiments table, method, full reproduce commands, layout, limitations, acknowledgements incl. USM HPC / NSF ACI 1626217). Portfolio card: image `assets/portfolio-card.png`, made by `src/make_card.py` after the user asked for a style like their food-classification card. Final: the original layout (input X-ray → YOLO26 backbone blocks / neck / detection head → detections + confidence table, with the model's real feature maps at 1/4–1/32 underneath), restyled because the colours and details looked "AI-ish". Now ink/grey hairlines, serif titles, mono labels, no bold; orange only for the model's boxes. Replacement HTML given to the user, shortened on request (new text + test numbers, "Live demo →" link). Pending: user updates the portfolio repo (and, optionally, double-checks the Kaggle / NIH terms for the public sample images). Everything else in the project is complete as of 2026-11-28.* |
   5. Results charts notebook → `assets/`.
   6. Inference website in `web/` (ONNX Runtime Web, in-browser, threshold slider).
   7. README write-up.
   (A 512 px run, TTA and a classifier gate stay optional.)
5. **Experiments, one change at a time, compared on val:**
   - Class imbalance: natural mix vs. oversampled pneumonia vs. fewer healthy images
   - Image size: 512 / 640 / 768 / 1024
   - Model size: n / s / m
   - Small extras: cosine LR schedule, CLAHE contrast preprocessing, test-time augmentation
6. **Match the real task:** pick the confidence threshold on val, implement the RSNA competition metric, and optionally add an image-level classifier to cut false alarms.
7. **Final:** evaluate the chosen model **once** on test, export it to ONNX, write up the results charts, and build the inference website.
