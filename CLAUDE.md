# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Fine-tunes Ultralytics YOLO26 as a single-class object detector (`pneumonia`) on the Kaggle RSNA Pneumonia Detection
Challenge dataset, evaluates it honestly, and serves it as an in-browser demo.

**Status: complete (2026-11-28).** Final model `runs/detect/n640_os2` (YOLO26n, 640 px, pneumonia oversampled ×2).
Test set (used once): image ROC-AUC 0.880, 90%-sensitivity threshold → sens 0.884 / spec 0.715, RSNA metric 0.194,
box mAP50 0.350. Live demo: https://kmsmeng.github.io/Pneumonia-Detection-Model/. The test set is spent: don't use it
for any further decisions.

`PIPELINE.md` explains every step, decision and result (status table, results sections, website plan). `README.md` is
the public write-up.

## Keeping the docs current

After finishing any piece of work, update the relevant docs as part of the same step, without waiting to be asked:

| File | Holds | Update when |
|---|---|---|
| `PIPELINE.md` | How each step works and why; status table, results, What's next | Any step completes, a decision is made, results come in |
| `CLAUDE.md` | Commands, layout, environment, gotchas | Commands, scripts, layout or environment change; a new gotcha turns up |
| `README.md` | Public write-up: results, experiments, method, reproduce | Setup steps or results change |
| `docs/MAGNOLIA_CLUSTER_GUIDE.md` | Project-independent cluster guide (commands, templates, errors and fixes, speeds) | New cluster fact, command, error/fix or timing (keep it project-independent) |
| `docs/Magnolia_HPC.md` | Raw archive: recovered cluster wiki + original survey outputs | New raw survey output or admin replies |
| `docs/PROJECT_REVIEW.md` | The original critique and phased plan (historical) | Only to add a dated status note; don't rewrite the critique |
| `docs/NOTES.md` | The user's research notes (verbatim) | Only if the user asks |

Work in small steps and let the user make the decisions between them. The user runs training/evaluation commands
themselves; give exact commands and explain the output.

## Commands

Run from the repo root with `.venv\Scripts\python.exe`:

```
python src/make_splits.py                               # ONCE: frozen train/val/test split -> splits/*.csv (refuses to overwrite)
python src/prepare_data.py [--clean]                    # splits -> data/yolo (PNG + labels + data.yaml)
python src/train.py --config configs/smoke.yaml --no-wandb   # ~2-minute end-to-end pipeline check
python src/train.py --config configs/n640_os2.yaml      # real run -> runs/detect/<name>/
python src/train.py --config configs/<x>.yaml --set workers=8 batch=32   # per-machine overrides of `train:` keys
python src/train.py --resume runs/detect/<name>         # continue an interrupted run (same W&B run)
python src/evaluate.py runs/detect/<name>               # val: box mAP, image AUC/sens/spec, operating points, RSNA metric, consistency checks
python src/evaluate.py runs/detect/<name> --split test --confirm-test   # one-time test evaluation (applies val's thresholds)
python src/rsna_metric.py runs/detect/<name>            # re-score the RSNA metric from saved eval_val_boxes.csv (no model needed)
python src/export.py runs/detect/<name>                 # -> weights/best.onnx + model_meta.json; fails if ONNX disagrees with PyTorch
python src/make_charts.py                               # results charts -> assets/results/*.png (final run hard-coded as n640_os2)
python src/build_web.py                                 # copy model, metadata, 6 samples, test scores, charts into web/
python src/make_card.py                                 # portfolio card diagram -> assets/portfolio-card.png
python -m http.server 8000 -d web                       # serve the website locally -> http://localhost:8000 (file:// won't work)
```

## Training and evaluation

- Configs: one YAML per experiment (`baseline`, `s640`, `n1024`, `n640_os2`, `smoke`). The config's `name` is the run
  directory and the W&B run name; `train.py` refuses to reuse a name. Everything under `train:` goes verbatim to
  Ultralytics `model.train()`. `train.py` starts the W&B run itself (config, split fingerprint, git commit) and
  Ultralytics' callback logs into it.
- Optional top-level config key `oversample_positives: N` (handled by `train.py`): each pneumonia training image is
  listed N times in `<run>/train_list.txt`, and the run trains on `<run>/data.yaml`. Val/test are untouched;
  `evaluate.py` always uses the config's original `data`. Side effect: it overwrites Ultralytics' label cache
  `data/yolo/labels/train.cache`; the next normal run rebuilds it (~1.5 min, harmless).
- Each run directory gets `config.yaml`, `provenance.json` (split fingerprint) and `wandb_id.txt`. `evaluate.py`
  refuses a run trained on a different split.
- `evaluate.py` writes `eval_<split>.json`, `eval_<split>_scores.csv` (per-image max-box score) and
  `eval_<split>_boxes.csv` (boxes with conf ≥ 0.01, original-pixel x/y/w/h). Operating thresholds (90%/80%
  sensitivity, best F1; overall and per view) and the RSNA box cutoff are **chosen on val only**; the test evaluation
  reuses them from `eval_val.json`.
- The split is 70/15/15 (18678/4003/4003 images, 22.5% positive), by patient, stratified on Target + view, seed 42.
  Never regenerate it with `--force` unless you intend to invalidate every trained model.
- mAP50 is not the RSNA competition metric (mean of TP/(TP+FP+FN) over IoU 0.40–0.75 per image; any prediction on a
  negative image scores 0; negatives with no predictions are skipped). That metric lives in `src/rsna_metric.py`.
- `src/export.py`: ONNX fp32, opset 17, fixed 640 input, end-to-end output `(1, 300, 6)` = x1 y1 x2 y2 conf cls in
  letterboxed pixels (no NMS). It verifies against PyTorch on 200 val images with a hand-written letterbox (bilinear
  resize, pad 114 centred, RGB, /255, NCHW), the recipe the website uses, and writes `model_meta.json`.

## Website (`web/`)

- Plain HTML/CSS/JS, no build step, deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main`
  that touches `web/` (the repo's Pages source must be "GitHub Actions"; otherwise `configure-pages` fails with "Get
  Pages site failed … Not Found"). After changing the model, charts or samples, re-run `src/build_web.py` and commit `web/`.
- `web/model/`, `web/samples/` and `web/assets/` are generated by `build_web.py`; `web/model/best.onnx` is deliberately
  not gitignored (Pages serves only committed files).
- `js/preprocess.js` reproduces OpenCV's INTER_LINEAR resize **bit-exactly** (11-bit fixed-point weights plus OpenCV's
  SIMD rounding `((b0*(r0>>4)>>16) + (b1*(r1>>4)>>16) + 2) >> 2`). Don't replace it with canvas scaling: browser
  downscaling filters would shift the scores.
- `js/model.js` loads ONNX Runtime Web 1.20.1 (`ort.webgpu.min.mjs` from jsDelivr), downloads the model with progress,
  tries WebGPU then single-threaded WASM, and maps boxes back to original pixels. **Startup self-check:** each backend
  must reproduce sample 01's Python score (tolerance 0.02) or it's dropped; on the user's phone WebGPU silently
  returned zeros for everything. Never remove this check.
- One threshold drives both the verdict (score ≥ t) and the drawn boxes (conf ≥ t). Default: val "balanced"
  (`image_sens80`). Presets screening / balanced / strict = `image_sens90` / `image_sens80` / `image_best_f1`. The
  slider only re-renders (the model doesn't re-run). The trade-off line uses `web/model/test_scores.json` (sorted test
  scores by label) for exact test sensitivity/specificity. URL params: `?sample=N`, `?t=`, `?truth=1`, `?parity=1`.
- The samples are the six X-rays picked by `make_charts.pick_examples()` (same as `examples.png`); `samples.json`
  stores each one's Python score for the parity check.
- The write-up sections in `web/index.html` and `README.md` hard-code the final numbers from
  `runs/detect/n640_os2/eval_test.json` / `eval_val.json`. If a number or chart changes, update both.
- Style: match the user's portfolio (kiranmalla.com.np: serif headings, mono labels, hairlines, label/value lists).
  Avoid "AI-ish" UI: no coloured status dots, badges/pills, gradients, emoji, dashed drop boxes, rainbow palettes or
  chatty microcopy. The same goes for images like `assets/portfolio-card.png`.
- Checking the site headlessly: serve `web/` on another port (e.g. 8123), then `msedge.exe --headless=new
  --disable-gpu --hide-scrollbars --window-size=1280,2000 --virtual-time-budget=40000 --screenshot=<png>
  "http://127.0.0.1:8123/?sample=2"`. Headless won't go below ~500 px wide, `performance.now()` reads 0 under the
  virtual time budget, and there's no WebGPU (WASM only).
- Deploy status is readable without auth: `https://api.github.com/repos/kmsmeng/Pneumonia-Detection-Model/actions/runs`.

## Cluster (Magnolia HPC, SLURM): see `docs/MAGNOLIA_CLUSTER_GUIDE.md`

The cluster copy (repo, venv, data) was deleted after the project finished. To train there again: clone, then

```
DATA_DIR=$HOME/pneumonia-data bash slurm/setup_env.sh   # login node: py3.11 venv, torch 2.5.1+cu124, data/ symlink, base weights
sbatch slurm/prepare_data.sbatch                        # CPU job: Kaggle download (.env) + unzip + prepare_data.py
sbatch slurm/train.sbatch configs/<x>.yaml [--set k=v]  # P100 job; re-submitting resumes if last.pt exists
```

- CentOS 7 / glibc 2.17 caps torch at 2.5.1 (laptop: 2.10); Ultralytics and albumentationsx are pinned identically in
  both requirements files. The cluster installs `requirements-cluster.txt` with `--only-binary=:all:`; resolved
  versions are in `requirements-cluster.lock.txt` (generated there by `setup_env.sh`).
- Always request `--gres=gpu:p100:1` (the K80 node is unusable). Every slurm script exports
  `SSL_CERT_FILE="$(python -m certifi)"` after activating the venv (the module Python can't find CA certs).
- `.gitignore` uses `/data` (no trailing slash): on the cluster `data` is a symlink, i.e. a file.
- `.env` copied from Windows has CRLF endings; `prepare_data.sbatch` loads it through `tr -d '\r'`.
- `setup_env.sh` swaps `opencv-python` for `opencv-python-headless` (the GUI build fails on the P100 node with
  `libxcb-shm...: undefined symbol`); `pip check` then reports opencv-python missing, which is expected.
- `kaggle` imports `six` without declaring it; both requirements files list `six`.
- More cluster errors and fixes are in the guide's troubleshooting table.

## Layout

- `src/`: pipeline scripts (shared paths in `src/common.py`). `configs/`: one YAML per experiment. `splits/`: the
  committed patient lists with view/age/sex metadata. `slurm/`: cluster job scripts. `web/`: the demo.
- `assets/results/*.png`: charts (README + website). `assets/portfolio-card.png`: the portfolio project-card image
  (input X-ray → YOLO26 diagram with the model's real feature maps → detections).
- `docs/`: background documents (see the docs table above).
- `notebooks/archive/main.ipynb`: the original all-in-one notebook (EDA lives here and isn't being redone). Paths are
  relative to `notebooks/archive/` (`../../data/...`; its images are in `notebooks/archive/assets/`). Its cells depend
  on in-memory state, and it needs a few extra packages listed at the bottom of `requirements.txt`.
- Gitignored, local only: `data/raw/` (training DICOMs + labels CSV), `data/yolo/` (generated dataset), `models/`
  (`yolo26n.pt`), `runs/` (the four experiment runs), `wandb/`, `.venv/`, `.env`.

## Environment

- Python 3.13 venv at `.venv/`. Install torch first (`pip install torch==2.10.0 torchvision==0.25.0 --index-url
  https://download.pytorch.org/whl/cu130`), then `pip install -r requirements.txt` (all pinned).
- GPU: RTX 3050 Laptop, 4 GB VRAM, Windows (2 DataLoader workers; more ran out of RAM). 1024 px training doesn't fit.
- `albumentationsx` is imported as `albumentations` (Ultralytics uses it for augmentation).
- Kaggle credentials: `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` env vars on the laptop; `.env` on
  the cluster. W&B: prefer Ultralytics' built-in logging over manual `wandb.log`, so the logged config can't drift.

## Data pipeline facts

- Raw: `data/raw/stage_2_train_images/{patientId}.dcm` plus `stage_2_train_labels.csv` (pixel `x, y, width, height`,
  top-left origin, one row per box). Every image is 1024×1024.
- `data/yolo/`: `images/{train,val,test}/*.png` (lossless, full resolution), `labels/{train,val,test}/*.txt` (empty for
  negatives), `data.yaml`. No offline augmentation. `prepare_data.py` skips existing files; rebuild with `--clean`.

## Gotchas

- Ultralytics ONNX export with `simplify=True` auto-runs `pip install onnxruntime-gpu` when CUDA is available. On
  Windows that fails partway (`WinError 5`) and leaves a mixed install. `export.py` sets `YOLO_AUTOINSTALL=false`.
  Repair: delete the orphan `onnxruntime_providers_cuda.dll`, then `pip install --force-reinstall --no-deps onnxruntime==1.32.0`.
- Exporting on the CPU hides the GPUs (`CUDA_VISIBLE_DEVICES`) for the rest of the process; a later `predict()` needs
  `device="cpu"` or it crashes with `Invalid device id`.
- The Ultralytics confusion matrix is indexed `[predicted, true]`, with an extra background row/column.
- RSNA boxes go straight into `matplotlib.patches.Rectangle((x, y), w, h)` over `imshow` with no transform.
- W&B's "Tried to log to step 30 that is less than the current step 31" at the end of training is harmless.
