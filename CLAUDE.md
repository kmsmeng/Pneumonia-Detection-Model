# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Fine-tunes Ultralytics YOLO26 as a single-class object detector (`pneumonia`) on the Kaggle RSNA Pneumonia Detection Challenge dataset. It outputs bounding boxes for pneumonia regions on chest X-rays. The end goals are a well-evaluated model, a results write-up with metrics charts for a portfolio site, and an inference website (planned: ONNX export run in the browser, living in `web/`).

`PIPELINE.md` explains each pipeline step, why it's done that way, and the current project status. Keep its status table updated as steps complete. `PROJECT_REVIEW.md` holds the original critique and a phased plan. Read it before changing the pipeline. Its key point: the existing `runs/detect/medical_imaging_v4` weights are a nano model at 640 px, trained in February 2026 on an older split, not the yolo26m/1024 config the notebook describes. Treat all existing metrics as untrustworthy until the model is retrained on a frozen train/val/test split.

## Keeping the docs current

After finishing any piece of work, update the relevant docs as part of the same step, without waiting to be asked:

| File | Holds | Update when |
|---|---|---|
| `PIPELINE.md` | How each pipeline step works and why; the **status table** and **What's next** | Any step completes, a decision is made, the pipeline or a config changes, results come in |
| `CLAUDE.md` | Commands, layout, environment, gotchas | Commands, scripts, layout or environment change; a new gotcha turns up |
| `MAGNOLIA_CLUSTER_GUIDE.md` | Project-independent cluster guide: commands, job templates, env recipe, errors and fixes, measured speeds | Any new cluster fact, command, error/fix or timing (keep it project-independent) |
| `Magnolia_HPC.md` | Raw archive: recovered wiki + original survey outputs | New raw survey output or admin replies |
| `PROJECT_REVIEW.md` | The original critique and phased plan (historical) | Only to add a dated status note; don't rewrite the critique |
| `README.md` | Public summary, setup, results | Setup steps change; final results and demo are ready |
| `NOTES.md` | User's research notes (verbatim) | Only if the user asks |

Work in small steps and let the user make the decisions between them.

## Commands

Run from the repo root with `.venv\Scripts\python.exe`:

```
python src/make_splits.py                               # ONCE: frozen train/val/test split -> splits/*.csv (refuses to overwrite)
python src/prepare_data.py [--clean]                    # splits -> data/yolo (PNG + labels + data.yaml)
python src/train.py --config configs/smoke.yaml --no-wandb   # ~2-minute end-to-end pipeline check
python src/train.py --config configs/baseline.yaml      # real run -> runs/detect/<name>/
python src/train.py --config configs/baseline.yaml --set workers=8 batch=32   # per-machine overrides of `train:` keys
python src/train.py --resume runs/detect/<name>         # continue an interrupted run (same W&B run)
python src/evaluate.py runs/detect/<name>               # val: box mAP + image-level AUC/sens/spec + threshold operating points + consistency checks
python src/evaluate.py runs/detect/<name> --split test --confirm-test   # final, one-time test evaluation (needs eval_val.json: applies val's thresholds)
python src/rsna_metric.py runs/detect/<name>            # re-score the RSNA metric from saved eval_val_boxes.csv (no model needed)
python src/export.py runs/detect/<name>                 # -> weights/best.onnx + model_meta.json; fails if ONNX disagrees with PyTorch
python src/make_charts.py                               # results charts -> assets/results/*.png (from saved eval files; final run hard-coded as n640_os2)
python src/build_web.py                                 # copy model + metadata + 6 sample X-rays + charts into web/ (run after export.py / make_charts.py)
python src/make_card.py                                 # portfolio card diagram -> assets/portfolio-card.png (input -> YOLO26 with real feature maps -> detections)
python -m http.server 8000 -d web                       # serve the website locally -> http://localhost:8000 (file:// won't work)
```

- The config's `name` is the run directory and the W&B run name. `train.py` refuses to reuse an existing name. A new experiment means a new config file.
- Everything under `train:` in a config goes verbatim to Ultralytics `model.train()`. `train.py` starts the W&B run itself (logging the config, split fingerprint and git commit), and Ultralytics' callback logs into that same run.
- Optional top-level config key `oversample_positives: N` (handled by `train.py`, not passed to Ultralytics): each pneumonia training image is listed N times in `<run>/train_list.txt`, and the run trains on `<run>/data.yaml`. Val/test are untouched, and `evaluate.py` always uses the config's original `data`. Side effect: Ultralytics names its label cache after the labels folder, so an oversampled run overwrites `data/yolo/labels/train.cache`, and the next normal run rebuilds it (~1.5 min, harmless).
- Each run directory gets `config.yaml`, `provenance.json` (split fingerprint) and `wandb_id.txt`. `evaluate.py` refuses to evaluate a run trained on a different split.
- `evaluate.py` writes `eval_<split>.json`, `eval_<split>_scores.csv` (per-image max-box score) and `eval_<split>_boxes.csv` (all boxes with conf ≥ 0.01, original-pixel x/y/w/h). It also reports the RSNA competition metric (`src/rsna_metric.py`), whose box-confidence cutoff is chosen on val and reused on test. Operating thresholds (90%/80% sensitivity, best F1; overall and per view) are **chosen on val only**. The test evaluation reuses them from `eval_val.json` and never re-picks them.
- The split is 70/15/15 (18678/4003/4003 images, 22.5% positive), stratified on Target + view, seed 42. Never regenerate it with `--force` unless you are intentionally invalidating every trained model.

### Cluster (Magnolia HPC, SLURM): see `MAGNOLIA_CLUSTER_GUIDE.md` (raw survey in `Magnolia_HPC.md`)

```
DATA_DIR=$HOME/pneumonia-data bash slurm/setup_env.sh   # once, on the login node: py3.11 venv, torch 2.5.1+cu124, data/ symlink, base weights
sbatch slurm/prepare_data.sbatch                        # CPU job: Kaggle download + unzip + prepare_data.py
sbatch slurm/train.sbatch configs/<x>.yaml [--set k=v]  # P100 job; re-submitting resumes if last.pt exists
srun -p gpu --gres=gpu:p100:1 --cpus-per-task=4 --mem=16G --time=00:30:00 bash -c \
  'module load python/3.11.5 && source .venv/bin/activate && export SSL_CERT_FILE="$(python -m certifi)" && python src/evaluate.py runs/detect/<name>'   # evaluate on a P100
```

- The cluster runs CentOS 7 (glibc 2.17), which caps torch at 2.5.1. The laptop uses torch 2.10, and Ultralytics is pinned to the same version on both.
- The cluster installs from `requirements-cluster.txt` with `--only-binary=:all:`. Many of the laptop's exact pins (numpy 2.3+, pandas 3) have no glibc-2.17 wheels, and building from source fails. The resolved versions are frozen into `requirements-cluster.lock.txt`. Keep `ultralytics` and `albumentationsx` pinned identically in both requirements files.
- Always request `--gres=gpu:p100:1`. The K80 node is unusable.
- The cluster's Python (`module python/3.11.5`) can't find the system CA certificates, so urllib HTTPS fails with `CERTIFICATE_VERIFY_FAILED`. Every slurm script exports `SSL_CERT_FILE="$(python -m certifi)"` after activating the venv. Keep that line in any new cluster script.
- Data on the cluster currently lives in `$HOME/pneumonia-data` (`data/` symlink), because there's no scratch directory yet.
- `.gitignore` uses `/data` (no trailing slash) on purpose. On the cluster `data` is a symlink, i.e. a file, and `data/` only matches directories.
- A `.env` copied from Windows has CRLF line endings. Sourcing it in bash fails (`$'\r': command not found`, shown as just `: command not found`) and leaves `\r` on the values. `prepare_data.sbatch` loads it through `tr -d '\r'`. Do the same anywhere else `.env` is sourced, or fix the file once with `sed -i 's/\r$//' .env`.
- On the P100 node, the regular `opencv-python` wheel fails to import (`libxcb-shm...: undefined symbol: xcb_send_request_with_fds`). Its bundled X11 libs clash with the node's system libs. `setup_env.sh` swaps it for `opencv-python-headless` (same `cv2`, same version), after which `pip check` reports opencv-python missing; that's expected. CPU nodes don't have this problem.
- The `kaggle` package (2.0.0 and 2.2.5) imports `six` without declaring it. Both requirements files list `six` explicitly. Without it: `ModuleNotFoundError: No module named 'six'`.
- `srun` blocks the terminal until a GPU frees up, and dies if the terminal closes. When both P100s are busy (`squeue -p gpu`), prefer an `sbatch` job, or evaluate on the laptop. The laptop has the identical split and data, so `scp` the run directory down (best.pt is ~5 MB) and run `evaluate.py` there.
- At the end of training, W&B logs "Tried to log to step 30 that is less than the current step 31". This is harmless: an Ultralytics quirk where the final validation is logged out of order.
- `sacct` may fail with "Connection refused" (the cluster's accounting DB is down). Read the job log in `slurm/logs/` instead.
- `requirements-cluster.lock.txt` is generated on the cluster by `setup_env.sh` and **should** be committed from there.
- Compute nodes have internet, so W&B logs online.
- Submit from the repo root. Logs go to `slurm/logs/`.
- In an interactive login shell, activate first: `module load python/3.11.5 && source .venv/bin/activate`. Otherwise `wandb`, `yolo` and the project's `python` aren't on PATH. Job scripts do this themselves.

## Layout

- `notebooks/archive/main.ipynb` is the original all-in-one notebook (download → EDA → preprocessing → augmentation → training → eval). It is kept for reference. Its paths are rewritten relative to `notebooks/archive/` (`../../data/...`), and its cells depend on in-memory state from earlier cells.
- `NOTES.md` holds the research notes and TODOs copied from the end of that notebook.
- `src/` holds the pipeline scripts, with shared paths in `src/common.py`. `configs/` holds one YAML per experiment. `splits/` holds the committed patientId CSVs with view/age/sex metadata.
- `src/export.py` exports to ONNX (fp32, opset 17, fixed 640 input, end-to-end output `(1, 300, 6)` = x1 y1 x2 y2 conf cls in letterboxed pixels, no NMS needed). It verifies against PyTorch with a hand-written letterbox (resize bilinear, pad 114 centred, RGB, /255, NCHW), the same recipe the website must use, and writes `model_meta.json` with that recipe and the val-chosen thresholds. Needs `onnxruntime` (pinned in requirements.txt).
- The final model is `runs/detect/n640_os2`. The test set has been used (2026-11-28); don't use it for any further decisions.
- `src/make_charts.py` builds the results charts in `assets/results/` from the saved `eval_*.json` / `eval_*_scores.csv` / `eval_*_boxes.csv` and `results.csv` files. It uses a validated colourblind-safe palette (blue `#257de0`, orange `#f47230`, aqua `#00b894`) with direct labels.
- `web/` is the inference website: plain HTML/CSS/JS, no build step, deployed to GitHub Pages; the plan is in PIPELINE.md, "Website plan". `js/preprocess.js` reproduces OpenCV's INTER_LINEAR resize **bit-exactly** (11-bit fixed-point weights plus OpenCV's SIMD rounding `((b0*(r0>>4)>>16) + (b1*(r1>>4)>>16) + 2) >> 2`). Don't replace it with canvas scaling: browsers' downscaling filters would shift the scores. `js/model.js` loads ONNX Runtime Web 1.20.1 (`ort.webgpu.min.mjs` from jsDelivr), tries WebGPU then single-threaded WASM, and maps boxes back to original pixels. `web/model/`, `web/samples/` and `web/assets/` are generated by `src/build_web.py`; `web/model/best.onnx` is deliberately not gitignored.
- In the website, a single threshold drives both the verdict (image score ≥ t) and which boxes are drawn (conf ≥ t), so "pneumonia likely" always comes with at least one visible box. The default is the val-chosen "balanced" (`image_sens80`) threshold from `model_meta.json`. `js/draw.js` draws at the image's native resolution and lets CSS scale it.
- Website style: match the portfolio's quiet editorial look (serif headings, mono labels, hairlines, label/value lists). Avoid "AI-ish" UI: no coloured status dots, badges/pills, gradients, emoji, dashed drop boxes or chatty microcopy (the user's feedback, 2026-11-28).
- Headless screenshots for checking the site: serve `web/` on another port (e.g. 8123), then `msedge.exe --headless=new --disable-gpu --hide-scrollbars --window-size=1280,2000 --virtual-time-budget=40000 --screenshot=<png> "http://127.0.0.1:8123/?sample=2"`. Headless won't go below ~500 px wide (use 520 for "mobile"), and `performance.now()` timings read 0 under the virtual time budget.
- **Startup self-check (2026-11-28):** on the user's phone, WebGPU ran without errors but every score came out 0 (likely NaN/garbage from the mobile GPU), so every X-ray looked healthy. `loadModel()` now runs sample 01 on each backend and compares it with its Python score (`samples.json`, tolerance 0.02). A backend that fails is released and the next one (WASM) is used; the status then shows e.g. `wasm (webgpu failed self-check)`. Never remove this check.
- The website's threshold controls (presets, log-scale slider, radiologist-box toggle) only re-render: the model's full box list is kept, so nothing re-runs. The trade-off line uses `web/model/test_scores.json` (sorted test-set scores by label, written by `build_web.py`) with a binary search, giving exact test sensitivity/specificity at any threshold. URL params: `?sample=N`, `?t=<threshold>`, `?truth=1`, `?parity=1`.
- The website's write-up sections (`#results`, `#method`, `#limits` in `web/index.html`) hard-code the final test numbers from `runs/detect/n640_os2/eval_test.json` and show the charts copied into `web/assets/`. If a number or chart ever changes, update both.
- Deployment: `.github/workflows/pages.yml` uploads `web/` as the GitHub Pages artifact on every push to `main` that touches `web/` (or via a manual run). The repo's Pages source must be "GitHub Actions"; without it, `configure-pages` fails with "Get Pages site failed … Not Found". Live at `https://kmsmeng.github.io/Pneumonia-Detection-Model/` (the og:image meta tag assumes this URL). The run status is readable without auth from `https://api.github.com/repos/kmsmeng/Pneumonia-Detection-Model/actions/runs`; the `/pages` endpoint returns 404 without auth even when Pages is on. After changing the model, charts or samples, re-run `src/build_web.py` and commit `web/`.
- The sample X-rays are picked by `make_charts.pick_examples()`, so they're the same six images as `examples.png`. `samples.json` stores each one's Python score for the browser parity check. EDA is complete in the archived notebook and is not being redone.
- `assets/` holds images for the README and site: `assets/results/*.png` (charts, used by README.md and copied to `web/assets/`) and `assets/portfolio-card.png` (the portfolio's project-card image, made by `src/make_card.py`: a pipeline diagram in the style of the user's food-classification card, with the final model's real backbone feature maps for sample 02, captured with forward hooks).
- `README.md` is the public write-up (results, experiments, method, reproduce). It hard-codes the final test and val numbers, like the website does.
- Gitignored and kept local only: `data/raw/` (extracted Kaggle data), `data/yolo/` (generated YOLO dataset), `models/` (base weights such as `yolo26m.pt`), `runs/` (Ultralytics outputs), `wandb/`, `.venv/`, `.env`.

## Environment

- Python 3.13 venv at `.venv/`. Run scripts with `.venv\Scripts\python.exe`.
- Setup: install torch first (`pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130`), then `pip install -r requirements.txt`. All versions are pinned.
- GPU: an RTX 3050 Laptop with 4 GB VRAM. Large models at imgsz 1024 (for example yolo26m with batch 8) will probably run out of memory. Prefer n/s models at 512–640, or use `batch=-1` (auto batch).
- `albumentationsx` (in requirements) is imported as `albumentations`.
- `.env` provides `KAGGLE_USERNAME` / `KAGGLE_KEY`. W&B is used for experiment tracking. Prefer Ultralytics' built-in W&B logging over manual `wandb.log` of hyperparameters, so the logged config can't drift from the real training args.

## Data pipeline facts

- Raw: `data/raw/stage_2_train_images/{patientId}.dcm`, plus `stage_2_train_labels.csv` (pixel `x, y, width, height`, top-left origin, one row per box, so one patient can have several rows). Every image is 1024×1024.
- YOLO dataset `data/yolo/` (built by `prepare_data.py`): `images/{train,val,test}/*.png` (lossless, full 1024 resolution), `labels/{train,val,test}/*.txt`, and `data.yaml` (`nc: 1`, `names: [pneumonia]`). Negative images get an **empty** `.txt` label file. There is no offline augmentation; Ultralytics augments at train time.
- `prepare_data.py` skips files that already exist. After changing preprocessing, rebuild with `--clean`.

## Gotchas

- Ultralytics ONNX export with `simplify=True` auto-runs `pip install onnxruntime-gpu` whenever CUDA is available. On Windows this fails partway (`WinError 5 Access is denied` on the loaded `onnxruntime_providers_shared.dll`) and leaves a **mixed install**: the GPU build's `onnxruntime.dll` plus an orphan 187 MB `onnxruntime_providers_cuda.dll`. `export.py` sets `YOLO_AUTOINSTALL=false` to prevent it. To repair: delete the orphan DLL, then `pip install --force-reinstall --no-deps onnxruntime==1.32.0`.
- Exporting on the CPU hides the GPUs (Ultralytics sets `CUDA_VISIBLE_DEVICES`) for the rest of the process, so a later `predict()` without `device="cpu"` crashes with `AssertionError: Invalid device id`.

- The Ultralytics confusion matrix is indexed `[predicted, true]` and has an extra background row/column.
- RSNA boxes go straight into `matplotlib.patches.Rectangle((x, y), w, h)` over `imshow` with no transform.
- mAP50 is not the RSNA competition metric (mean of TP/(TP+FP+FN) over IoU 0.40–0.75 per image; any prediction on a negative image scores 0; negatives with no predictions are skipped). That metric lives in `src/rsna_metric.py`.
