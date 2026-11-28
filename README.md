# Pneumonia Detection on Chest X-rays

A YOLO26 nano object detector, fine-tuned to find and box pneumonia on chest X-rays (RSNA Pneumonia Detection
Challenge), evaluated on a held-out test set and exported to ONNX so it runs entirely in the browser.

**Live demo: [kmsmeng.github.io/Pneumonia-Detection-Model](https://kmsmeng.github.io/Pneumonia-Detection-Model/)**
(the image never leaves your device)

![Test X-rays: radiologist boxes vs. model boxes](assets/results/examples.png)

## Results

Final model `n640_os2` on the **test set** (4,003 X-rays, 902 with pneumonia). It was used exactly once, after
every decision had been made on the validation set.

| Metric | Test |
|---|---|
| Image-level ROC-AUC ("is this X-ray sick?") | **0.880** |
| Screening threshold (chosen on val for 90% sensitivity) | sensitivity **0.884**, specificity 0.715 |
| Balanced threshold (chosen on val for 80% sensitivity) | sensitivity **0.777**, specificity 0.813 |
| RSNA competition metric (mean precision, IoU 0.40–0.75) | **0.194** |
| Box mAP50 | 0.350 |
| Model | 2.4M parameters, 9.8 MB ONNX |

![ROC and precision-recall curves on the test set](assets/results/roc_pr.png)

- **Thresholds matter more than the library default.** At Ultralytics' default confidence of 0.25 the first
  model caught only 37% of pneumonia cases (validation). Thresholds chosen on validation transfer well to test:
  the 90%-sensitivity threshold caught 88.4%.
- **Weaker on PA X-rays** (test AUC 0.864 vs. 0.880 overall): pneumonia is rare in PA images (~9%) and gets
  lower scores.
- **Test is below validation on every metric** (AUC 0.900 → 0.880, RSNA 0.234 → 0.194): the expected cost of
  choosing the epoch, the experiment and the thresholds on validation. The test numbers are the ones to quote.

![Sensitivity and specificity vs. threshold](assets/results/threshold_tradeoff.png)

## Experiments

One change at a time, all compared on the validation set:

| Run | Change | Box mAP50 | Image AUC | Best F1 | RSNA |
|---|---|---|---|---|---|
| `baseline_n640` | YOLO26n, 640 px | 0.383 | 0.901 | 0.670 | 0.200 |
| `s640` | 4× larger model (YOLO26s) | 0.391 | 0.902 | 0.670 | — |
| `n1024` | full resolution (1024 px) | 0.338 | 0.900 | 0.672 | — |
| **`n640_os2`** | pneumonia images oversampled ×2 | **0.409** | 0.900 | 0.667 | **0.234** |

![Four experiments compared](assets/results/experiments.png)

- A bigger model and higher resolution didn't help. The pneumonia boxes are large (median ≈ 220 × 300 px on a
  1024 px image), so there's no small detail to recover.
- Oversampling improved the boxes and the competition metric, so it became the final model (best epoch 20;
  it overfits after that).
- Whole-image AUC stayed at ≈ 0.90 in every run. When very different models hit the same ceiling, the limit is
  most likely label noise: radiologists often disagree on pneumonia.

## Method

- **Data:** [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge),
  26,684 frontal X-rays from the NIH ChestX-ray14 dataset with radiologist-drawn boxes (22.5% positive).
- **Split:** frozen once, by patient, 70 / 15 / 15, stratified on the label and the view (AP/PA). Every run
  records the split's fingerprint, and evaluation refuses a run trained on a different split.
- **Preprocessing:** DICOM → lossless 8-bit PNG at full 1024 × 1024; YOLO labels; healthy images kept as
  background. Augmentation happens on the fly (mosaic, flips, shifts, brightness).
- **Training:** Ultralytics 8.4.14, COCO-pretrained YOLO26n, 640 px, 30 epochs, batch 16, on one Tesla P100
  (university SLURM cluster, 3–7 h per run). Tracked in Weights & Biases.
- **Evaluation** (`src/evaluate.py`): box mAP, plus image-level ROC/PR-AUC with operating points (90% / 80%
  sensitivity, best F1) **chosen on validation and applied unchanged to test**, per-view breakdowns, the
  RSNA competition metric (`src/rsna_metric.py`), and consistency checks between the metrics.
- **Browser:** ONNX export (opset 17, end-to-end output, no NMS), verified against PyTorch on 200 images.
  The website re-implements OpenCV's resize bit-exactly in JavaScript and checks itself against Python's scores
  at startup (falling back from WebGPU to WebAssembly if a GPU returns wrong results).

## Reproduce

Python 3.13; a CUDA GPU for training (or a SLURM cluster, see below).

```bash
git clone https://github.com/kmsmeng/Pneumonia-Detection-Model.git
cd Pneumonia-Detection-Model
python -m venv .venv
.venv\Scripts\activate                 # Windows  (Linux/macOS: source .venv/bin/activate)

# PyTorch first: this is the CUDA 13.0 build. For another CUDA version, run `nvidia-smi` and pick the
# matching command at https://pytorch.org/get-started/locally/ (keep torch==2.10.0)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt        # all versions pinned
```

**Data:** accept the competition rules on Kaggle, make your Kaggle credentials available (either
`~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables; the cluster script reads
them from a `.env` file instead), then:

```bash
kaggle competitions download -c rsna-pneumonia-detection-challenge -p data/
python -m zipfile -e data/rsna-pneumonia-detection-challenge.zip data/raw
```

**Pipeline:**

```bash
python src/prepare_data.py                                # DICOM -> data/yolo (PNG + labels) from the committed split
python src/train.py --config configs/smoke.yaml --no-wandb  # 2-minute end-to-end check
python src/train.py --config configs/n640_os2.yaml        # the final model -> runs/detect/n640_os2/
python src/evaluate.py runs/detect/n640_os2               # validation: metrics + thresholds
python src/evaluate.py runs/detect/n640_os2 --split test --confirm-test   # once, at the very end
python src/export.py runs/detect/n640_os2                 # ONNX + check vs. PyTorch
python src/make_charts.py                                 # charts -> assets/results/
python src/build_web.py                                   # copy model, samples, charts into web/
python -m http.server 8000 -d web                         # demo at http://localhost:8000
```

The split in `splits/` is committed, so results are reproducible; `src/make_splits.py` only needs to run for a
fresh split. One config per experiment lives in `configs/`.

**On a SLURM cluster:** `slurm/setup_env.sh` builds the environment (it handles an old CentOS 7 / glibc 2.17
system), `slurm/prepare_data.sbatch` downloads and prepares the data, and `slurm/train.sbatch <config>` trains
on one GPU, resuming automatically if re-submitted. See [`docs/MAGNOLIA_CLUSTER_GUIDE.md`](docs/MAGNOLIA_CLUSTER_GUIDE.md).

## Repository layout

```
src/        pipeline: make_splits, prepare_data, train, evaluate, rsna_metric, export, make_charts, build_web
configs/    one YAML per experiment
splits/     the frozen train / val / test patient lists
slurm/      cluster job scripts
web/        the in-browser demo (deployed to GitHub Pages by .github/workflows/pages.yml)
assets/     README and website images
docs/       background: original project review, research notes, cluster guide
notebooks/  the original all-in-one notebook (archived)
```

[`PIPELINE.md`](PIPELINE.md) documents every step, decision and result in detail.

## Limitations

This is a portfolio project, **not a medical device**. It was trained on a single public dataset; on X-rays
from other hospitals or scanners its accuracy is unknown. Scores rank images but aren't probabilities, it only
knows pneumonia vs. not, and its labels come from radiologists who often disagree.

## Data and acknowledgements

Images: NIH Clinical Center ChestX-ray14 dataset. Pneumonia annotations: RSNA and the Society of Thoracic
Radiology, released as the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge)
(2018). Model: [Ultralytics YOLO26](https://docs.ultralytics.com/). Training ran on The University of Southern
Mississippi's HPC (Magnolia), supported by NSF MRI grant ACI 1626217.
