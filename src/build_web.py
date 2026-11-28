"""Copy everything the website needs into web/, so web/ is self-contained (GitHub Pages serves only that folder).

    python src/build_web.py

Writes:
    web/model/best.onnx, web/model/model_meta.json   from runs/detect/<final>/weights/ (run export.py first)
    web/model/test_scores.json                        sorted test-set image scores by label (slider trade-off text)
    web/samples/sample-N.png (+ 256 px sample-N-thumb.jpg for the gallery) + web/samples/samples.json
        the six test X-rays from examples.png, with the radiologist's boxes and the score Python gave each
        image (eval_test_scores.csv), which the page uses for its browser-vs-Python parity check
    web/assets/*.png                                  the results charts (run make_charts.py first)
"""

from __future__ import annotations

import json
import shutil

import cv2
import numpy as np
import pandas as pd

from common import ROOT, RUNS_DIR, YOLO_DIR
from make_charts import FINAL, OUT as CHARTS_DIR, load_json, pick_examples

WEB = ROOT / "web"


def main() -> None:
    # Model + metadata
    weights = RUNS_DIR / FINAL / "weights"
    (WEB / "model").mkdir(parents=True, exist_ok=True)
    for name in ("best.onnx", "model_meta.json"):
        if not (weights / name).exists():
            raise SystemExit(f"{weights / name} missing: run `python src/export.py runs/detect/{FINAL}` first.")
        shutil.copy2(weights / name, WEB / "model" / name)

    # Samples: the same six test X-rays as examples.png
    test = load_json(FINAL, "test")
    scores = pd.read_csv(RUNS_DIR / FINAL / "eval_test_scores.csv")
    picks, _, gts, _ = pick_examples(test, scores)
    (WEB / "samples").mkdir(parents=True, exist_ok=True)
    samples = []
    for i, (row, title) in enumerate(picks, start=1):
        file, thumb = f"sample-{i}.png", f"sample-{i}-thumb.jpg"
        src = YOLO_DIR / "images" / "test" / f"{row.patientId}.png"
        shutil.copy2(src, WEB / "samples" / file)   # full PNG: what the model runs on (exact parity)
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(WEB / "samples" / thumb), cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        boxes = gts[gts.patientId == row.patientId][["x", "y", "width", "height"]].round(1).to_numpy().tolist()
        samples.append({
            "file": file,
            "thumb": thumb,
            "title": title,
            "view": row.view,
            "label": "pneumonia" if row.Target == 1 else "healthy",
            "radiologist_boxes": boxes,          # x, y, width, height in original pixels
            "python_score": round(float(row.score), 5),
        })
    (WEB / "samples" / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    # Test-set image scores, sorted, split by label: the slider computes the exact sensitivity
    # (share of pneumonia scores >= t) and specificity (share of healthy scores < t) for any threshold.
    # Reporting only (the final, one-time test results); nothing is tuned on it.
    y, s = scores.Target.to_numpy(), scores.score.to_numpy()
    curve = {
        "source": f"{FINAL} test set ({len(y)} X-rays, {int(y.sum())} with pneumonia)",
        "pneumonia_scores": np.sort(np.round(s[y == 1], 5)).tolist(),
        "healthy_scores": np.sort(np.round(s[y == 0], 5)).tolist(),
    }
    (WEB / "model" / "test_scores.json").write_text(json.dumps(curve, separators=(",", ":")), encoding="utf-8")

    # Charts
    (WEB / "assets").mkdir(parents=True, exist_ok=True)
    for png in sorted(CHARTS_DIR.glob("*.png")):
        shutil.copy2(png, WEB / "assets" / png.name)

    size = sum(f.stat().st_size for f in WEB.rglob("*") if f.is_file())
    print(f"web/ ready: model, {len(samples)} samples, {len(list(CHARTS_DIR.glob('*.png')))} charts "
          f"({size / 1e6:.1f} MB total)")


if __name__ == "__main__":
    main()
