"""Export a trained run to ONNX for in-browser inference, check it matches PyTorch, and write the
metadata the website needs.

    python src/export.py runs/detect/n640_os2
    python src/export.py runs/detect/n640_os2 --n-check 300

Writes next to the weights:
    <run>/weights/best.onnx        fp32, fixed input 1x3xIMGSZxIMGSZ (what ONNX Runtime Web runs)
    <run>/weights/model_meta.json  input size, preprocessing recipe, output format, val-chosen thresholds,
                                   test metrics (if the test evaluation exists)

The check runs the ONNX model with plain onnxruntime and a hand-written preprocessing step (the same recipe
the website must implement), and compares it with Ultralytics + PyTorch on validation images. It fails
loudly if they disagree, so a broken export or a wrong preprocessing recipe can't slip into the website.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from common import YOLO_DIR, load_config, load_split, resolve

OPSET = 17          # widely supported by ONNX Runtime Web
PAD_VALUE = 114     # Ultralytics letterbox padding grey
MAX_CONF_DIFF = 0.01
MIN_TOP_BOX_IOU = 0.98


def letterbox(img: np.ndarray, size: int):
    """Ultralytics-style letterbox: keep the aspect ratio, resize (bilinear), pad centred with grey 114.
    Returns the padded image, the scale r and the (left, top) padding, needed to map boxes back."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = round(w * r), round(h * r)
    if (new_w, new_h) != (w, h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return img, r, left, top


def onnx_predict(session, path: Path, size: int):
    """The website's recipe in Python: RGB, letterbox, /255, NCHW float32 -> boxes in original pixels."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    padded, r, left, top = letterbox(img, size)
    x = padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = session.run(None, {session.get_inputs()[0].name: x})[0][0]   # (300, 6): x1 y1 x2 y2 conf cls
    boxes = (out[:, :4] - [left, top, left, top]) / r                   # undo letterbox
    return boxes, out[:, 4]


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run directory, e.g. runs/detect/n640_os2")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--n-check", type=int, default=200, help="validation images used for the PyTorch-vs-ONNX check")
    args = ap.parse_args()

    # Ultralytics' export (simplify=True) tries to pip-install onnxruntime-gpu whenever CUDA is available.
    # On Windows that fails halfway (the loaded onnxruntime DLL is locked) and leaves a mixed CPU/GPU install.
    # We only need CPU onnxruntime (pinned in requirements.txt), so turn auto-install off.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import onnxruntime as ort
    from ultralytics import YOLO

    run_dir = resolve(args.run)
    imgsz = load_config(run_dir / "config.yaml").get("train", {}).get("imgsz", 640)
    pt_path = run_dir / "weights" / args.weights

    # 1. Export (on CPU; exporting selects the CPU by hiding the GPUs via CUDA_VISIBLE_DEVICES, so the
    #    PyTorch comparison below must also run on the CPU, with a fresh model object)
    onnx_path = Path(YOLO(pt_path).export(format="onnx", imgsz=imgsz, opset=OPSET, simplify=True,
                                          dynamic=False, half=False, device="cpu"))
    model = YOLO(pt_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp, outp = session.get_inputs()[0], session.get_outputs()[0]
    print(f"\nONNX: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  input  {inp.name} {inp.shape} {inp.type}")
    print(f"  output {outp.name} {outp.shape} {outp.type}")
    if outp.shape[-1] != 6:
        raise SystemExit(f"Expected end-to-end output (..., 6) = x1 y1 x2 y2 conf cls, got {outp.shape}. "
                         "onnx_predict() and the website would need NMS; stopping.")

    # 2. Check ONNX (+ hand-written preprocessing) against PyTorch on validation images.
    #    Every 20th val image: deterministic, and a natural mix of pneumonia / healthy, AP / PA.
    df = load_split("val").iloc[::20].head(args.n_check)
    paths = [YOLO_DIR / "images" / "val" / f"{pid}.png" for pid in df.patientId]
    conf_diffs, ious = [], []
    for p in paths:
        r = model.predict(str(p), imgsz=imgsz, conf=0.001, device="cpu", verbose=False)[0]
        pt_conf = r.boxes.conf.cpu().numpy()
        pt_boxes = r.boxes.xyxy.cpu().numpy()
        ox_boxes, ox_conf = onnx_predict(session, p, imgsz)
        pt_max = float(pt_conf.max()) if len(pt_conf) else 0.0
        conf_diffs.append(abs(pt_max - float(ox_conf.max())))
        if pt_max >= 0.1:   # compare the top box where there is a meaningful one
            ious.append(box_iou(pt_boxes[pt_conf.argmax()], ox_boxes[ox_conf.argmax()]))
    conf_diffs, ious = np.array(conf_diffs), np.array(ious)
    ok = conf_diffs.max() <= MAX_CONF_DIFF and (len(ious) == 0 or ious.min() >= MIN_TOP_BOX_IOU)
    print(f"\nPyTorch vs ONNX on {len(paths)} val images:")
    print(f"  image score |diff|: mean {conf_diffs.mean():.5f}, max {conf_diffs.max():.5f} (limit {MAX_CONF_DIFF})")
    if len(ious):
        print(f"  top-box IoU on {len(ious)} images with a box >= 0.1: mean {ious.mean():.4f}, "
              f"min {ious.min():.4f} (limit {MIN_TOP_BOX_IOU})")
    print("  MATCH" if ok else "  MISMATCH: do not use this export")

    # 3. Metadata for the website: how to feed the model and which thresholds to use (all chosen on val).
    val = json.loads((run_dir / "eval_val.json").read_text())
    test_file = run_dir / "eval_test.json"
    test = json.loads(test_file.read_text()) if test_file.exists() else None
    meta = {
        "run": run_dir.name,
        "model_file": onnx_path.name,
        "class_names": ["pneumonia"],
        "input": {"name": inp.name, "shape": inp.shape, "dtype": "float32"},
        "preprocessing": {
            "color": "RGB (a grayscale X-ray is the same value in all 3 channels)",
            "letterbox": f"keep aspect ratio, resize bilinear so the longer side is {imgsz}, "
                         f"pad centred to {imgsz}x{imgsz} with value {PAD_VALUE}",
            "scale": "divide by 255",
            "layout": "NCHW",
        },
        "output": {"name": outp.name, "shape": outp.shape,
                   "format": "rows of [x1, y1, x2, y2, confidence, class] in letterboxed input pixels; "
                             "subtract the padding, divide by the scale to get original pixels; "
                             "no NMS needed (end-to-end model)"},
        "image_score": "highest box confidence in the image",
        "thresholds_from_val": {
            "image_sens90": val["image"]["operating_points"]["sens90"]["threshold"],
            "image_sens80": val["image"]["operating_points"]["sens80"]["threshold"],
            "image_best_f1": val["image"]["operating_points"]["best_f1"]["threshold"],
            "box_rsna": val["rsna"]["conf"],
        },
        "test_metrics": None if test is None else {
            "image_roc_auc": test["image"]["roc_auc"],
            "sens90_point": {k: test["image"]["operating_points"]["sens90"][k] for k in ("sensitivity", "specificity")},
            "sens80_point": {k: test["image"]["operating_points"]["sens80"][k] for k in ("sensitivity", "specificity")},
            "rsna": test["rsna"]["score"],
            "box_mAP50": test["box"]["mAP50"],
        },
        "export_check": {"images": len(paths), "max_score_diff": float(conf_diffs.max()),
                         "min_top_box_iou": float(ious.min()) if len(ious) else None, "match": bool(ok)},
    }
    meta_path = onnx_path.parent / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWrote {meta_path}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
