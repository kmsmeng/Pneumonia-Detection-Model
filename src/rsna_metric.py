"""The RSNA Pneumonia Detection Challenge metric (Kaggle), so our numbers are comparable to the competition.

Per image, for each IoU threshold t in 0.40, 0.45, ..., 0.75:
    predictions are taken in descending confidence order; each one matches the unmatched ground-truth box
    with the highest IoU, and counts as a hit (TP) if that IoU > t. Then
        precision(t) = TP / (TP + FP + FN)
The image's score is the mean over the 8 thresholds; the final score is the mean over images.
    - image with no ground truth and no predictions: skipped (not counted at all)
    - image with no ground truth but any prediction: scores 0  -> false alarms on healthy X-rays are punished
    - image with ground truth but no prediction: scores 0

Boxes are in original-image pixels as (x, y, width, height), top-left origin, like stage_2_train_labels.csv.

The box confidence cutoff matters a lot here (every low-confidence box on a healthy image costs a full 0),
so it is swept, chosen on val, and applied unchanged on test, exactly like the image-level thresholds.

Re-score a run from its saved predictions (no model needed):
    python src/rsna_metric.py runs/detect/baseline_n640            # val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

IOU_THRESHOLDS = np.round(np.arange(0.40, 0.751, 0.05), 2)   # 0.40 ... 0.75 (8 values)
CONF_GRID = np.round(np.arange(0.02, 0.951, 0.01), 2)        # box confidence cutoffs to sweep


def iou_matrix(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """IoU between every predicted and every ground-truth box; both (n, 4) as x, y, w, h."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)))
    px1, py1, px2, py2 = pred[:, 0], pred[:, 1], pred[:, 0] + pred[:, 2], pred[:, 1] + pred[:, 3]
    gx1, gy1, gx2, gy2 = gt[:, 0], gt[:, 1], gt[:, 0] + gt[:, 2], gt[:, 1] + gt[:, 3]
    iw = np.clip(np.minimum(px2[:, None], gx2[None]) - np.maximum(px1[:, None], gx1[None]), 0, None)
    ih = np.clip(np.minimum(py2[:, None], gy2[None]) - np.maximum(py1[:, None], gy1[None]), 0, None)
    inter = iw * ih
    union = (pred[:, 2] * pred[:, 3])[:, None] + (gt[:, 2] * gt[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def cumulative_hits(ious: np.ndarray, t: float) -> np.ndarray:
    """Greedy matching in confidence order. Returns TP count after each of the first k predictions,
    for k = 0..n_pred. Greedy is sequential, so the first k predictions alone give the same matches:
    one pass covers every confidence cutoff."""
    n_pred, n_gt = ious.shape
    hits = np.zeros(n_pred + 1, dtype=int)
    used = np.zeros(n_gt, dtype=bool)
    for i in range(n_pred):
        hit = 0
        if n_gt:
            cand = np.where(used, -1.0, ious[i])
            j = int(cand.argmax())
            if cand[j] > t:
                used[j] = True
                hit = 1
        hits[i + 1] = hits[i] + hit
    return hits


def score_table(preds: pd.DataFrame, gts: pd.DataFrame, patient_ids, conf_grid=CONF_GRID) -> np.ndarray:
    """Per-image RSNA scores for every confidence cutoff: array (n_images, n_conf), NaN = image skipped."""
    pred_groups = {pid: g.sort_values("conf", ascending=False) for pid, g in preds.groupby("patientId")}
    gt_groups = {pid: g[["x", "y", "width", "height"]].to_numpy(float) for pid, g in gts.groupby("patientId")}
    out = np.full((len(patient_ids), len(conf_grid)), np.nan)
    for row, pid in enumerate(patient_ids):
        gt = gt_groups.get(pid, np.zeros((0, 4)))
        g = pred_groups.get(pid)
        boxes = g[["x", "y", "width", "height"]].to_numpy(float) if g is not None else np.zeros((0, 4))
        confs = g["conf"].to_numpy(float) if g is not None else np.zeros(0)
        # number of predictions kept at each cutoff (confs are sorted descending)
        k = len(confs) - np.searchsorted(confs[::-1], conf_grid, side="left")
        if len(gt) == 0:
            out[row] = np.where(k > 0, 0.0, np.nan)   # healthy: any box -> 0, no box -> skipped
            continue
        ious = iou_matrix(boxes, gt)
        prec = np.zeros(len(conf_grid))
        for t in IOU_THRESHOLDS:
            tp = cumulative_hits(ious, t)[k]
            prec += tp / (k + len(gt) - tp)            # TP / (TP + FP + FN), FP = k - TP, FN = n_gt - TP
        out[row] = prec / len(IOU_THRESHOLDS)
    return out


def summarize(table: np.ndarray, conf_grid=CONF_GRID) -> pd.DataFrame:
    """Mean score (skipping NaN images) and number of images counted, per confidence cutoff."""
    counted = (~np.isnan(table)).sum(axis=0)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(table, axis=0) / np.maximum(counted, 1)
    return pd.DataFrame({"conf": conf_grid, "rsna": mean, "images_counted": counted})


def rsna_report(preds: pd.DataFrame, gts: pd.DataFrame, split_df: pd.DataFrame,
                chosen_conf: float | None = None) -> dict:
    """Overall + per-view RSNA scores. If chosen_conf is None the best cutoff is picked here (val);
    otherwise the given cutoff is applied unchanged (test)."""
    pids = split_df.patientId.to_numpy()
    table = score_table(preds, gts, pids)
    overall = summarize(table)
    if chosen_conf is None:
        best = overall.loc[overall.rsna.idxmax()]
        chosen_conf = float(best.conf)
    col = int(np.argmin(np.abs(CONF_GRID - chosen_conf)))

    def at(mask) -> dict:
        s = summarize(table[mask])
        return {"score": float(s.rsna.iloc[col]), "images_counted": int(s.images_counted.iloc[col])}

    return {
        "conf": float(CONF_GRID[col]),
        **at(np.ones(len(pids), dtype=bool)),
        "by_view": {v: at((split_df.view == v).to_numpy()) for v in sorted(split_df.view.unique())},
        "positives_only": at((split_df.Target == 1).to_numpy()),   # how well it boxes the sick
        "sweep": {f"{c:.2f}": round(float(r), 4) for c, r in zip(overall.conf, overall.rsna)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()

    from common import load_boxes, load_split, resolve

    run_dir = resolve(args.run)
    preds = pd.read_csv(run_dir / f"eval_{args.split}_boxes.csv")
    chosen = None
    if args.split == "test":
        chosen = json.loads((run_dir / "eval_val.json").read_text())["rsna"]["conf"]
    r = rsna_report(preds, load_boxes(), load_split(args.split), chosen)
    print(f"RSNA metric ({args.split}) @ box conf {r['conf']:.2f}: {r['score']:.4f}  ({r['images_counted']} images counted)")
    for v, x in r["by_view"].items():
        print(f"  {v}: {x['score']:.4f}")
    print(f"  pneumonia images only: {r['positives_only']['score']:.4f}")


if __name__ == "__main__":
    main()
