"""Results charts for the README / portfolio, from files the evaluations already saved (no model runs).

    python src/make_charts.py                 # -> assets/results/*.png

Charts (final model = n640_os2; "test" = the one-time held-out test evaluation):
    roc_pr.png              test ROC + precision-recall curves, val-chosen operating points marked
    threshold_tradeoff.png  test sensitivity / specificity vs threshold, chosen thresholds marked
    roc_by_view.png         test ROC for all / AP / PA X-rays
    experiments.png         the four training experiments compared on val
    training_curves.png     val mAP50 per epoch: baseline vs final (shows the late overfitting)
    examples.png            test X-rays: radiologist boxes vs model boxes (successes and failures)

Palette: validated categorical slots (blue, orange, aqua; colourblind-safe as a set), hairline grid,
direct labels on every series (orange/aqua are below 3:1 contrast on white, so labels are required).
"""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from common import ROOT, RUNS_DIR, YOLO_DIR, load_boxes, load_split
from rsna_metric import CONF_GRID, score_table

OUT = ROOT / "assets" / "results"
FINAL = "n640_os2"
RUNS = [  # (run dir, label), in experiment order
    ("baseline_n640", "Baseline\nnano · 640 px"),
    ("s640", "Bigger model\nsmall · 640 px"),
    ("n1024", "Full resolution\nnano · 1024 px"),
    ("n640_os2", "Oversampled ×2\nnano · 640 px (final)"),
]

# Validated categorical slots + chart chrome (light surface)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8b8b8"

plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": INK,
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def load_json(run: str, split: str) -> dict:
    return json.loads((RUNS_DIR / run / f"eval_{split}.json").read_text())


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")


def subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


def roc_pr(scores: pd.DataFrame, test: dict) -> None:
    y, s = scores.Target.to_numpy(), scores.score.to_numpy()
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    points = test["image"]["operating_points"]
    names = {"sens90": "screening", "sens80": "balanced"}

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.suptitle("Does this X-ray show pneumonia?  Final model on the held-out test set",
                 x=0.06, ha="left", fontsize=13, fontweight="bold", color=INK, y=0.99)

    a.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
    a.plot(fpr, tpr, color=BLUE)
    a.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False-alarm rate (1 − specificity)", ylabel="Sensitivity")
    a.set_title("ROC curve", pad=18)
    subtitle(a, f"AUC {test['image']['roc_auc']:.3f}   (0.5 = coin flip, 1.0 = perfect)")
    for key, label in names.items():
        p = points[key]
        a.plot(1 - p["specificity"], p["sensitivity"], "o", ms=8, color=BLUE, mec="#ffffff", mew=2)
        a.annotate(f"{label}: sens {p['sensitivity']:.2f}, spec {p['specificity']:.2f}",
                   (1 - p["specificity"], p["sensitivity"]), xytext=(10, -14), textcoords="offset points",
                   color=INK, fontsize=9)

    base = y.mean()
    b.axhline(base, color=AXIS, lw=0.8)
    b.text(0.99, base + 0.015, f"chance level ({base:.0%} have pneumonia)", ha="right", color=INK2, fontsize=8.5)
    b.plot(rec, prec, color=BLUE)
    b.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Sensitivity (recall)", ylabel="Precision")
    b.set_title("Precision–recall curve", pad=18)
    subtitle(b, f"PR-AUC {test['image']['pr_auc']:.3f}")
    for key, label in names.items():
        p = points[key]
        b.plot(p["sensitivity"], p["precision"], "o", ms=8, color=BLUE, mec="#ffffff", mew=2)
        b.annotate(label, (p["sensitivity"], p["precision"]), xytext=(-6, -16), textcoords="offset points",
                   color=INK, fontsize=9, ha="right")
    fig.text(0.06, -0.04, "Operating points use thresholds chosen on the validation set, applied unchanged to test. "
             "Image score = highest box confidence.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    save(fig, "roc_pr.png")


def threshold_tradeoff(scores: pd.DataFrame, val: dict) -> None:
    y, s = scores.Target.to_numpy(), scores.score.to_numpy()
    t = np.logspace(np.log10(0.005), np.log10(0.6), 300)
    sens = np.array([(s[y == 1] >= x).mean() for x in t])
    spec = np.array([(s[y == 0] < x).mean() for x in t])
    ops = val["image"]["operating_points"]
    marks = [(ops["sens90"]["threshold"], "screening\n(90% sens on val)"),
             (ops["sens80"]["threshold"], "balanced\n(80% sens on val)"),
             (ops["best_f1"]["threshold"], "best F1"),
             (0.25, "library default\n0.25")]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for x, label in marks:
        ax.axvline(x, color=AXIS, lw=0.8, zorder=1)
        ax.text(x, 1.035, label, rotation=0, ha="center", va="bottom", fontsize=8, color=INK2)
    ax.plot(t, sens, color=BLUE, zorder=3)
    ax.plot(t, spec, color=ORANGE, zorder=3)
    ax.text(t[0] * 1.08, sens[0] - 0.09, "Sensitivity: pneumonia caught", color=INK, fontsize=9.5)
    ax.text(t[0] * 1.08, spec[0] - 0.08, "Specificity: healthy cleared", color=INK, fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.set(ylim=(0, 1.02), xlim=(t[0], t[-1]), xlabel="Decision threshold on the image score (log scale)",
           ylabel="Rate on the test set")
    ax.set_title("Choosing the cut-off: catching cases vs. false alarms", pad=52)
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, label="Sensitivity"),
                       plt.Line2D([], [], color=ORANGE, label="Specificity")],
              loc="center right", fontsize=9)
    fig.tight_layout()
    save(fig, "threshold_tradeoff.png")


def roc_by_view(scores: pd.DataFrame, test: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
    groups = [("All X-rays", BLUE, np.ones(len(scores), bool), test["image"]),
              ("AP (front-to-back, often bedside)", ORANGE, (scores.view == "AP").to_numpy(), test["image_by_view"]["AP"]),
              ("PA (back-to-front, standing)", AQUA, (scores.view == "PA").to_numpy(), test["image_by_view"]["PA"])]
    for label, color, m, r in groups:
        fpr, tpr, _ = roc_curve(scores.Target[m], scores.score[m])
        ax.plot(fpr, tpr, color=color, label=f"{label}: AUC {r['roc_auc']:.3f}  (n={r['n']:,}, {r['positives']} pneumonia)")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False-alarm rate", ylabel="Sensitivity")
    ax.set_title("Performance by X-ray view (test)", pad=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "roc_by_view.png")


def experiments() -> None:
    rows = []
    for run, label in RUNS:
        v = load_json(run, "val")
        rows.append((label, v["box"]["mAP50"], v["image"]["roc_auc"], v["image"]["operating_points"]["best_f1"]["f1"]))
    df = pd.DataFrame(rows, columns=["label", "map50", "auc", "f1"])
    panels = [("map50", "Box mAP50", "Are the boxes in the right place?"),
              ("auc", "Image ROC-AUC", "Is the X-ray sick or healthy?"),
              ("f1", "Image best F1", "Balance of misses and false alarms")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    ypos = np.arange(len(df))[::-1]
    for ax, (col, title, sub) in zip(axes, panels):
        colors = [BLUE if FINAL in RUNS[i][0] else MUTED for i in range(len(df))]
        ax.barh(ypos, df[col], color=colors, height=0.55)
        for yy, v in zip(ypos, df[col]):
            ax.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, pad=18)
        subtitle(ax, sub)
    axes[0].set_yticks(ypos, df.label, fontsize=9)
    fig.suptitle("Four experiments, one change at a time (validation set)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=1.06)
    fig.text(0.01, -0.06, "Model size and resolution didn't help; oversampling pneumonia improved the boxes. "
             "Whole-image accuracy stayed at the same ceiling (AUC ≈ 0.90) in every run.",
             color=INK2, fontsize=9)
    fig.tight_layout()
    save(fig, "experiments.png")


def training_curves() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for run, color, label, dy in [("baseline_n640", ORANGE, "Baseline", 0.012),
                                  (FINAL, BLUE, "Oversampled ×2 (final)", -0.012)]:
        d = pd.read_csv(RUNS_DIR / run / "results.csv")
        d.columns = [c.strip() for c in d.columns]
        ax.plot(d.epoch, d["metrics/mAP50(B)"], color=color, label=label)
        ax.text(d.epoch.iloc[-1] + 0.4, d["metrics/mAP50(B)"].iloc[-1] + dy, label, color=INK, fontsize=9,
                va="center")
        if run == FINAL:
            i = d["metrics/mAP50(B)"].idxmax()
            ax.plot(d.epoch[i], d["metrics/mAP50(B)"][i], "o", ms=8, color=BLUE, mec="#ffffff", mew=2, zorder=4)
            ax.annotate(f"best epoch {int(d.epoch[i])} (saved model)", (d.epoch[i], d["metrics/mAP50(B)"][i]),
                        xytext=(-10, 12), textcoords="offset points", ha="right", fontsize=9, color=INK)
    ax.axvspan(20.5, 30.5, color="#f3f3f3", zorder=0, lw=0)
    ax.text(25.5, 0.435, "mosaic augmentation off", ha="center", color=INK2, fontsize=8.5)
    ax.set(xlim=(0.5, 36), ylim=(0, 0.45), xlabel="Epoch", ylabel="Validation box mAP50")
    ax.set_title("Training: the oversampled model peaks at epoch 20, then overfits", pad=10)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, "training_curves.png")


def pick_examples(test: dict, scores: pd.DataFrame):
    """Six test X-rays: two clear successes, a partial hit, a miss, a false alarm, a correct all-clear.
    Returns [(split row, title)], the model boxes kept at the RSNA cutoff, the ground-truth boxes and the cutoff.
    Also used by build_web.py, so the website's samples are the same X-rays as examples.png."""
    preds = pd.read_csv(RUNS_DIR / FINAL / "eval_test_boxes.csv")
    gts = load_boxes()
    df = load_split("test")
    cut = test["rsna"]["conf"]
    col = int(np.argmin(np.abs(CONF_GRID - cut)))
    per_image = score_table(preds, gts, df.patientId.to_numpy())[:, col]
    df = df.assign(rsna=per_image, score=scores.set_index("patientId").loc[df.patientId, "score"].to_numpy())
    kept = preds[preds.conf >= cut]
    has_pred = df.patientId.isin(kept.patientId)

    pos, neg = df[df.Target == 1], df[df.Target == 0]
    good = pos[pos.rsna >= 0.6].sort_values(["rsna", "score"], ascending=False)
    picks = [
        (good[good.n_boxes == 1].iloc[0], "Found"),
        (good[good.n_boxes >= 2].iloc[0], "Found (both lungs)"),
        (pos[(pos.rsna > 0.1) & (pos.rsna < 0.45)].assign(d=lambda x: (x.rsna - 0.3).abs()).sort_values("d").iloc[0],
         "Partly right"),
        (pos[~has_pred[pos.index]].sort_values("score").iloc[0], "Missed"),
        (neg[has_pred[neg.index]].sort_values("score", ascending=False).iloc[0], "False alarm"),
        (neg[~has_pred[neg.index]].sort_values("score").iloc[0], "Correctly clear"),
    ]
    return picks, kept, gts, cut


def examples(test: dict, scores: pd.DataFrame) -> None:
    picks, kept, gts, cut = pick_examples(test, scores)
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.4), gridspec_kw={"hspace": 0.2, "wspace": 0.06})
    for ax, (row, title) in zip(axes.flat, picks):
        img = cv2.imread(str(YOLO_DIR / "images" / "test" / f"{row.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        for _, g in gts[gts.patientId == row.patientId].iterrows():
            ax.add_patch(patches.Rectangle((g.x, g.y), g.width, g.height, fill=False, ec=AQUA, lw=2.2))
        for _, p in kept[kept.patientId == row.patientId].iterrows():
            ax.add_patch(patches.Rectangle((p.x, p.y), p.width, p.height, fill=False, ec=ORANGE, lw=2.2))
            ax.text(p.x + 6, p.y + 6, f"{p.conf:.2f}", color="#0b0b0b", fontsize=8, va="top",
                    bbox=dict(boxstyle="square,pad=0.15", fc=ORANGE, lw=0))
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        detail = (f"{row.view} view · image score {row.score:.2f}"
                  + (f" · RSNA {row.rsna:.2f}" if not np.isnan(row.rsna) else ""))
        ax.set_title(title, pad=16)
        subtitle(ax, detail)
    fig.suptitle("Test X-rays: radiologist boxes vs. model boxes", x=0.125, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=0.985)
    fig.legend(handles=[patches.Patch(fc="none", ec=AQUA, lw=2.2, label="Radiologist (ground truth)"),
                        patches.Patch(fc="none", ec=ORANGE, lw=2.2, label=f"Model (confidence ≥ {cut:.2f})")],
               loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, 0.02))
    fig.subplots_adjust(top=0.9, bottom=0.08)
    save(fig, "examples.png")


def main() -> None:
    test = load_json(FINAL, "test")
    val = load_json(FINAL, "val")
    scores = pd.read_csv(RUNS_DIR / FINAL / "eval_test_scores.csv")
    roc_pr(scores, test)
    threshold_tradeoff(scores, val)
    roc_by_view(scores, test)
    experiments()
    training_curves()
    examples(test, scores)


if __name__ == "__main__":
    main()
