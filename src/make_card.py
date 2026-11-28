"""Portfolio card image: input X-ray -> YOLO26 (backbone, neck, head, with its real feature maps) -> detections.

    python src/make_card.py            # -> assets/portfolio-card.png

Uses the final model on sample 02 (a test X-ray shown in the demo). The feature maps are the model's actual
activations at four backbone stages, captured with forward hooks (mean |activation| over channels).

Layout follows the user's food-classification card (input -> network diagram with feature maps underneath ->
output table). Styling is kept quiet to match the portfolio (kiranmalla.com.np): ink/grey hairlines, serif
titles, mono labels, no bold. The only colour is the orange of the model's boxes, as on the demo site.
"""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from common import ROOT, RUNS_DIR
from export import letterbox
from make_charts import FINAL

SAMPLE = ROOT / "web" / "samples" / "sample-2.png"
OUT = ROOT / "assets" / "portfolio-card.png"
STAGES = [(2, "1/4"), (4, "1/8"), (6, "1/16"), (8, "1/32")]   # backbone layer index, resolution
CONF = 0.10                                                  # boxes at the demo's "balanced" threshold

INK, GRAY, LIGHT, LINE = "#111111", "#767676", "#b8b8b8", "#e4e4e4"   # portfolio tokens
BOX = "#f47230"                                                       # model boxes, as on the demo site
SERIF, MONO = "Georgia", "Consolas"


def feature_maps_and_boxes(img_rgb: np.ndarray):
    from ultralytics import YOLO

    yolo = YOLO(RUNS_DIR / FINAL / "weights" / "best.pt")
    net = yolo.model.float().eval()
    padded, *_ = letterbox(img_rgb, 640)
    x = torch.from_numpy(padded.transpose(2, 0, 1)[None].astype(np.float32) / 255)
    maps = {}
    hooks = [net.model[i].register_forward_hook(lambda m, inp, out, i=i: maps.__setitem__(i, out.detach()))
             for i, _ in STAGES]
    with torch.no_grad():
        net(x)
    for h in hooks:
        h.remove()
    feats = []
    for i, _ in STAGES:
        a = maps[i][0].abs().mean(0).numpy()
        lo, hi = np.percentile(a, [1, 99])
        feats.append(np.clip((a - lo) / (hi - lo + 1e-9), 0, 1))
    r = yolo.predict(str(SAMPLE), imgsz=640, conf=CONF, verbose=False, device="cpu")[0]
    boxes = [(float(c), *map(float, b)) for c, b in zip(r.boxes.conf, r.boxes.xyxy)]
    return feats, sorted(boxes, reverse=True)


def block(ax, x, y, w, h, d):
    """An outlined 3D block (front face + top + side), drawn in ink hairlines."""
    kw = dict(fill=False, ec=INK, lw=1.1, joinstyle="round")
    ax.add_patch(Rectangle((x, y), w, h, **kw))
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)], **kw))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)], **kw))


def arrow(ax, a, b, color=GRAY, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw))


def label(ax, x, y, text, size=10.5, color=GRAY, family=MONO, **kw):
    ax.text(x, y, text, fontsize=size, color=color, family=family, **kw)


def main() -> None:
    gray = cv2.imread(str(SAMPLE), cv2.IMREAD_GRAYSCALE)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    feats, boxes = feature_maps_and_boxes(rgb)
    truth = json.loads((ROOT / "web" / "samples" / "samples.json").read_text())[1]["label"]

    fig = plt.figure(figsize=(16, 7.15), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 76)
    ax.axis("off")

    # Input
    label(ax, 14, 59, "input X-ray", size=14, color=INK, family=SERIF, ha="center")
    ax.imshow(gray, cmap="gray", extent=(3, 25, 34, 56), zorder=2)
    arrow(ax, (26.5, 45), (32.2, 45))

    # Model container: a light solid hairline
    ax.add_patch(FancyBboxPatch((33, 27), 86, 47, boxstyle="round,pad=0,rounding_size=2", fill=False,
                                ec=LINE, lw=1))
    label(ax, 36, 69.3, "YOLO26 nano", size=15, color=INK, family=SERIF)
    label(ax, 57.5, 69.5, "2.4M parameters", size=10)

    # Backbone: four shrinking blocks
    xs, hs = [38, 52, 63, 72], [30, 23, 17, 12]
    for x, h in zip(xs, hs):
        block(ax, x, 45 - h / 2, 3.2 if h > 20 else 2.6, h, 5)
    ax.plot([37, 79], [63.5, 63.5], color=LIGHT, lw=0.8)
    label(ax, 58, 64.4, "backbone", ha="center")
    for a, b in [(42, 51), (56, 62), (66.5, 71)]:
        arrow(ax, (a + 0.5, 45), (b, 45))

    # Neck + head
    arrow(ax, (80, 45), (84, 45))
    for k, h in enumerate([14, 10, 7]):
        ax.add_patch(Rectangle((85 + k * 3.2, 45 - h / 2), 2.4, h, fill=False, ec=INK, lw=1.1))
    label(ax, 89, 55.2, "neck", ha="center")
    arrow(ax, (95.5, 45), (99, 45))
    ax.add_patch(FancyBboxPatch((99.5, 38), 16, 14, boxstyle="round,pad=0,rounding_size=1.2", fill=False,
                                ec=INK, lw=1.1))
    label(ax, 107.5, 46.3, "detection", size=11.5, color=INK, family=SERIF, ha="center")
    label(ax, 107.5, 42.3, "head", size=11.5, color=INK, family=SERIF, ha="center")

    # Output X-ray with boxes
    arrow(ax, (119.8, 45), (125.2, 45))
    label(ax, 137, 59, "detections", size=14, color=INK, family=SERIF, ha="center")
    x0, y0, size = 126, 34, 22
    ax.imshow(gray, cmap="gray", extent=(x0, x0 + size, y0, y0 + size), zorder=2)
    s = size / gray.shape[1]
    for conf, x1, y1, x2, y2 in boxes:
        ax.add_patch(Rectangle((x0 + x1 * s, y0 + size - y2 * s), (x2 - x1) * s, (y2 - y1) * s,
                               fill=False, ec=BOX, lw=1.5, zorder=3))

    # Output table
    tx = 151
    label(ax, tx, 54.8, "region")
    label(ax, tx + 11, 54.8, "conf")
    ax.plot([tx, tx + 17], [53.6, 53.6], color=LINE, lw=1)
    for k, (conf, *_) in enumerate(boxes[:4]):
        yy = 50.3 - k * 4
        label(ax, tx, yy, f"{k + 1}", size=11.5, color=INK)
        label(ax, tx + 11, yy, f"{conf:.2f}", size=11.5, color=INK)
    yy = 50.3 - len(boxes[:4]) * 4 - 0.4
    ax.plot([tx, tx + 17], [yy + 2.6, yy + 2.6], color=LINE, lw=1)
    label(ax, tx, yy - 1.5, "likely pneumonia", size=12, color=INK, family=SERIF)
    label(ax, tx, yy - 5.5, f"radiologist: {truth}", size=9.5)

    # Real feature maps under each backbone stage, joined by thin grey lines
    for k, ((_, res), fmap, x) in enumerate(zip(STAGES, feats, xs)):
        fx = 33 + k * 21.5
        ax.imshow(fmap, cmap="gray", extent=(fx, fx + 18, 3, 21), zorder=2, interpolation="bicubic")
        ax.add_patch(Rectangle((fx, 3), 18, 18, fill=False, ec=LIGHT, lw=0.8, zorder=3))
        ax.plot([x + 1.5, fx + 9], [45 - hs[k] / 2 - 0.6, 21.6], color=LIGHT, lw=0.8)
        label(ax, fx + 9, 0.7, res, size=10, ha="center")
    label(ax, 121, 12, "feature maps\nfor this X-ray", size=10.5, va="center", linespacing=1.4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
