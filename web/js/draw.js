// Draws the X-ray at full resolution with the model's boxes and confidence tags, and optionally the
// radiologist's boxes. Same colours as the results charts: model orange, radiologist aqua.

export const MODEL_COLOR = "#f47230";
export const TRUTH_COLOR = "#00b894";

/**
 * @param {HTMLCanvasElement} canvas
 * @param {ImageBitmap} bitmap  the X-ray, native size
 * @param {{x1:number,y1:number,x2:number,y2:number,conf:number}[]} boxes  model boxes, original-image pixels
 * @param {number[][]} truth  radiologist boxes as [x, y, width, height], original-image pixels
 */
export function drawResult(canvas, bitmap, boxes, truth = []) {
  const { width, height } = bitmap;
  canvas.width = width;     // draw at native resolution; CSS scales it to the page
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0);

  // The canvas is drawn at native size but shown ~420 px wide, so size strokes and text for the
  // displayed size: ~2 px lines and ~11 px labels on screen.
  const shownWidth = canvas.clientWidth || 420;
  const k = width / shownWidth;
  const line = Math.max(2, Math.round(2 * k));
  const font = Math.max(11, Math.round(11 * k));
  const scale = k / 2.4;                                   // padding scale (≈1 at 1024 px shown at 420 px)
  ctx.lineWidth = line;
  ctx.font = `500 ${font}px "JetBrains Mono", monospace`;
  ctx.textBaseline = "top";

  ctx.strokeStyle = TRUTH_COLOR;
  for (const [x, y, w, h] of truth) ctx.strokeRect(x, y, w, h);

  // Lowest confidence first, so the most confident box and its tag end up on top.
  for (const b of [...boxes].reverse()) {
    const x = clamp(b.x1, 0, width), y = clamp(b.y1, 0, height);
    const w = clamp(b.x2, 0, width) - x, h = clamp(b.y2, 0, height) - y;
    ctx.strokeStyle = MODEL_COLOR;
    ctx.strokeRect(x, y, w, h);

    const text = b.conf.toFixed(2);
    const pad = Math.round(5 * scale);
    const tw = ctx.measureText(text).width + 2 * pad;
    const th = font + 2 * pad;
    const ty = y - th >= 0 ? y - th : y;                  // tag above the box, or inside if no room
    ctx.fillStyle = MODEL_COLOR;
    ctx.fillRect(x - line / 2, ty, tw, th);
    ctx.fillStyle = "#0b0b0b";
    ctx.fillText(text, x - line / 2 + pad, ty + pad);
  }
}

function clamp(v, lo, hi) {
  return Math.min(Math.max(v, lo), hi);
}
