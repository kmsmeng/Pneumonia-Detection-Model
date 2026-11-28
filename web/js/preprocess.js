// Image -> model input. A port of the recipe verified against PyTorch in src/export.py:
// keep aspect ratio, resize bilinearly so the longer side is `size`, pad centred with grey 114,
// RGB, divide by 255, NCHW float32.
//
// The resize is done by hand (not by the canvas) to reproduce OpenCV's INTER_LINEAR bit-exactly. Browsers
// downscale with their own filters, which would shift the model's scores away from the Python results.
// Checked in Node against cv2 on the sample X-rays (+ a non-square crop): identical tensors.

export const PAD_VALUE = 114;

/** Decode an image Blob/File to raw RGBA pixels at its native size, with no colour management. */
export async function decodeImage(blob) {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const { data } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  return { data, width: bitmap.width, height: bitmap.height, bitmap };
}

/**
 * Letterbox RGBA pixels into a Float32Array tensor [1, 3, size, size].
 * Returns the tensor data plus the scale and padding needed to map boxes back to original pixels.
 */
export function letterbox({ data, width, height }, size) {
  const r = Math.min(size / height, size / width);
  const newW = Math.round(width * r);
  const newH = Math.round(height * r);
  const dw = (size - newW) / 2;
  const dh = (size - newH) / 2;
  const left = Math.round(dw - 0.1);
  const top = Math.round(dh - 0.1);

  const plane = size * size;
  const out = new Float32Array(3 * plane).fill(PAD_VALUE / 255);

  // OpenCV INTER_LINEAR on uint8, reproduced bit-exactly (verified: 0 differing pixels vs cv2.resize):
  // half-pixel centres, edges clamped, 11-bit fixed-point weights, and OpenCV's vectorised rounding.
  const X = linearCoefs(newW, width);
  const Y = linearCoefs(newH, height);
  for (let y = 0; y < newH; y++) {
    const row0 = Y.i0[y] * width * 4, row1 = Y.i1[y] * width * 4;
    const b0 = Y.a0[y], b1 = Y.a1[y];
    const outRow = (y + top) * size + left;
    for (let x = 0; x < newW; x++) {
      const p0 = X.i0[x] * 4, p1 = X.i1[x] * 4, a0 = X.a0[x], a1 = X.a1[x];
      for (let ch = 0; ch < 3; ch++) {
        const r0 = data[row0 + p0 + ch] * a0 + data[row0 + p1 + ch] * a1;   // horizontal pass
        const r1 = data[row1 + p0 + ch] * a0 + data[row1 + p1 + ch] * a1;
        let v = (((b0 * (r0 >> 4)) >> 16) + ((b1 * (r1 >> 4)) >> 16) + 2) >> 2;   // vertical pass
        v = v < 0 ? 0 : v > 255 ? 255 : v;
        out[ch * plane + outRow + x] = v / 255;
      }
    }
  }
  return { tensor: out, scale: r, left, top };
}

/** Source indices and 11-bit fixed-point weights (sum 2048) for each output position, as OpenCV computes them. */
function linearCoefs(n, src) {
  const s = src / n;
  const i0 = new Int32Array(n), i1 = new Int32Array(n), a0 = new Int32Array(n), a1 = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    let f = (k + 0.5) * s - 0.5;
    let i = Math.floor(f);
    f -= i;
    if (i < 0) { f = 0; i = 0; }
    if (i >= src - 1) { f = 0; i = src - 1; }
    i0[k] = i;
    i1[k] = Math.min(i + 1, src - 1);
    a0[k] = Math.round((1 - f) * 2048);
    a1[k] = 2048 - a0[k];
  }
  return { i0, i1, a0, a1 };
}
