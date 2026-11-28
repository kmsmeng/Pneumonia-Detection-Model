// Loads the ONNX model with ONNX Runtime Web and turns its output into boxes in original-image pixels.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";
import { decodeImage, letterbox } from "./preprocess.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
// GitHub Pages can't send the cross-origin-isolation headers multi-threaded WASM needs.
ort.env.wasm.numThreads = 1;

const MIN_CONF = 0.01; // boxes below this are never shown

/**
 * Create the session: WebGPU if the browser has it, otherwise WebAssembly.
 * onProgress(stage, fraction) reports "download" (0..1, or null if the size is unknown) and "runtime".
 */
export async function loadModel(onProgress = () => {}, metaUrl = "model/model_meta.json") {
  const meta = await (await fetch(metaUrl)).json();
  const modelUrl = new URL(meta.model_file, new URL(metaUrl, location.href)).href;
  const bytes = await download(modelUrl, (f) => onProgress("download", f));
  onProgress("runtime", null);
  const attempts = "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"];
  let lastError;
  for (const backend of attempts) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: [backend],
        graphOptimizationLevel: "all",
      });
      return { session, meta, backend };
    } catch (err) {
      lastError = err;
      console.warn(`ONNX Runtime: ${backend} unavailable, trying the next backend`, err);
    }
  }
  throw lastError;
}

/** Fetch a file as bytes, reporting progress (fraction 0..1, or null if the server gives no size). */
async function download(url, onFraction) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get("Content-Length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const out = new Uint8Array(total);
  const reader = response.body.getReader();
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > total) {   // compressed / mis-sized: fall back to collecting chunks
      return new Uint8Array(await new Blob([out.subarray(0, received), value, ...(await rest(reader))]).arrayBuffer());
    }
    out.set(value, received);
    received += value.length;
    onFraction(received / total);
  }
  return received === total ? out : out.subarray(0, received);
}

async function rest(reader) {
  const chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return chunks;
    chunks.push(value);
  }
}

/**
 * Run the model on an image Blob/File.
 * Returns { boxes: [{x1, y1, x2, y2, conf}] sorted by confidence (original pixels), score, ms, image }.
 * score = highest box confidence = the image-level pneumonia score used everywhere in the project.
 */
export async function predict({ session, meta }, blob) {
  const image = await decodeImage(blob);
  const size = meta.input.shape[2];
  const t0 = performance.now();
  const { tensor, scale, left, top } = letterbox(image, size);
  const input = new ort.Tensor("float32", tensor, [1, 3, size, size]);
  const output = await session.run({ [meta.input.name]: input });
  const rows = output[meta.output.name].data; // [1, 300, 6]: x1 y1 x2 y2 conf cls (letterboxed pixels)
  const ms = performance.now() - t0;

  const boxes = [];
  let score = 0;
  for (let i = 0; i < rows.length; i += 6) {
    const conf = rows[i + 4];
    if (conf > score) score = conf;
    if (conf < MIN_CONF) continue;
    boxes.push({
      x1: (rows[i] - left) / scale,
      y1: (rows[i + 1] - top) / scale,
      x2: (rows[i + 2] - left) / scale,
      y2: (rows[i + 3] - top) / scale,
      conf,
    });
  }
  boxes.sort((a, b) => b.conf - a.conf);
  return { boxes, score, ms, image };
}
