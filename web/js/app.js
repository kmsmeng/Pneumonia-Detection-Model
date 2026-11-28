// Page logic: load the model, sample gallery, upload / drag-drop, threshold controls, result rendering,
// plus the developer parity check.
import { loadModel, predict } from "./model.js";
import { drawResult } from "./draw.js";

const PARITY_LIMIT = 0.01;              // same tolerance export.py uses for PyTorch vs ONNX
const T_MIN = 0.01, T_MAX = 0.6;        // slider range; log scale, the useful thresholds are 0.02-0.2

const $ = (id) => document.getElementById(id);
const status = $("model-status");

let model = null;
let samples = [];
let testScores = null;                  // sorted test-set scores by label, for the trade-off line
let threshold = 0.108;                  // replaced by the val-chosen "balanced" threshold
let current = null;                     // { result, source } of the X-ray on screen
let busy = false;

// ---------- startup ----------
async function init() {
  samples = await (await fetch("samples/samples.json")).json();
  renderGallery();
  fetch("model/test_scores.json").then((r) => r.json()).then((d) => { testScores = d; updateControls(); });
  try {
    const t0 = performance.now();
    // Startup self-check: sample 01's score is known from Python; a backend that can't reproduce it is skipped.
    const probe = { url: `samples/${samples[0].file}`, expected: samples[0].python_score };
    model = await loadModel((stage, f) => {
      status.textContent = stage === "download" ? `model: downloading${f == null ? "" : ` ${Math.round(100 * f)}%`}`
        : stage === "check" ? "model: self-check" : "model: starting runtime";
    }, probe);
    setThreshold(model.meta.thresholds_from_val.image_sens80);
    const fallback = model.rejected.length ? ` (${model.rejected.join(", ")} failed self-check)` : "";
    status.textContent = `model: ready · ${model.backend}${fallback} · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    document.querySelectorAll(".sample").forEach((b) => (b.disabled = false));
    $("run-parity").disabled = false;
    const params = new URLSearchParams(location.search);   // ?sample=N, ?t=0.05, ?truth=1, ?parity=1
    if (params.has("t")) setThreshold(Number(params.get("t")));
    if (params.has("truth")) $("show-truth").checked = true;
    const n = Number(params.get("sample"));
    if (n >= 1 && n <= samples.length) await runSample(n - 1, document.querySelectorAll(".sample")[n - 1]);
    if (params.has("parity")) { document.querySelector("details.parity").open = true; await runParity(); }
  } catch (err) {
    status.textContent = "model: failed to load";
    showError(`The model couldn't be loaded (${err.message}). Try a recent Chrome, Edge or Firefox.`);
    console.error(err);
  }
}

function renderGallery() {
  const box = $("samples");
  samples.forEach((s, i) => {
    const b = document.createElement("button");
    b.className = "sample";
    b.disabled = true;
    b.title = `Sample ${i + 1}: ${s.view} view, radiologist: ${s.label}`;
    b.innerHTML = `<img src="samples/${s.thumb}" alt="Chest X-ray sample ${i + 1}" />` +
      `<span>${String(i + 1).padStart(2, "0")} · ${s.view}</span>`;
    b.addEventListener("click", () => runSample(i, b));
    box.appendChild(b);
  });
}

// ---------- running the model ----------
async function runSample(i, button) {
  const s = samples[i];
  const blob = await (await fetch(`samples/${s.file}`)).blob();
  document.querySelectorAll(".sample").forEach((b) => b.classList.toggle("selected", b === button));
  await analyze(blob, { name: `sample ${String(i + 1).padStart(2, "0")} · ${s.view}`, truth: s.label, truthBoxes: s.radiologist_boxes });
}

async function analyze(blob, source) {
  if (!model) { showError("The model is still loading. Try again in a moment."); return; }
  if (busy) return;
  busy = true;
  showError(null);
  const ready = status.textContent;
  status.textContent = "model: running";
  try {
    current = { result: await predict(model, blob), source };
    render();
  } catch (err) {
    showError("That file couldn't be read as an image. Use a PNG or JPG chest X-ray.");
    console.error(err);
  } finally {
    status.textContent = ready;
    busy = false;
  }
}

// ---------- rendering (re-runs on every threshold / toggle change; the model doesn't) ----------
function render() {
  updateControls();
  if (!current) return;
  const { result: { boxes, score, image, ms }, source } = current;
  const shown = boxes.filter((b) => b.conf >= threshold);
  const positive = score >= threshold;
  $("verdict").textContent = positive ? "Likely pneumonia" : "No pneumonia found";
  $("f-score").textContent = score.toFixed(2);
  $("f-regions").textContent = positive ? String(shown.length) : "none";
  $("f-threshold").textContent = threshold.toFixed(3).replace(/0$/, "");
  $("f-truth-row").hidden = !source.truth;
  $("f-truth").textContent = source.truth || "";
  $("f-source").textContent = source.name;
  $("f-runtime").textContent = `${ms.toFixed(0)} ms`;

  $("placeholder").hidden = true;
  $("result").hidden = false;   // unhide first, so the canvas has its on-screen width for sizing the labels
  const truth = $("show-truth").checked && source.truthBoxes ? source.truthBoxes : [];
  drawResult($("canvas"), image.bitmap, shown, truth);
}

// ---------- threshold controls ----------
const slider = $("slider");
const toSlider = (t) => Math.round(1000 * Math.log(t / T_MIN) / Math.log(T_MAX / T_MIN));
const fromSlider = (v) => T_MIN * Math.pow(T_MAX / T_MIN, v / 1000);

function setThreshold(t) {
  if (!Number.isFinite(t)) return;
  threshold = Math.min(Math.max(t, T_MIN), T_MAX);
  slider.value = toSlider(threshold);
  render();
}

function updateControls() {
  // Highlight the preset that matches the current threshold, if any
  const th = model?.meta.thresholds_from_val;
  document.querySelectorAll("#presets button").forEach((b) => {
    b.classList.toggle("active", !!th && Math.abs(th[b.dataset.preset] - threshold) < 1e-9);
  });
  // Exact test-set trade-off at this threshold
  if (testScores) {
    const sens = shareAtLeast(testScores.pneumonia_scores, threshold);
    const spec = 1 - shareAtLeast(testScores.healthy_scores, threshold);
    $("tradeoff").innerHTML = `At <b>${threshold.toFixed(3).replace(/0$/, "")}</b>, on the test set: catches ` +
      `<b>${pct(sens)}</b> of pneumonia cases, clears <b>${pct(spec)}</b> of healthy X-rays.`;
  }
  $("show-truth").disabled = !current?.source.truthBoxes;
}

/** Share of a sorted array that is >= t (binary search). */
function shareAtLeast(sorted, t) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] < t) lo = mid + 1; else hi = mid; }
  return (sorted.length - lo) / sorted.length;
}
const pct = (x) => `${Math.round(100 * x)}%`;

slider.addEventListener("input", () => setThreshold(fromSlider(Number(slider.value))));
document.querySelectorAll("#presets button").forEach((b) =>
  b.addEventListener("click", () => model && setThreshold(model.meta.thresholds_from_val[b.dataset.preset])));
$("show-truth").addEventListener("change", render);

function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message || "";
}

// ---------- upload / drag-drop (the whole "Try it" section accepts drops) ----------
const drop = $("try");
const fileInput = $("file");
$("choose").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) analyzeFile(fileInput.files[0]);
  fileInput.value = "";
});
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", (e) => { if (!drop.contains(e.relatedTarget)) drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file) analyzeFile(file);
});

function analyzeFile(file) {
  if (!/^image\/(png|jpeg)$/.test(file.type)) {
    showError(`"${file.name}" isn't a PNG or JPG image.`);
    return;
  }
  document.querySelectorAll(".sample").forEach((b) => b.classList.remove("selected"));
  analyze(file, { name: file.name, truth: null, truthBoxes: null });
}

// ---------- developer parity check ----------
async function runParity() {
  const button = $("run-parity");
  button.disabled = true;
  const rows = $("parity-rows");
  rows.innerHTML = "";
  let worst = 0;
  for (const s of samples) {
    const blob = await (await fetch(`samples/${s.file}`)).blob();
    const { score, ms } = await predict(model, blob);
    const diff = Math.abs(score - s.python_score);
    worst = Math.max(worst, diff);
    const ok = diff <= PARITY_LIMIT;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${s.title}</td><td class="num">${s.python_score.toFixed(4)}</td>` +
      `<td class="num">${score.toFixed(4)}</td><td class="num">${diff.toFixed(4)}</td>` +
      `<td class="num">${ms.toFixed(0)} ms</td><td class="${ok ? "pass" : "fail"}">${ok ? "match" : "MISMATCH"}</td>`;
    rows.appendChild(tr);
  }
  const ok = worst <= PARITY_LIMIT;
  const summary = $("parity-summary");
  summary.textContent = `${ok ? "PASS" : "FAIL"}: worst difference ${worst.toFixed(4)} (limit ${PARITY_LIMIT}) · backend ${model.backend}`;
  summary.className = ok ? "pass" : "fail";
  button.disabled = false;
}
$("run-parity").addEventListener("click", runParity);

init();
