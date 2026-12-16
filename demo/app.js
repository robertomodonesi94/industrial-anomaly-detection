// Static demo: PatchCore (ONNX INT8) in the browser with onnxruntime-web. Same preprocessing as the Python package:
// resize to size x size, RGB in [0, 1], ImageNet normalisation, NCHW. Outputs: image score and anomaly map.
"use strict";
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const $ = (id) => document.getElementById(id);
const sessions = {};
let manifest = {}, examples = [], current = null;

ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;   // absolute: resolved by dynamic import
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

function status(text) { $("status").textContent = text; }

async function session(category) {
  if (!sessions[category]) {
    status(`Loading the ${category} model (${manifest[category].mb} MB, once)…`);
    sessions[category] = ort.InferenceSession.create(`models/${manifest[category].onnx}`, { executionProviders: ["wasm"] });
  }
  return sessions[category];
}

function toTensor(ctx, size) {
  const rgba = ctx.getImageData(0, 0, size, size).data;
  const plane = size * size, x = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) x[c * plane + i] = (rgba[4 * i + c] / 255 - MEAN[c]) / STD[c];
  }
  return new ort.Tensor("float32", x, [1, 3, size, size]);
}

function jet(v) {   // v in [0, 1] -> [r, g, b] in [0, 255], like OpenCV COLORMAP_JET
  const f = (x) => Math.max(0, Math.min(1, x));
  return [f(1.5 - Math.abs(4 * v - 3)), f(1.5 - Math.abs(4 * v - 2)), f(1.5 - Math.abs(4 * v - 1))].map((c) => Math.round(255 * c));
}

async function inspect(source) {
  const category = $("category").value, size = manifest[category].size, threshold = manifest[category].threshold;
  const bitmap = await createImageBitmap(source);
  const input = $("input");
  input.width = input.height = size;
  const ctx = input.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, size, size);
  const sess = await session(category);
  status("Running…");
  const t0 = performance.now();
  const out = await sess.run({ image: toTensor(ctx, size) });
  const ms = performance.now() - t0;
  const score = out.score.data[0], amap = out.anomaly_map.data;
  const [h, w] = out.anomaly_map.dims.slice(-2);

  const heat = $("heat");
  heat.width = w; heat.height = h;
  const hctx = heat.getContext("2d");
  hctx.drawImage(input, 0, 0, w, h);
  const img = hctx.getImageData(0, 0, w, h);
  // blue = the image's typical level (median); red = its peak, or the threshold if the peak stays below it
  const sorted = Float32Array.from(amap).sort();
  const lo = sorted[Math.floor(amap.length / 2)], hi = Math.max(sorted[amap.length - 1], threshold);
  for (let i = 0; i < w * h; i++) {
    const [r, g, b] = jet(Math.min(Math.max((amap[i] - lo) / Math.max(hi - lo, 1e-9), 0), 1));
    img.data[4 * i] = 0.55 * img.data[4 * i] + 0.45 * r;
    img.data[4 * i + 1] = 0.55 * img.data[4 * i + 1] + 0.45 * g;
    img.data[4 * i + 2] = 0.55 * img.data[4 * i + 2] + 0.45 * b;
  }
  hctx.putImageData(img, 0, 0);

  const bad = score >= threshold;
  $("verdict").textContent = bad ? "DEFECT" : "OK";
  $("verdict").className = "verdict " + (bad ? "bad" : "ok");
  $("detail").textContent = `score ${score.toFixed(2)} · threshold ${threshold.toFixed(2)}` +
    (current ? ` · ground truth: ${current.label}` : "");
  status(`Inference ${Math.round(ms)} ms in this browser (${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? "s" : ""}).`);
  window.lastResult = { category, score, threshold, defective: bad, ms };   // read by the automated check
}

function showV2(ex) {   // v2 output computed offline (demo_v2.py): the model is too heavy for the browser
  const img = $("v2img"), v = ex && ex.v2;
  img.hidden = !v;
  if (!v) {
    $("v2verdict").textContent = "—";
    $("v2verdict").className = "verdict";
    $("v2detail").textContent = ex ? "No v2 output for this example." :
      "v2 runs offline only (GPU-size model): available for the examples above.";
    return;
  }
  img.src = `examples/${v.file}`;
  $("v2verdict").textContent = v.decision;
  $("v2verdict").className = "verdict " + { accept: "ok", review: "review", reject: "bad" }[v.zone];
  $("v2detail").textContent = `score ${v.score.toFixed(2)} · OK below ${v.t_accept.toFixed(2)}, defect from ` +
    `${v.t_reject.toFixed(2)} · ground truth: ${ex.label}`;
}

function showExamples() {
  const box = $("examples"), category = $("category").value;
  box.replaceChildren();
  for (const ex of examples.filter((e) => e.category === category)) {
    const b = document.createElement("button");
    b.type = "button";
    b.title = `${ex.label} (${ex.file})`;
    b.innerHTML = `<figure style="margin:0"><img alt="" src="examples/${ex.file}"><figcaption>${ex.label}</figcaption></figure>`;
    b.onclick = async () => {
      current = ex;
      showV2(ex);
      try { await inspect(await (await fetch(`examples/${ex.file}`)).blob()); } catch (e) { status("Error: " + e.message); }
    };
    box.appendChild(b);
  }
}

async function main() {
  try {
    manifest = await (await fetch("manifest.json")).json();
    examples = await (await fetch("examples/examples.json")).json();
  } catch (e) { status("Could not load the model list: " + e.message); return; }
  const select = $("category");
  for (const c of Object.keys(manifest)) select.add(new Option(c, c));
  select.onchange = () => { showExamples(); showV2(undefined); session(select.value).then(() => status("Model ready.")); };
  $("file").onchange = async (ev) => {
    const f = ev.target.files[0];
    if (!f) return;
    current = null;
    showV2(null);
    try { await inspect(f); } catch (e) { status("Error: " + e.message); }
  };
  showExamples();
  try { await session(select.value); status("Model ready: pick an example or upload an image."); }
  catch (e) { status("Could not load the model: " + e.message); }
}
main();
