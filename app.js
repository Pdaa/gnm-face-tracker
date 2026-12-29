// GNM Face Tracker: live webcam face tracking with Google's GNM in the browser.
//   1. GNM landmark model (edge_xxs, LiteRT.js) -> 729 face points per frame.
//   2. Head pose: Gauss-Newton on the GNM Head landmark vertices (perspective).
//   3. Expression (+ head shape during calibration): regularised Gauss-Newton
//      on the GNM expression / identity coefficients.
//   4. WebGL2 renders the GNM Head mesh; blendshapes are applied on the GPU.
import {setupVersion} from './version.js';
import {createOsc} from './osc.js';
import {loadLiteRt, loadAndCompile, Tensor} from './lib/litert.js';

const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
// OSC in (see osc.js and setupOsc below)
const osc = createOsc({app: 'face', title: 'GNM Face Tracker', version: new URL(import.meta.url).searchParams.get('v') || 'dev',
  port: 9990, wsPort: 9980, relayFile: 'gnm_relay.py'});
const ROI = 448;
const NO_FACE_SIGMA = 0.05;       // median normalised sigma above this = no face
const EXPAND = 0.2;               // ROI expansion factor (from model metadata)
const CALIB_FRAMES = 60;
// Head shape (identity) as in Google's GNM video fitter: one shape fitted to many
// keyframes spread over time, each with its own expression and pose, instead of
// following the first frames one by one (which bakes their expressions in).
const ID_KEYS = Number(params.get('idkeys')) || 24, ID_KEY_EVERY = 3, ID_KEY_EVERY_LATER = Number(params.get('idlater')) || 30;
const ID_CALIB_ITERS = Number(params.get('idci')) || 3;
const ID_REFINE_EVERY = Number(params.get('idevery')) || 15, ID_REFINE_KEYS = Number(params.get('idrk')) || 4;
let ID_JOINT = params.get('idjoint') !== '0';
let EXPR_REG = Number(params.get('ereg')) || 1e-5, ID_REG = Number(params.get('ireg')) || 3e-6, COEF_MAX = Number(params.get('cmax')) || 4;
let EXACT_GRAD = params.get('exact') !== '0';   // exact perspective gradient in the shape solve
let GN_ROUNDS = Number(params.get('gn')) || 2, CG_ITERS = Number(params.get('cgi')) || 60;   // solver work per frame
let LM_CONF = params.get('conf') === '1';          // weight landmarks by the landmark model's confidence (as Google's fitter)
// tracking settings: from the URL, and changeable live over OSC (/face/tracking/…)
let TONGUE_REG = Number(params.get('treg')) || 3e-5;   // the tongue is often hidden: keep it calmer than the face
let COLLIDE_W = Number(params.get('cw')) || 10;       // weight of mouth collisions vs a landmark
// tongue gate: lips apart at least this much, and the tongue tip this far past the lower lip (face units)
let TG_SIG0 = Number(params.get('ts0')) || 1.0, TG_SIG1 = Number(params.get('ts1')) || 1.6;   // tongue tip uncertainty (x median) that means "out"
let TG_GAP0 = Number(params.get('tgap')) || 0.005, TG_PAST0 = params.has('tp0') ? Number(params.get('tp0')) : 0.0, TG_PAST1 = Number(params.get('tp1')) || 0.02;
// Sticky lips (GNM's fitter, losses/sticky_lips.py): lips that are almost
// touching are pulled shut, instead of hovering a hair apart.
let STICKY_GAP = (Number(params.get('sg')) || 1.5) / 1000, STICKY_W = params.has('sw') ? Number(params.get('sw')) : 3;
// Extra weight on the mouth landmarks (lips and teeth) for the lips and jaw, so
// the lips follow the mouth instead of being outvoted by the rest of the face.
let MOUTH_W = params.has('mw') ? Number(params.get('mw')) : 3;
let DAMP = Number(params.get('damp')) || 3e-4;   // ties expressions to the previous frame
const HOLD_MS = 400;              // keep showing the last pose this long when a frame drops

// --------------------------------------------------------------------------
// Loading
// --------------------------------------------------------------------------
const files = {
  meta: ['models/head_meta.json', 33e3],
  template: ['models/head_template.bin', 214e3],
  tris: ['models/head_tris.bin', 203e3],
  expr: ['models/head_expr.bin', 20.5e6],
  id: ['models/head_id.bin', 9.4e6],
  skin: ['models/head_skin.bin', 71e3],
  o2p: ['models/openxr_to_pca.bin', 104e3],
  bsNames: ['models/openxr_names.json', 1.3e3],
  parts: ['models/head_parts.bin', 212e3],
  col: ['models/head_col2.bin', 18e3],
  tongue: ['models/head_mouth5.json', 0.3e3],
  fitM: ['models/head_fitM.bin', 6.5e6],
  tflite: ['models/landmarks_edge_xxs.tflite', 33.4e6],
};
const totalBytes = Object.values(files).reduce((a, f) => a + f[1], 0);
const loaded = {};
function setProgress() {
  const got = Object.values(loaded).reduce((a, b) => a + b, 0);
  $('loadBar').style.width = `${Math.min(100, (100 * got) / totalBytes).toFixed(1)}%`;
  $('loadText').textContent = `${(got / 1e6).toFixed(1)} / ${(totalBytes / 1e6).toFixed(0)} MB`;
}
const ASSET_VERSION = '1.8.0';   // bump when model files change, so browsers don't mix old and new
async function fetchBuf(key) {
  const [url] = files[key];
  const res = await fetch(`${url}?v=${ASSET_VERSION}`);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value); n += value.length; loaded[key] = n; setProgress();
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

// --------------------------------------------------------------------------
// Landmark model (LiteRT.js) with WebGPU self-test and CPU fallback
// --------------------------------------------------------------------------
let model = null, backendName = '';
async function initModel(tfliteBuf) {
  $('loadTitle').textContent = 'Starting the face model…';
  let threads = false;
  if (self.crossOriginIsolated && params.get('threads') !== '0') {
    try { await loadLiteRt('./lib/wasm/', {threads: true}); threads = true; }
    catch (e) { console.warn('threaded runtime unavailable:', e.message); }
  }
  if (!threads) await loadLiteRt('./lib/wasm/');
  const bytes = new Uint8Array(tfliteBuf);
  const want = params.get('backend');
  if (want !== 'wasm' && 'gpu' in navigator) {
    try {
      const m = await loadAndCompile(bytes.slice(), {accelerator: 'webgpu'});
      if (await selfTest(m)) { model = m; backendName = 'GPU (WebGPU)'; return; }
      console.warn('WebGPU results did not match the reference; using CPU.');
      try { m.delete?.(); } catch {}
    } catch (e) { console.warn('WebGPU unavailable:', e.message); }
  }
  model = await loadAndCompile(bytes, {accelerator: 'wasm'});
  backendName = threads ? `CPU (${navigator.hardwareConcurrency} threads)` : 'CPU (1 thread)';
}
async function selfTest(m) {
  const img = new Image(); img.src = 'selftest/crop.png'; await img.decode();
  const c = new OffscreenCanvas(ROI, ROI); const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  const rgb = rgbaToRgb(g.getImageData(0, 0, ROI, ROI).data);
  const ref = await (await fetch('selftest/ref.json')).json();
  const {px} = await runModel(m, rgb);
  let maxd = 0;
  for (let i = 0; i < 729; i++) for (let j = 0; j < 2; j++) maxd = Math.max(maxd, Math.abs(px[i * 2 + j] - ref.pixel[i][j]));
  console.log('WebGPU self-test max diff (px):', maxd);
  return maxd < 3;
}
function rgbaToRgb(d) {
  const out = new Uint8Array((d.length / 4) * 3);
  for (let i = 0, j = 0; i < d.length; i += 4) { out[j++] = d[i]; out[j++] = d[i + 1]; out[j++] = d[i + 2]; }
  return out;
}
async function runModel(m, rgb) {
  const input = new Tensor(rgb, [1, ROI, ROI, 3]);
  const outs = await m.run([input]);
  input.delete();
  let px = null, va = null;
  for (const t of outs) {
    const w = await t.moveTo('wasm');
    const a = w.toTypedArray().slice();
    w.delete(); t.delete?.();
    if (a.length === 1458) px = a; else va = a;
  }
  return {px, va};
}

// --------------------------------------------------------------------------
// Sending to other apps: OpenXR blendshapes + WebSocket to the local relay
// --------------------------------------------------------------------------
const sender = {
  ws: null, mapper: null, names: null, loading: null, retry: null,
  url: params.get('relay') || 'ws://localhost:9980',
  get enabled() { return $('tSend').checked; },
  setStatus(cls, text) { const el = $('sendStatus'); el.className = `pill ${cls}`; el.textContent = text; },
  async ensureMapper() {
    if (this.mapper) return;
    if (!this.loading) {
      this.loading = (async () => {
        this.setStatus('wait', 'loading…');
        const [m, names] = await Promise.all([
          loadAndCompile(`./models/openxr_mapper.tflite?v=${ASSET_VERSION}`, {accelerator: 'wasm'}),
          fetch(`models/openxr_names.json?v=${ASSET_VERSION}`).then((r) => r.json())]);
        this.mapper = m; this.names = names.names; this.inDim = names.input_dimension;
      })();
    }
    await this.loading;
  },
  connect() {
    if (!this.enabled || (this.ws && this.ws.readyState <= 1)) return;
    this.setStatus('wait', 'connecting…');
    let ws;
    try { ws = new WebSocket(this.url); } catch (e) { this.setStatus('off', 'relay not found'); this.schedule(); return; }
    this.ws = ws;
    ws.onopen = () => { this.setStatus('ok', 'connected'); this.pushedSaved = false; };
    ws.onmessage = (ev) => {   // the relay reports its outputs
      let m; try { m = JSON.parse(ev.data); } catch { return; }
      if (m.type === 'osc') { osc.handle(m.address, m.args || []); return; }
      if (m.type !== 'config') return;
      const saved = outputs.load();
      if (saved && !this.pushedSaved) { this.pushedSaved = true; this.sendConfig(saved); return; }
      outputs.fill(m.config); outputs.status(m.outputs, true);
    };
    ws.onclose = () => { if (this.ws === ws) this.ws = null; if (this.enabled) { this.setStatus('off', 'relay not running'); this.schedule(); } };
    ws.onerror = () => {};
  },
  schedule() { clearTimeout(this.retry); this.retry = setTimeout(() => this.connect(), 2000); },
  async toggle() {
    if (this.enabled) {
      try { await this.ensureMapper(); } catch (e) { console.error(e); this.setStatus('off', 'mapper failed'); return; }
      this.connect();
      $('sendHelp').open = true;
      $('bsBox').classList.add('on');
    } else {
      clearTimeout(this.retry);
      if (this.ws) { const w = this.ws; this.ws = null; w.close(); }
      this.setStatus('off', 'off');
      $('bsBox').classList.remove('on');
    }
  },
  async blendshapes(expr) {
    const x = new Float32Array(this.inDim);
    for (let i = 0; i < expr.length && i < x.length; i++) x[i] = expr[i];
    const input = new Tensor(x, [1, this.inDim]);
    const outs = await this.mapper.run([input]);
    input.delete();
    const w = await outs[0].moveTo('wasm');
    const y = w.toTypedArray().slice();
    w.delete(); outs[0].delete?.();
    const bs = {};
    this.names.forEach((n, i) => { bs[n] = Math.round(Math.max(0, Math.min(1, y[i])) * 1e4) / 1e4; });
    return bs;
  },
  send(msg) { if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(msg)); },
  sendConfig(cfg) { if (this.ws && this.ws.readyState === 1) { this.ws.send(JSON.stringify({type: 'config', config: cfg})); return true; } return false; },
};

// Outputs menu: settings for the relay (saved in this browser)
const outputs = {
  KEY: 'gnm-face-tracker-outputs',
  fields() { return document.querySelectorAll('#outMenu [data-k]'); },
  read() {
    const cfg = {};
    for (const el of this.fields()) {
      const [g, k] = el.dataset.k.split('.');
      cfg[g] = cfg[g] || {};
      cfg[g][k] = el.type === 'checkbox' ? el.checked : el.type === 'number' ? Number(el.value) : el.value.trim();
    }
    return cfg;
  },
  fill(cfg) {
    for (const el of this.fields()) {
      const [g, k] = el.dataset.k.split('.'); const v = cfg?.[g]?.[k];
      if (v === undefined) continue;
      if (el.type === 'checkbox') el.checked = !!v; else el.value = v;
    }
  },
  load() { try { return JSON.parse(localStorage.getItem(this.KEY) || 'null'); } catch { return null; } },
  save(cfg) { try { localStorage.setItem(this.KEY, JSON.stringify(cfg)); } catch {} },
  status(lines, ok) { const el = $('outStatus'); el.textContent = Array.isArray(lines) ? lines.join('\n') : lines; el.classList.toggle('ok', !!ok); },
  apply() {
    const cfg = this.read();
    this.save(cfg);
    if (!sender.sendConfig(cfg)) this.status('Saved. It will be applied when the relay is connected (tick Send to apps).', false);
  },
  init() {
    const DEFAULTS = {livelink: {on: true, host: '127.0.0.1', port: 11111, subject: 'MaxRandomFace', fps: 30},
      feature: {on: true, host: '127.0.0.1', port: 8339, style: 'max', prefix: '/feature'},
      osc: {on: true, host: '127.0.0.1', port: 8338, faceosc: true, gnm: true},
      udp: {on: false, host: '127.0.0.1', port: 9000}, invert: {yaw: false, pitch: false, roll: false}};
    this.fill(DEFAULTS); const saved = this.load(); if (saved) this.fill(saved);
    let timer = null;
    for (const el of this.fields()) el.addEventListener(el.tagName === 'INPUT' && el.type !== 'checkbox' ? 'input' : 'change', () => {
      if (el.dataset.k === 'feature.style') { const pre = document.querySelector('[data-k="feature.prefix"]'); pre.value = el.value === 'max' ? '/feature' : '/arkit'; }
      clearTimeout(timer); timer = setTimeout(() => this.apply(), 400);
    });
    $('btnOut').onclick = (e) => { e.stopPropagation(); $('outMenu').hidden = !$('outMenu').hidden; };
    $('outMenu').addEventListener('click', (e) => e.stopPropagation());
    document.addEventListener('click', () => { $('outMenu').hidden = true; });
  },
};
outputs.init();
$('tSend').addEventListener('change', () => sender.toggle());
function showBlendshapes(bs) {
  const box = $('bsBox');
  if (!box.firstChild) {
    for (const n of Object.keys(bs)) { const d = document.createElement('div'); d.innerHTML = `<i></i><span>${n}</span>`; box.appendChild(d); }
  }
  let i = 0;
  for (const n of Object.keys(bs)) { box.children[i++].firstChild.style.width = `${(bs[n] * 60).toFixed(0)}px`; }
}

// --------------------------------------------------------------------------
// ROI handling (port of gnm.prediction ROI: square framing + expansion)
// --------------------------------------------------------------------------
function squareRoi(x0, y0, x1, y1, expand) {
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const s = Math.max(x1 - x0, y1 - y0) * (1 + expand);
  return {x: cx - s / 2, y: cy - s / 2, size: s};
}
const roiCanvas = new OffscreenCanvas(ROI, ROI);
const roiCtx = roiCanvas.getContext('2d', {willReadFrequently: true});
function cropRoi(src, roi) {
  const k = ROI / roi.size;
  roiCtx.setTransform(1, 0, 0, 1, 0, 0);
  roiCtx.fillStyle = '#000'; roiCtx.fillRect(0, 0, ROI, ROI);
  roiCtx.imageSmoothingEnabled = true; roiCtx.imageSmoothingQuality = 'high';
  roiCtx.setTransform(k, 0, 0, k, -roi.x * k, -roi.y * k);
  roiCtx.drawImage(src, 0, 0);
  return rgbaToRgb(roiCtx.getImageData(0, 0, ROI, ROI).data);
}
async function predict(src, roi) {
  const {px, va} = await runModel(model, cropRoi(src, roi));
  const k = roi.size / ROI;
  const pts = new Float64Array(1458);
  for (let i = 0; i < 729; i++) { pts[2 * i] = px[2 * i] * k + roi.x; pts[2 * i + 1] = px[2 * i + 1] * k + roi.y; }
  const sig = new Float64Array(729);
  for (let i = 0; i < 729; i++) sig[i] = Math.sqrt(Math.max(va[i], 0)) / ROI;
  const sorted = Array.from(sig).sort((a, b) => a - b);
  return {pts, sig, medSigma: sorted[364]};
}
function bbox(pts) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < 729; i++) {
    const x = pts[2 * i], y = pts[2 * i + 1];
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return [x0, y0, x1, y1];
}
function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy, ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

// Online tracker: detect on the full frame (iteratively), then follow.
const tracker = {
  roi: null,
  async step(src, w, h) {
    if (!this.roi) {
      let roi = squareRoi(0, 0, w, h, 0), prevBox = null, pred = null;
      for (let s = 0; s < 3; s++) {
        pred = await predict(src, roi);
        if (!(pred.medSigma < NO_FACE_SIGMA * 2)) return null;
        const b = bbox(pred.pts);
        if (b[2] - b[0] < 8 || b[3] - b[1] < 8) return null;
        roi = squareRoi(...b, EXPAND);
        if (prevBox && iou(prevBox, b) > 0.95) break;
        prevBox = b;
      }
      pred = await predict(src, roi);
      if (!(pred.medSigma < NO_FACE_SIGMA)) return null;
      this.roi = squareRoi(...bbox(pred.pts), EXPAND);
      return pred;
    }
    const pred = await predict(src, this.roi);
    if (!(pred.medSigma < NO_FACE_SIGMA)) { this.roi = null; return null; }
    const b = bbox(pred.pts);
    if (b[2] - b[0] < 8) { this.roi = null; return null; }
    const next = squareRoi(...b, EXPAND), cur = this.roi;
    // Small ROI moves are mostly landmark noise: damp them so the crop (and
    // with it the landmarks) doesn't shiver; follow big moves immediately.
    const move = Math.hypot(next.x + next.size / 2 - cur.x - cur.size / 2, next.y + next.size / 2 - cur.y - cur.size / 2) / cur.size;
    const grow = Math.abs(next.size / cur.size - 1);
    if (move < 0.06 && grow < 0.08) {
      const k = 0.35;
      next.x = cur.x + (next.x - cur.x) * k; next.y = cur.y + (next.y - cur.y) * k; next.size = cur.size + (next.size - cur.size) * k;
    }
    this.roi = next;
    return pred;
  },
};

// --------------------------------------------------------------------------
// GNM Head data + live fitter
// --------------------------------------------------------------------------
let H = null;       // head data
// Mouth collisions, as in GNM's own fitter (gnm/prediction/fitter/losses/
// convex_hull.py): lip and cheek points must stay outside convex hulls of the
// tongue and of each row of teeth (2 mm skin margin). We test 400 lip/cheek
// points against the hulls, deformed with the current coefficients.
const COLLIDE_PAD = 0.002, LIP0 = 200;          // lower face (lips, jaw) = expression components 200..349
function setupMouthCollisions(meta, {V, NE, NI, NTG, T, exprQ, idQ, seR, siR, B, L, P}) {
  if (!meta.hulls || !meta.mouth_query) return null;
  const sIdx = new Map(), S = [];
  const add = (v) => { if (!sIdx.has(v)) { sIdx.set(v, S.length); S.push(v); } return sIdx.get(v); };
  const query = meta.mouth_query.map(add);
  const hulls = Object.entries(meta.hulls).map(([name, h]) => ({name, verts: h.verts.map(add), tris: h.tris.map((t) => t.map(add))}));
  // sticky lips: 5 x 19 grids on the inside of each lip, with template normals (for the sign)
  const sticky = meta.sticky_upper ? {
    up: meta.sticky_upper.map((r) => r.map(add)), lo: meta.sticky_lower.map((r) => r.map(add)),
    nrm: new Map(Object.entries(meta.sticky_normals).map(([v, n]) => [sIdx.get(Number(v)), n])),
  } : null;
  const nS = S.length, NX = NE + NTG, NP = NX + NI;
  const Ts = new Float64Array(nS * 3), Bs = new Float32Array(NP * nS * 3);
  S.forEach((v, i) => { for (let c = 0; c < 3; c++) Ts[i * 3 + c] = T[v * 3 + c]; });
  for (let p = 0; p < NP; p++) {
    const q = p < NX ? exprQ : idQ, k = p < NX ? p : p - NX, sc = p < NX ? seR[k] : siR[k], off = k * V * 3;
    S.forEach((v, i) => { const o = (p * nS + i) * 3; Bs[o] = q[off + v * 3] * sc; Bs[o + 1] = q[off + v * 3 + 1] * sc; Bs[o + 2] = q[off + v * 3 + 2] * sc; });
  }
  // landmark "stiffness" of the lower-face components: sum over landmarks of B^T B
  // (3D, so it doesn't depend on head pose): how much moving them would cost the fit
  const NM = Math.max(0, Math.min(NE, 350) - LIP0), AL = new Float64Array(NM * NM), n3 = L * 3;
  for (let a = 0; a < NM; a++) for (let b = a; b < NM; b++) {
    const oa = (LIP0 + a) * n3, ob = (LIP0 + b) * n3; let sum = 0;
    for (let i = 0; i < n3; i++) sum += B[oa + i] * B[ob + i];
    AL[a * NM + b] = AL[b * NM + a] = sum;
  }
  return {S, nS, NX, NP, Ts, Bs, query, hulls, sticky, NM, AL, X: new Float64Array(nS * 3)};
}

function setupHead(buf) {
  const meta = JSON.parse(new TextDecoder().decode(buf.meta));
  if (buf.tongue) Object.assign(meta, JSON.parse(new TextDecoder().decode(buf.tongue)));
  const V = meta.num_vertices, NE = meta.num_expr_fit, NI = meta.num_id_fit;   // fitted components
  const NEr = meta.num_expr, NIr = meta.num_id;                                  // rendered components
  const idx = meta.landmark_indices, L = idx.length, P = NE + NI;
  const T = new Float32Array(buf.template);
  const exprQ = new Int8Array(buf.expr), idQ = new Int8Array(buf.id);
  const seR = Float64Array.from(meta.expr_scale), siR = Float64Array.from(meta.id_scale);
  const se = seR.subarray(0, NE), si = siR.subarray(0, NI);
  // Landmark-only bases: B[p][l][c], expression rows first, then identity.
  const B = new Float64Array(P * L * 3);
  for (let p = 0; p < P; p++) {
    const q = p < NE ? exprQ : idQ, k = p < NE ? p : p - NE, sc = p < NE ? se[k] : si[k];
    const off = k * V * 3;
    for (let l = 0; l < L; l++) {
      const v = idx[l] * 3, o = (p * L + l) * 3;
      B[o] = q[off + v] * sc; B[o + 1] = q[off + v + 1] * sc; B[o + 2] = q[off + v + 2] * sc;
    }
  }
  const lmT = new Float64Array(L * 3);
  for (let l = 0; l < L; l++) for (let c = 0; c < 3; c++) lmT[l * 3 + c] = T[idx[l] * 3 + c];
  const cm = [0, 0, 0];
  for (let l = 0; l < L; l++) for (let c = 0; c < 3; c++) cm[c] += lmT[l * 3 + c] / L;
  let xr = [Infinity, -Infinity];
  for (let l = 0; l < L; l++) { xr[0] = Math.min(xr[0], lmT[l * 3]); xr[1] = Math.max(xr[1], lmT[l * 3]); }
  // Tongue: GNM's last 32 expression components (tongue_mean + 31) are fitted
  // separately, to the landmarks that lie on the tongue (66 of the 729).
  const TG0 = NE, NTG = Math.max(0, Math.min(32, NEr - NE));
  const tgL = idx.map((v, l) => (meta.tongue_landmarks ? meta.tongue_landmarks.includes(l) : false) ? l : -1).filter((l) => l >= 0);
  const Bt = new Float64Array(NTG * tgL.length * 3);
  for (let k = 0; k < NTG; k++) {
    const off = (TG0 + k) * V * 3, sc = seR[TG0 + k];
    tgL.forEach((l, j) => { const v = idx[l] * 3, o = (k * tgL.length + j) * 3; Bt[o] = exprQ[off + v] * sc; Bt[o + 1] = exprQ[off + v + 1] * sc; Bt[o + 2] = exprQ[off + v + 2] * sc; });
  }
  const lipU = meta.upper_inner_lip || [], lipL = meta.lower_inner_lip || [], tgTip = meta.tongue_tip || [];
  const mouth = setupMouthCollisions(meta, {V, NE, NI, NTG, T, exprQ, idQ, seR, siR, B, L, P});
  // mouth landmarks: lips and teeth (a box around the mouth in the template, minus the tongue)
  const col0 = new Uint8Array(buf.col), mouthL = [];
  for (let l = 0; l < L; l++) {
    const x = lmT[3 * l], y = lmT[3 * l + 1], z = lmT[3 * l + 2];
    if (Math.abs(x) < 0.03 && y > 0.212 && y < 0.252 && z > 0.105 && col0[idx[l]] !== 6) mouthL.push(l);
  }
  if (mouth) {   // their 3D moments for the lower-face components (like H.M, but mouth only)
    mouth.lm = mouthL;
    const NM = mouth.NM, n3 = L * 3, AMm = Array.from({length: 6}, () => new Float64Array(NM * NM));
    const pairs = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    for (let a = 0; a < NM; a++) for (let b = a; b < NM; b++) {
      const oa = (LIP0 + a) * n3, ob = (LIP0 + b) * n3;
      pairs.forEach(([i, j], k) => {
        let sum = 0;
        for (const l of mouthL) sum += B[oa + 3 * l + i] * B[ob + 3 * l + j] + (i !== j ? B[oa + 3 * l + j] * B[ob + 3 * l + i] : 0);
        AMm[k][a * NM + b] = AMm[k][b * NM + a] = sum;
      });
    }
    mouth.AM = AMm;
  }
  H = {meta, V, NE, NI, NEr, NIr, seR, siR, L, P, idx, T, exprQ, idQ, se, si, B, lmT, cm, TG0, NTG, tgL, Bt, lipU, lipL, tgTip, mouth,
       skin: new Uint8Array(buf.skin), col: new Uint8Array(buf.col), o2p: new Float32Array(buf.o2p), parts: new Uint16Array(buf.parts),
       bsNames: JSON.parse(new TextDecoder().decode(buf.bsNames)).names,
       lmWidth: xr[1] - xr[0], M: new Float32Array(buf.fitM),
       tris: new Uint16Array(buf.tris), conn: meta.connectivity};
  // Landmarks on the neck follow GNM's neck joint, not the head (Google's fitter poses
  // neck and head separately). Our head is one rigid transform, so those landmarks
  // would pull the head pose, expression and shape the wrong way: leave them out.
  H.lmMask = new Float64Array(L).fill(1);
  if (params.get('neck') !== '1') {
    const sk = H.skin, Pf = P, PP = Pf * Pf, Mf = H.M, n3 = L * 3, out = [];
    // (also the eyeball landmarks: they follow the eye joints, i.e. the gaze, which we don't fit)
    // (and the tongue landmarks: the tongue is solved on its own; in the main solve they
    //  would bend the jaw and lips towards a tongue that sticks out)
    const tg = new Set(params.get('tglm') === '1' ? [] : (meta.tongue_landmarks || []));
    for (let l = 0; l < L; l++) if (sk[4 * idx[l]] > 2 || tg.has(l) || (params.get('eyelm') !== '1' && (sk[4 * idx[l] + 2] > 2 || sk[4 * idx[l] + 3] > 2))) { H.lmMask[l] = 0; out.push(l); }
    const pairs = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    const col = new Float64Array(Pf * 3);
    for (const l of out) {            // remove their share from the precomputed normal matrix
      for (let p = 0; p < Pf; p++) for (let c = 0; c < 3; c++) col[3 * p + c] = B[p * n3 + 3 * l + c];
      pairs.forEach(([i, j], k) => {
        const blk = Mf.subarray(k * PP, (k + 1) * PP);
        for (let p = 0; p < Pf; p++) { const bp = col[3 * p + i], row = p * Pf; if (bp) for (let q = 0; q < Pf; q++) blk[row + q] -= bp * col[3 * q + j]; }
      });
    }
    H.neckLandmarks = out.length;
  }
}

const fit = {
  R: null, t: null, beta: null, alpha: null, tongue: null, calib: 0, K: null,
  collide: params.get('collide') !== '0',   // mouth collision test (teeth & tongue behind the lips)
  sticky: params.get('sticky') !== '0',     // sticky lips (nearly closed lips close)
  reset() { this.R = null; this.t = null; if (this.tongue) this.tongue.fill(0); },
  init() {
    this.beta = new Float64Array(H.NE); this.alpha = new Float64Array(H.NI); this.tongue = new Float64Array(H.NTG);
    this.X = new Float64Array(H.L * 3); this.calib = 0;
  },
  recalibrate() { this.alpha.fill(0); this.calib = 0; this.keys = []; this.nFrames = 0; manip.updateIdentity(); },
  keys: [], nFrames: 0, keyTurn: 0,
  addKey(obs, faceScale) {   // keep keyframes spread over the whole session (reservoir)
    const k = {obs: Float64Array.from(obs), fs: faceScale, beta: Float64Array.from(this.beta), R: this.R.slice(), t: this.t.slice()};
    if (this.keys.length < ID_KEYS) this.keys.push(k);
    else this.keys[Math.floor(Math.random() * ID_KEYS)] = k;
  },
  // Identity from all keyframes together (expressions and poses of the keyframes refitted first).
  refineIdentity(iters, keysPerIter = Infinity) {
    const keys = this.keys;
    if (keys.length < 3) return;
    const {L, NE, NI, B, M} = H, Pf = NE + NI, PP = Pf * Pf, n = L * 3;
    const save = {beta: this.beta, R: this.R, t: this.t};
    for (let it = 0; it < iters; it++) {
      const m = Math.min(keys.length, keysPerIter);
      for (let j = 0; j < m; j++) {      // 1) each keyframe's expression and pose with the current shape
        const k = keys[(this.keyTurn++) % keys.length];
        this.beta = k.beta; this.R = k.R; this.t = k.t;
        if (this.solvePose(k.obs, this.points(), 2, k.fs)) { this.solveShape(k.obs, k.fs, false); k.R = this.R; k.t = this.t; }
      }
      const A = new Float64Array(NI * NI), g = new Float64Array(NI);   // 2) the shape from all keyframes
      for (const k of keys) {
        this.beta = k.beta; this.R = k.R; this.t = k.t;
        const {f, cx, cy} = this.K, R = this.R, t = this.t, X = this.points(), wv = new Float64Array(n);
        let zs = 0;
        for (let l = 0; l < L; l++) {
          const X0 = X[3 * l], X1 = X[3 * l + 1], X2 = X[3 * l + 2];
          const xc = R[0] * X0 + R[1] * X1 + R[2] * X2 + t[0], yc = R[3] * X0 + R[4] * X1 + R[5] * X2 + t[1];
          const z = Math.max(R[6] * X0 + R[7] * X1 + R[8] * X2 + t[2], 1e-6);
          zs += z;
          const mk = H.lmMask[l], ru = mk * (k.obs[2 * l] - (f * xc / z + cx)) / k.fs, rv = mk * (k.obs[2 * l + 1] - (f * yc / z + cy)) / k.fs;
          wv[3 * l] = R[0] * ru + R[3] * rv; wv[3 * l + 1] = R[1] * ru + R[4] * rv; wv[3 * l + 2] = R[2] * ru + R[5] * rv;
        }
        const sc = f / (zs / L) / k.fs, s2 = sc * sc;
        for (let q = 0; q < NI; q++) { let acc = 0; const o = (NE + q) * n; for (let i = 0; i < n; i++) acc += B[o + i] * wv[i]; g[q] += sc * acc; }
        const r0 = R[6], r1 = R[7], r2 = R[8];
        const c00 = s2 * (1 - r0 * r0), c11 = s2 * (1 - r1 * r1), c22 = s2 * (1 - r2 * r2), c01 = -s2 * r0 * r1, c02 = -s2 * r0 * r2, c12 = -s2 * r1 * r2;
        for (let a = 0; a < NI; a++) {
          const rp = (NE + a) * Pf;
          for (let b = a; b < NI; b++) {
            const pq = rp + NE + b, qp = (NE + b) * Pf + NE + a;
            A[a * NI + b] += c00 * M[pq] + c11 * M[PP + pq] + c22 * M[2 * PP + pq]
              + c01 * (M[3 * PP + pq] + M[3 * PP + qp]) + c02 * (M[4 * PP + pq] + M[4 * PP + qp]) + c12 * (M[5 * PP + pq] + M[5 * PP + qp]);
          }
        }
      }
      for (let a = 0; a < NI; a++) {
        for (let b = 0; b < a; b++) A[a * NI + b] = A[b * NI + a];
        A[a * NI + a] += ID_REG * keys.length; g[a] -= ID_REG * keys.length * this.alpha[a];
      }
      const d = cg(A, g, NI, 80);
      for (let a = 0; a < NI; a++) this.alpha[a] = Math.max(-4, Math.min(4, this.alpha[a] + Math.max(-1, Math.min(1, d[a]))));
    }
    this.beta = save.beta; this.R = save.R; this.t = save.t;
  },
  setCamera(w, h) { const f = Math.max(w, h); this.K = {f, cx: w / 2, cy: h / 2}; },
  points() {   // current shape at the landmark vertices
    const {L, NE, NI, B, lmT} = H, X = this.X, P = NE + NI;
    X.set(lmT);
    const n = L * 3;
    for (let p = 0; p < P; p++) {
      const c = p < NE ? this.beta[p] : this.alpha[p - NE];
      if (c === 0) continue;
      const o = p * n;
      for (let i = 0; i < n; i++) X[i] += c * B[o + i];
    }
    return X;
  },
  initPose(obs) {
    const {f, cx, cy} = this.K;
    const [x0, y0, x1, y1] = bbox(obs);
    const Z = (f * H.lmWidth) / Math.max(x1 - x0, 1);
    let mx = 0, my = 0;
    for (let i = 0; i < 729; i++) { mx += obs[2 * i] / 729; my += obs[2 * i + 1] / 729; }
    this.R = [1, 0, 0, 0, -1, 0, 0, 0, -1];   // face (+z) towards the camera
    const pc = [((mx - cx) * Z) / f, ((my - cy) * Z) / f, Z];
    const Rc = mat3vec(this.R, H.cm);
    this.t = [pc[0] - Rc[0], pc[1] - Rc[1], pc[2] - Rc[2]];
  },
  solvePose(obs, X, iters, faceScale) {
    const {f, cx, cy} = this.K;
    const delta = 0.02 * faceScale;   // Huber threshold in pixels
    for (let it = 0; it < iters; it++) {
      const A = new Float64Array(36), g = new Float64Array(6);
      const R = this.R, t = this.t;
      for (let l = 0; l < 729; l++) {
        if (!H.lmMask[l]) continue;
        const X0 = X[3 * l], X1 = X[3 * l + 1], X2 = X[3 * l + 2];
        const qx = R[0] * X0 + R[1] * X1 + R[2] * X2;
        const qy = R[3] * X0 + R[4] * X1 + R[5] * X2;
        const qz = R[6] * X0 + R[7] * X1 + R[8] * X2;
        const xc = qx + t[0], yc = qy + t[1], z = Math.max(qz + t[2], 1e-6);
        const ru = obs[2 * l] - (f * xc / z + cx), rv = obs[2 * l + 1] - (f * yc / z + cy);
        const rn = Math.hypot(ru, rv);
        const w = rn > delta ? delta / rn : 1;
        // d(u,v)/dXc
        const a0 = f / z, a2 = -f * xc / (z * z), b1 = f / z, b2 = -f * yc / (z * z);
        // dXc/domega = -[q]x  -> rows: [0, qz, -qy], [-qz, 0, qx], [qy, -qx, 0]
        const ju = [a0 * 0 + a2 * qy, a0 * qz + a2 * -qx, a0 * -qy + a2 * 0, a0, 0, a2];
        const jv = [b1 * -qz + b2 * qy, b1 * 0 + b2 * -qx, b1 * qx + b2 * 0, 0, b1, b2];
        for (let i = 0; i < 6; i++) {
          g[i] += w * (ju[i] * ru + jv[i] * rv);
          for (let j = i; j < 6; j++) A[i * 6 + j] += w * (ju[i] * ju[j] + jv[i] * jv[j]);
        }
      }
      for (let i = 0; i < 6; i++) { for (let j = 0; j < i; j++) A[i * 6 + j] = A[j * 6 + i]; A[i * 7] *= 1.0001; A[i * 7] += 1e-9; }
      const d = solveDense(A, g, 6);
      if (!d) return false;
      this.R = matmul3(rodrigues([d[0], d[1], d[2]]), this.R);
      this.t = [this.t[0] + d[3], this.t[1] + d[4], this.t[2] + d[5]];
      if (!(this.t[2] > 0) || !isFinite(this.t[2])) return false;
    }
    return true;
  },
  solveShape(obs, faceScale, withId) {
    const {L, NE, NI, B, M} = H, Pfull = NE + NI, P = withId ? Pfull : NE;
    const {f, cx, cy} = this.K, R = this.R, t = this.t;
    const X = this.points();
    // residuals in face units, rotated back into model space
    const wv = new Float64Array(L * 3);
    let zs = 0;
    for (let l = 0; l < L; l++) {
      const X0 = X[3 * l], X1 = X[3 * l + 1], X2 = X[3 * l + 2];
      const xc = R[0] * X0 + R[1] * X1 + R[2] * X2 + t[0];
      const yc = R[3] * X0 + R[4] * X1 + R[5] * X2 + t[1];
      const z = Math.max(R[6] * X0 + R[7] * X1 + R[8] * X2 + t[2], 1e-6);
      zs += z;
      const mk = H.lmMask[l] * (LM_CONF && this.lmW ? this.lmW[l] : 1);
      const ru = mk * (obs[2 * l] - (f * xc / z + cx)) / faceScale;
      const rv = mk * (obs[2 * l + 1] - (f * yc / z + cy)) / faceScale;
      if (EXACT_GRAD) {   // exact perspective gradient (each point at its own depth), as Google's fitter
        const k = f / (z * faceScale), ux = xc / z, uy = yc / z;
        wv[3 * l] = k * (ru * (R[0] - ux * R[6]) + rv * (R[3] - uy * R[6]));
        wv[3 * l + 1] = k * (ru * (R[1] - ux * R[7]) + rv * (R[4] - uy * R[7]));
        wv[3 * l + 2] = k * (ru * (R[2] - ux * R[8]) + rv * (R[5] - uy * R[8]));
      } else { wv[3 * l] = R[0] * ru + R[3] * rv; wv[3 * l + 1] = R[1] * ru + R[4] * rv; wv[3 * l + 2] = R[2] * ru + R[5] * rv; }
    }
    const s = f / (zs / L) / faceScale;   // weak-perspective scale, face units (for the step size)
    const g = new Float64Array(P);
    const n = L * 3, gs = EXACT_GRAD ? 1 : s;
    for (let p = 0; p < P; p++) {
      let acc = 0; const o = p * n;
      for (let i = 0; i < n; i++) acc += B[o + i] * wv[i];
      g[p] = gs * acc;
    }
    // H = s^2 * sum_l B_l^T (I - r r^T) B_l, from precomputed M_ij blocks
    const r0 = R[6], r1 = R[7], r2 = R[8], s2 = s * s, PP = Pfull * Pfull;
    const c00 = s2 * (1 - r0 * r0), c11 = s2 * (1 - r1 * r1), c22 = s2 * (1 - r2 * r2);
    const c01 = -s2 * r0 * r1, c02 = -s2 * r0 * r2, c12 = -s2 * r1 * r2;
    const A = new Float64Array(P * P);
    for (let p = 0; p < P; p++) {
      const rp = p * Pfull;
      for (let q = p; q < P; q++) {
        const pq = rp + q, qp = q * Pfull + p;
        const v = c00 * M[pq] + c11 * M[PP + pq] + c22 * M[2 * PP + pq]
          + c01 * (M[3 * PP + pq] + M[3 * PP + qp]) + c02 * (M[4 * PP + pq] + M[4 * PP + qp])
          + c12 * (M[5 * PP + pq] + M[5 * PP + qp]);
        A[p * P + q] = v; A[q * P + p] = v;
      }
    }
    for (let p = 0; p < P; p++) {
      const isE = p < NE, reg = isE ? EXPR_REG : ID_REG, cur = isE ? this.beta[p] : this.alpha[p - NE];
      A[p * P + p] += reg + DAMP;
      g[p] -= reg * cur;
    }
    const d = cg(A, g, P, CG_ITERS);
    for (let p = 0; p < P; p++) {
      const dv = Math.max(-1.5, Math.min(1.5, d[p]));
      if (p < NE) this.beta[p] = Math.max(-COEF_MAX, Math.min(COEF_MAX, this.beta[p] + dv));
      else this.alpha[p - NE] = Math.max(-COEF_MAX, Math.min(COEF_MAX, this.alpha[p - NE] + dv));
    }
  },
  // current shape at the mouth-collision vertices (lip/cheek points + hull vertices)
  mouthPoints() {
    const M = H.mouth, {nS, NX, NP, Ts, Bs} = M, X = M.X, n = nS * 3;
    X.set(Ts);
    for (let p = 0; p < NP; p++) {
      const c = p < H.NE ? this.beta[p] : p < NX ? this.tongue[p - H.NE] : this.alpha[p - NX];
      if (!c) continue;
      const o = p * n;
      for (let i = 0; i < n; i++) X[i] += c * Bs[o + i];
    }
    return X;
  },
  // lip/cheek points inside a hull: [{q, u, n, e}] with e = how far inside the 2 mm margin
  collisions(X, which) {
    const M = H.mouth, out = [];
    for (const h of M.hulls) {
      if (!which(h.name)) continue;
      const nT = h.tris.length, nrm = new Float64Array(nT * 3), off = new Float64Array(nT), sup = new Int32Array(nT);
      let cx = 0, cy = 0, cz = 0;
      for (const v of h.verts) { cx += X[3 * v]; cy += X[3 * v + 1]; cz += X[3 * v + 2]; }
      cx /= h.verts.length; cy /= h.verts.length; cz /= h.verts.length;
      for (let t = 0; t < nT; t++) {
        const [a, b, c] = h.tris[t];
        const e1 = [X[3 * b] - X[3 * a], X[3 * b + 1] - X[3 * a + 1], X[3 * b + 2] - X[3 * a + 2]];
        const e2 = [X[3 * c] - X[3 * a], X[3 * c + 1] - X[3 * a + 1], X[3 * c + 2] - X[3 * a + 2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
        const l = Math.hypot(nx, ny, nz); if (l < 1e-12) { off[t] = 1e9; continue; }
        nx /= l; ny /= l; nz /= l;
        if (nx * (X[3 * a] - cx) + ny * (X[3 * a + 1] - cy) + nz * (X[3 * a + 2] - cz) < 0) { nx = -nx; ny = -ny; nz = -nz; }
        let best = -Infinity, bu = h.verts[0];
        for (const v of h.verts) { const d = nx * X[3 * v] + ny * X[3 * v + 1] + nz * X[3 * v + 2]; if (d > best) { best = d; bu = v; } }
        nrm[3 * t] = nx; nrm[3 * t + 1] = ny; nrm[3 * t + 2] = nz; off[t] = best; sup[t] = bu;
      }
      for (const q of M.query) {
        let d = -Infinity, bt = 0;
        for (let t = 0; t < nT; t++) {
          if (off[t] > 1e8) continue;
          const s = nrm[3 * t] * X[3 * q] + nrm[3 * t + 1] * X[3 * q + 1] + nrm[3 * t + 2] * X[3 * q + 2] - off[t];
          if (s > d) { d = s; bt = t; }
          if (d >= COLLIDE_PAD) break;                 // clearly outside: stop early
        }
        if (d < COLLIDE_PAD) out.push({q, u: sup[bt], n: [nrm[3 * bt], nrm[3 * bt + 1], nrm[3 * bt + 2]], e: COLLIDE_PAD - d, hull: h.name});
      }
    }
    return out;
  },
  // d(distance)/d(component p) for a collision: n . (dq/dp - du/dp)
  collisionGrad(col, p) {
    const M = H.mouth, o = p * M.nS * 3, Bs = M.Bs, n = col.n;
    return n[0] * (Bs[o + 3 * col.q] - Bs[o + 3 * col.u]) + n[1] * (Bs[o + 3 * col.q + 1] - Bs[o + 3 * col.u + 1]) + n[2] * (Bs[o + 3 * col.q + 2] - Bs[o + 3 * col.u + 2]);
  },
  // Sticky lips, as GNM's fitter: for each column of one lip, the row nearest
  // the other lip, and its distance to the other lip's surface (along that
  // surface's normal). Gaps between 0 and STICKY_GAP are pulled shut.
  stickyPairs(X) {
    const st = H.mouth.sticky, out = [];
    // only when the landmarks say the lips are shut (or nearly): never close a mouth that's open
    const ssg = (a, b, x) => { const v = Math.max(0, Math.min(1, (x - a) / (b - a))); return v * v * (3 - 2 * v); };
    const gate = 1 - ssg(0.004, 0.01, this.lipGap ?? 0);
    if (!st || gate <= 0) return out;
    const nrmAt = (G, h, w) => {        // surface normal of a lip grid from its neighbours
      const R = G.length, W = G[0].length, v = (a, b) => G[Math.max(0, Math.min(R - 1, a))][Math.max(0, Math.min(W - 1, b))];
      const a0 = v(h - 1, w), a1 = v(h + 1, w), b0 = v(h, w - 1), b1 = v(h, w + 1);
      const tx = [X[3 * a1] - X[3 * a0], X[3 * a1 + 1] - X[3 * a0 + 1], X[3 * a1 + 2] - X[3 * a0 + 2]];
      const ty = [X[3 * b1] - X[3 * b0], X[3 * b1 + 1] - X[3 * b0 + 1], X[3 * b1 + 2] - X[3 * b0 + 2]];
      let n = [tx[1] * ty[2] - tx[2] * ty[1], tx[2] * ty[0] - tx[0] * ty[2], tx[0] * ty[1] - tx[1] * ty[0]];
      const ref = st.nrm.get(G[h][w]), l = Math.hypot(...n);
      if (l < 1e-12) return ref;
      const sg = (n[0] * ref[0] + n[1] * ref[1] + n[2] * ref[2]) < 0 ? -1 / l : 1 / l;
      return [n[0] * sg, n[1] * sg, n[2] * sg];
    };
    for (const [A, Bg] of [[st.up, st.lo], [st.lo, st.up]]) {
      const W = A[0].length;
      for (let w = 0; w < W; w++) {
        let best = Infinity, p = 0, bh = 0, bw = 0;
        for (let h = 0; h < A.length; h++) {
          const v = A[h][w], x = X[3 * v], y = X[3 * v + 1], z = X[3 * v + 2];
          for (let i = 0; i < Bg.length; i++) for (let j = 0; j < Bg[i].length; j++) {
            const u = Bg[i][j], d = (x - X[3 * u]) ** 2 + (y - X[3 * u + 1]) ** 2 + (z - X[3 * u + 2]) ** 2;
            if (d < best) { best = d; p = v; bh = i; bw = j; }
          }
        }
        const u = Bg[bh][bw], n = nrmAt(Bg, bh, bw);
        const d = n[0] * (X[3 * p] - X[3 * u]) + n[1] * (X[3 * p + 1] - X[3 * u + 1]) + n[2] * (X[3 * p + 2] - X[3 * u + 2]);
        if (d > 0 && d < STICKY_GAP) out.push({q: p, u, n, e: -d, w: gate * (1 - Math.max(0, (d / STICKY_GAP - 0.5) * 2) ** 2)});
      }
    }
    return out;
  },
  // Teeth through the lips, and lips that should stick together: nudge the
  // lower-face expression just enough, while keeping the landmark fit (its
  // local stiffness, H.mouth.AL).
  solveMouth(faceScale, obs) {
    const M = H.mouth;
    this.mouthHits = 0; this.stickyHits = 0;
    if (!M || !M.NM) return;
    const useCol = this.collide, useSticky = this.sticky && M.sticky && STICKY_W > 0;
    const useLm = obs && MOUTH_W > 0 && M.lm && M.lm.length;
    if (!useCol && !useSticky && !useLm) return;
    const {f, cx, cy} = this.K, R = this.R, t = this.t, NM = M.NM;
    const s = f / Math.max(t[2], 1e-3) / faceScale;    // metres -> face units
    const J = new Float64Array(NM), ju = new Float64Array(NM), jv = new Float64Array(NM);
    for (let it = 0; it < 3; it++) {
      const X = this.mouthPoints();
      const cols = useCol ? this.collisions(X, (n) => !n.startsWith('tongue')) : [];
      const sticks = useSticky ? this.stickyPairs(X) : [];
      if (it === 0) { this.mouthHits = cols.length; this.stickyHits = sticks.length; }
      if (!cols.length && !sticks.length && !useLm) return;
      const A = new Float64Array(NM * NM), g = new Float64Array(NM), wc = (COLLIDE_W * s) ** 2, ws = (STICKY_W * s) ** 2;
      for (let i = 0; i < NM * NM; i++) A[i] = s * s * M.AL[i];
      for (let a = 0; a < NM; a++) A[a * NM + a] += EXPR_REG + DAMP;
      if (useLm) {   // mouth landmarks again, MOUTH_W times more (weak perspective, as solveShape)
        const P = this.points(), n3 = H.L * 3, B = H.B, AM = M.AM;
        const r0 = R[6], r1 = R[7], r2 = R[8], w2 = MOUTH_W * s * s;
        const c = [w2 * (1 - r0 * r0), w2 * (1 - r1 * r1), w2 * (1 - r2 * r2), -w2 * r0 * r1, -w2 * r0 * r2, -w2 * r1 * r2];
        for (let i = 0; i < NM * NM; i++) A[i] += c[0] * AM[0][i] + c[1] * AM[1][i] + c[2] * AM[2][i] + c[3] * AM[3][i] + c[4] * AM[4][i] + c[5] * AM[5][i];
        for (const l of M.lm) {
          const p0 = P[3 * l], p1 = P[3 * l + 1], p2 = P[3 * l + 2];
          const xc = R[0] * p0 + R[1] * p1 + R[2] * p2 + t[0], yc = R[3] * p0 + R[4] * p1 + R[5] * p2 + t[1];
          const z = Math.max(R[6] * p0 + R[7] * p1 + R[8] * p2 + t[2], 1e-6);
          const ru = (obs[2 * l] - (f * xc / z + cx)) / faceScale, rv = (obs[2 * l + 1] - (f * yc / z + cy)) / faceScale;
          const w0 = R[0] * ru + R[3] * rv, w1 = R[1] * ru + R[4] * rv, wz = R[2] * ru + R[5] * rv, k = MOUTH_W * s;
          for (let a = 0; a < NM; a++) { const o = (LIP0 + a) * n3 + 3 * l; g[a] += k * (B[o] * w0 + B[o + 1] * w1 + B[o + 2] * wz); }
        }
      }
      for (const c of cols.concat(sticks)) {
        const wt = c.w === undefined ? wc : ws * c.w;
        for (let a = 0; a < NM; a++) J[a] = this.collisionGrad(c, LIP0 + a);
        for (let a = 0; a < NM; a++) { if (!J[a]) continue; g[a] += wt * J[a] * c.e; for (let b = a; b < NM; b++) A[a * NM + b] += wt * J[a] * J[b]; }
      }
      for (let a = 0; a < NM; a++) for (let b = 0; b < a; b++) A[a * NM + b] = A[b * NM + a];
      const d = solveDense(A, g, NM);
      if (!d) return;
      for (let a = 0; a < NM; a++) this.beta[LIP0 + a] = Math.max(-4, Math.min(4, this.beta[LIP0 + a] + Math.max(-1, Math.min(1, d[a]))));
      if (!cols.length && !sticks.length && it >= 1) return;   // landmarks only: two passes are enough
    }
  },
  // all fitted expression coefficients: the first NE, then the tongue
  full() { const e = new Float64Array(H.NE + H.NTG); e.set(this.beta); e.set(this.tongue, H.NE); return e; },
  // Tongue components, Gauss-Newton on the tongue landmarks (perspective),
  // weighted by the model's confidence (inverse variance, as GNM's fitter does)
  solveTongue(obs, sig, faceScale) {
    const {NTG, tgL, Bt} = H, n = tgL.length;
    if (!NTG || !n) return;
    const {f, cx, cy} = this.K, R = this.R, t = this.t, X = this.points();
    const sorted = Array.from(sig).sort((a, b) => a - b), sref = sorted[sorted.length >> 1] || 1e-3;
    // The tongue only comes out when the landmarks say so clearly: the lips are
    // apart AND the tongue tip reaches past the lower lip (down the face). Seen
    // from the front a tongue behind the teeth and one that's out look alike,
    // so without this the fit tends to push a hidden tongue out.
    let open = 1;
    if (H.lipU.length && H.lipL.length && H.tgTip.length) {
      const mean = (ids) => ids.reduce((a, l) => [a[0] + obs[2 * l] / ids.length, a[1] + obs[2 * l + 1] / ids.length], [0, 0]);
      const u = mean(H.lipU), lo = mean(H.lipL), tip = mean(H.tgTip);
      const gap = Math.hypot(lo[0] - u[0], lo[1] - u[1]) / faceScale;
      const dx = -R[1], dy = -R[4], dn = Math.hypot(dx, dy) || 1;      // the face's "down" in the image
      const past = ((tip[0] - lo[0]) * dx + (tip[1] - lo[1]) * dy) / dn / faceScale;
      const ss = (a, b, x) => { const v = Math.max(0, Math.min(1, (x - a) / (b - a))); return v * v * (3 - 2 * v); };
      // a tongue out over the lower lip keeps the lips only a little apart: the tip decides
      // Google's landmark model is much less sure of the tongue tip when the tongue is out
      // (hidden ~0.7 x the median uncertainty, out 1.5-5x), also when it points at the camera
      const tipSig = H.tgTip.reduce((a, l) => a + sig[l], 0) / H.tgTip.length / sref;
      open = ss(TG_GAP0, TG_GAP0 * 3, gap) * Math.max(ss(TG_PAST0, TG_PAST1, past), ss(TG_SIG0, TG_SIG1, tipSig));
      this.tongueSig = tipSig;
      this.mouthOpen = open; this.tonguePast = past; this.lipGap = gap;
    }
    const regScale = 1 + 400 * (1 - open);
    for (let it = 0; it < 2; it++) {
      const A = new Float64Array(NTG * NTG), g = new Float64Array(NTG);
      for (let j = 0; j < n; j++) {
        const l = tgL[j];
        let p0 = X[3 * l], p1 = X[3 * l + 1], p2 = X[3 * l + 2];
        for (let k = 0; k < NTG; k++) { const c = this.tongue[k]; if (c) { const o = (k * n + j) * 3; p0 += c * Bt[o]; p1 += c * Bt[o + 1]; p2 += c * Bt[o + 2]; } }
        const xc = R[0] * p0 + R[1] * p1 + R[2] * p2 + t[0], yc = R[3] * p0 + R[4] * p1 + R[5] * p2 + t[1];
        const z = Math.max(R[6] * p0 + R[7] * p1 + R[8] * p2 + t[2], 1e-6);
        const ru = (obs[2 * l] - (f * xc / z + cx)) / faceScale, rv = (obs[2 * l + 1] - (f * yc / z + cy)) / faceScale;
        const w0 = Math.max(0.05, Math.min(2, (sref / Math.max(sig[l], 1e-6)) ** 2)), w = w0 + (1 - w0) * open * (w0 < 1);   // an out tongue's points count fully
        const ju = new Float64Array(NTG), jv = new Float64Array(NTG);
        for (let k = 0; k < NTG; k++) {
          const o = (k * n + j) * 3, b0 = Bt[o], b1 = Bt[o + 1], b2 = Bt[o + 2];
          const dx = R[0] * b0 + R[1] * b1 + R[2] * b2, dy = R[3] * b0 + R[4] * b1 + R[5] * b2, dz = R[6] * b0 + R[7] * b1 + R[8] * b2;
          ju[k] = (f / z * dx - f * xc / (z * z) * dz) / faceScale; jv[k] = (f / z * dy - f * yc / (z * z) * dz) / faceScale;
        }
        for (let a = 0; a < NTG; a++) {
          g[a] += w * (ju[a] * ru + jv[a] * rv);
          for (let b = a; b < NTG; b++) A[a * NTG + b] += w * (ju[a] * ju[b] + jv[a] * jv[b]);
        }
      }
      if (H.mouth && this.collide) {   // lips/cheeks must stay outside the tongue: push the tongue back
        const s = f / Math.max(t[2], 1e-3) / faceScale, wc = (COLLIDE_W * s) ** 2;
        const cols = this.collisions(this.mouthPoints(), (n) => n.startsWith('tongue'));
        this.tongueHits = cols.length;
        const J = new Float64Array(NTG);
        for (const c of cols) {
          for (let k = 0; k < NTG; k++) J[k] = this.collisionGrad(c, H.NE + k);
          for (let a = 0; a < NTG; a++) { g[a] += wc * J[a] * c.e; for (let b = a; b < NTG; b++) A[a * NTG + b] += wc * J[a] * J[b]; }
        }
      }
      for (let a = 0; a < NTG; a++) {
        for (let b = 0; b < a; b++) A[a * NTG + b] = A[b * NTG + a];
        const reg = TONGUE_REG * (1 + a) * regScale;   // finer tongue components get a stronger prior
        A[a * NTG + a] += reg + DAMP; g[a] -= reg * this.tongue[a];
      }
      const d = solveDense(A, g, NTG);
      if (!d) return;
      for (let k = 0; k < NTG; k++) this.tongue[k] = Math.max(-3, Math.min(3, this.tongue[k] + Math.max(-1.5, Math.min(1.5, d[k]))));
    }
  },
  step(obs, doExpr, sig) {
    const [x0, y0, x1, y1] = bbox(obs);
    const faceScale = Math.max(Math.hypot(x1 - x0, y1 - y0), 1);
    let iters = 3;
    if (!this.R) { this.initPose(obs); iters = 15; }
    if (!this.solvePose(obs, this.points(), iters, faceScale)) { this.reset(); return false; }
    if (doExpr) {
      const calibrating = this.calib < CALIB_FRAMES;
      if (sig && LM_CONF) {   // inverse-variance weights, normalised to the median landmark
        const srt = Array.from(sig).sort((a, b) => a - b), sm = srt[srt.length >> 1];
        this.lmW = this.lmW || new Float64Array(sig.length);
        for (let l = 0; l < sig.length; l++) this.lmW[l] = Math.max(0.1, Math.min(2, (sm / Math.max(sig[l], 1e-9)) ** 2));
      }
      this.solveShape(obs, faceScale, calibrating);   // quick per-frame shape while learning; keyframes correct it
      for (let r = 1; r < GN_ROUNDS; r++) {             // more pose + expression rounds: follows fast changes
        if (!this.solvePose(obs, this.points(), 1, faceScale)) break;
        this.solveShape(obs, faceScale, false);
      }
      if (sig) this.solveTongue(obs, sig, faceScale);
      this.solveMouth(faceScale, obs);
      if (ID_JOINT) {
        this.nFrames++;
        if (calibrating ? this.nFrames % ID_KEY_EVERY === 0 : this.nFrames % ID_KEY_EVERY_LATER === 0) this.addKey(obs, faceScale);
        if (calibrating) {
          this.calib++;
          if (this.calib % 2 === 0) manip.updateIdentity();
          if (this.calib === CALIB_FRAMES) { this.refineIdentity(ID_CALIB_ITERS); manip.updateIdentity(); this.solveShape(obs, faceScale, false); }
        } else if (this.nFrames % ID_REFINE_EVERY === 0) {   // keep refining in small steps: a few keyframes refitted, then the shape
          this.refineIdentity(1, ID_REFINE_KEYS); manip.updateIdentity();
        }
      } else if (calibrating) {
        this.calib++;
        if (this.calib % 2 === 0 || this.calib === CALIB_FRAMES) manip.updateIdentity();
      }
      this.solvePose(obs, this.points(), 2, faceScale);
    }
    return true;
  },
  rms(obs) {
    const {f, cx, cy} = this.K, R = this.R, t = this.t, X = this.points();
    let s = 0;
    for (let l = 0; l < 729; l++) {
      const p = mat3vec(R, [X[3 * l], X[3 * l + 1], X[3 * l + 2]]);
      const z = p[2] + t[2];
      const du = obs[2 * l] - (f * (p[0] + t[0]) / z + cx), dv = obs[2 * l + 1] - (f * (p[1] + t[1]) / z + cy);
      s += du * du + dv * dv;
    }
    return Math.sqrt(s / 729);
  },
};

// small linear algebra helpers
function mat3vec(R, v) { return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]]; }
function matmul3(a, b) {
  const o = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return o;
}
function rodrigues(w) {
  const th = Math.hypot(w[0], w[1], w[2]);
  if (th < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const k = [w[0] / th, w[1] / th, w[2] / th], s = Math.sin(th), c = 1 - Math.cos(th);
  const K = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0];
  const K2 = matmul3(K, K);
  return [0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => (i % 4 === 0 ? 1 : 0) + s * K[i] + c * K2[i]);
}
function solveDense(A, b, n) {
  const M = Float64Array.from(A), x = Float64Array.from(b);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r * n + i]) > Math.abs(M[piv * n + i])) piv = r;
    if (Math.abs(M[piv * n + i]) < 1e-15) return null;
    if (piv !== i) {
      for (let c = 0; c < n; c++) { const tmp = M[i * n + c]; M[i * n + c] = M[piv * n + c]; M[piv * n + c] = tmp; }
      const tmp = x[i]; x[i] = x[piv]; x[piv] = tmp;
    }
    for (let r = i + 1; r < n; r++) {
      const fct = M[r * n + i] / M[i * n + i];
      if (!fct) continue;
      for (let c = i; c < n; c++) M[r * n + c] -= fct * M[i * n + c];
      x[r] -= fct * x[i];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let c = i + 1; c < n; c++) s -= M[i * n + c] * x[c];
    x[i] = s / M[i * n + i];
  }
  return x;
}
function cg(A, b, n, iters) {   // Jacobi-preconditioned conjugate gradient
  const x = new Float64Array(n), r = Float64Array.from(b), z = new Float64Array(n), p = new Float64Array(n), Ap = new Float64Array(n);
  const dinv = new Float64Array(n);
  for (let i = 0; i < n; i++) dinv[i] = 1 / A[i * n + i];
  for (let i = 0; i < n; i++) { z[i] = r[i] * dinv[i]; p[i] = z[i]; }
  let rz = 0; for (let i = 0; i < n; i++) rz += r[i] * z[i];
  const tol = 1e-10 * Math.max(rz, 1e-30);
  for (let k = 0; k < iters; k++) {
    for (let i = 0; i < n; i++) { let s = 0; const o = i * n; for (let j = 0; j < n; j++) s += A[o + j] * p[j]; Ap[i] = s; }
    let pAp = 0; for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
    if (!(pAp > 0)) break;
    const al = rz / pAp;
    for (let i = 0; i < n; i++) { x[i] += al * p[i]; r[i] -= al * Ap[i]; }
    let rz2 = 0; for (let i = 0; i < n; i++) { z[i] = r[i] * dinv[i]; rz2 += r[i] * z[i]; }
    if (rz2 < tol) break;
    const be = rz2 / rz; rz = rz2;
    for (let i = 0; i < n; i++) p[i] = z[i] + be * p[i];
  }
  return x;
}
function eulerDeg(R) {
  // flip camera axes (x right, y down, z fwd) to (x right, y up, z back)
  const r = [R[0], R[1], R[2], -R[3], -R[4], -R[5], -R[6], -R[7], -R[8]];
  const sy = Math.hypot(r[0], r[3]);
  return {yaw: (Math.atan2(-r[6], sy) * 180) / Math.PI, pitch: (Math.atan2(r[7], r[8]) * 180) / Math.PI,
          roll: (Math.atan2(r[3], r[0]) * 180) / Math.PI};
}

// Rotation <-> unit quaternion [w, x, y, z]. Smoothing rotations as axis-angle
// breaks for a face looking at the camera (a ~180 deg rotation): the vector
// flips sign between frames and averaging it spins the head around.
function rotToQuat(R) {
  const t = R[0] + R[4] + R[8];
  let w, x, y, z;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (R[7] - R[5]) / s; y = (R[2] - R[6]) / s; z = (R[3] - R[1]) / s; }
  else if (R[0] > R[4] && R[0] > R[8]) { const s = Math.sqrt(1 + R[0] - R[4] - R[8]) * 2; w = (R[7] - R[5]) / s; x = s / 4; y = (R[1] + R[3]) / s; z = (R[2] + R[6]) / s; }
  else if (R[4] > R[8]) { const s = Math.sqrt(1 + R[4] - R[0] - R[8]) * 2; w = (R[2] - R[6]) / s; x = (R[1] + R[3]) / s; y = s / 4; z = (R[5] + R[7]) / s; }
  else { const s = Math.sqrt(1 + R[8] - R[0] - R[4]) * 2; w = (R[3] - R[1]) / s; x = (R[2] + R[6]) / s; y = (R[5] + R[7]) / s; z = s / 4; }
  return [w, x, y, z];
}
function quatToRot([w, x, y, z]) {
  const n = Math.hypot(w, x, y, z) || 1; w /= n; x /= n; y /= n; z /= n;
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
          2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}
function quatToVec([w, x, y, z]) {   // stable axis-angle (for sending)
  const s = Math.hypot(x, y, z);
  if (s < 1e-12) return [0, 0, 0];
  const a = 2 * Math.atan2(s, w);
  return [x / s * a, y / s * a, z / s * a];
}
class RotSmoother {
  constructor(minCutoff, beta) { this.f = new OneEuro(minCutoff, beta); this.prev = null; }
  reset() { this.f.reset(); this.prev = null; }
  filter(R, dt) {
    let q = rotToQuat(R);
    if (this.prev && q[0] * this.prev[0] + q[1] * this.prev[1] + q[2] * this.prev[2] + q[3] * this.prev[3] < 0) q = q.map((v) => -v);
    const out = Array.from(this.f.filter(q, dt));
    const n = Math.hypot(...out); this.prev = out.map((v) => v / n);
    return quatToRot(this.prev);
  }
}

class OneEuro {   // smooth when still, responsive when moving
  constructor(minCutoff, beta) { this.mc = minCutoff; this.beta = beta; this.x = null; }
  reset() { this.x = null; }
  static a(cut, dt) { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); }
  filter(x, dt) {
    if (!this.x) { this.x = Float64Array.from(x); this.dx = new Float64Array(x.length); return this.x; }
    dt = Math.max(dt, 1e-3);
    const ad = OneEuro.a(1, dt);
    for (let i = 0; i < x.length; i++) {
      const dx = (x[i] - this.x[i]) / dt;
      this.dx[i] = ad * dx + (1 - ad) * this.dx[i];
      const a = OneEuro.a(this.mc + this.beta * Math.abs(this.dx[i]), dt);
      this.x[i] = a * x[i] + (1 - a) * this.x[i];
    }
    return this.x;
  }
}

// --------------------------------------------------------------------------
// WebGL2 renderer: GPU blendshapes from an RGBA8_SNORM basis texture
// --------------------------------------------------------------------------
const VS = `#version 300 es
precision highp float; precision highp int;
in vec3 aBase;
in vec4 aSkin;                   // skinning weights: neck, head, left eye, right eye
in float aCol;                   // material: 0 skin, 1 eye white, 2 iris, 3 pupil, 4 teeth, 5 gums, 6 tongue, 7 inside of the mouth
uniform mat4 uJ[4];              // joint transforms (model space)
uniform highp sampler2D uBasis;  // RGBA8_SNORM, texel (k*V + v)
uniform highp sampler2D uCoef;   // R32F, coef[k] (already * scale * 127)
uniform int uNumExpr, uV;
uniform mat3 uR; uniform vec3 uT; uniform mat4 uProj;
out vec3 vPos; out vec3 vBase;   // material colour, blended across triangles (no sawtooth at part edges)
uniform vec3 uColor;
void main() {
  float vCol = aCol;
  vBase = vCol > 6.5 ? vec3(0.42, 0.16, 0.18) : vCol > 5.5 ? vec3(0.86, 0.45, 0.47) : vCol > 4.5 ? vec3(0.90, 0.56, 0.58)
    : vCol > 3.5 ? vec3(0.97, 0.95, 0.88) : vCol > 2.5 ? vec3(0.04, 0.05, 0.07) : vCol > 1.5 ? vec3(0.22, 0.33, 0.48)
    : vCol > 0.5 ? vec3(0.93, 0.95, 0.98) : uColor;
  vec3 p = aBase;
  int v = gl_VertexID;
  for (int k = 0; k < uNumExpr; k++) {
    float c = texelFetch(uCoef, ivec2(k, 0), 0).r;
    if (c == 0.0) continue;
    int i = k * uV + v;
    p += c * texelFetch(uBasis, ivec2(i & 4095, i >> 12), 0).xyz;
  }
  vec4 ph = vec4(p, 1.0);
  p = aSkin.x * (uJ[0] * ph).xyz + aSkin.y * (uJ[1] * ph).xyz + aSkin.z * (uJ[2] * ph).xyz + aSkin.w * (uJ[3] * ph).xyz;
  vec3 q = uR * p + uT;
  vPos = q;
  gl_Position = uProj * vec4(q, 1.0);
}`;
const FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vBase;
uniform vec3 uColor; uniform float uAlpha;
out vec4 o;
void main() {
  vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
  vec3 toCam = normalize(-vPos);
  if (dot(n, toCam) < 0.0) n = -n;
  vec3 L = normalize(vec3(0.45, -0.6, -0.9));
  vec3 L2 = normalize(vec3(-0.6, -0.1, -0.8));          // soft fill from the other side
  float d = max(dot(n, L), 0.0), d2 = max(dot(n, L2), 0.0);
  float rim = pow(1.0 - max(dot(n, toCam), 0.0), 2.5);
  float spec = pow(max(dot(reflect(-L, n), toCam), 0.0), 24.0);
  vec3 base = vBase;
  vec3 c = base * (0.20 + 0.72 * d + 0.22 * d2) + 0.10 * spec + 0.28 * rim * vec3(0.88, 0.95, 1.0);
  o = vec4(c * uAlpha, uAlpha);
}`;

const renderer = {
  init(canvas) {
    const gl = canvas.getContext('webgl2', {premultipliedAlpha: true, alpha: true, antialias: true, preserveDrawingBuffer: true});
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const pr = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(pr, 0, 'aBase'); gl.bindAttribLocation(pr, 1, 'aSkin'); gl.bindAttribLocation(pr, 2, 'aCol'); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
    this.pr = pr;
    this.u = {};
    for (const n of ['uBasis', 'uCoef', 'uNumExpr', 'uV', 'uR', 'uT', 'uProj', 'uColor', 'uAlpha', 'uJ']) this.u[n] = gl.getUniformLocation(pr, n);
    const {V} = H, NE = H.NEr;
    // basis texture
    const texels = NE * V, rows = Math.ceil(texels / 4096);
    const data = new Int8Array(4096 * rows * 4);
    const q = H.exprQ;
    for (let i = 0; i < texels; i++) { data[i * 4] = q[i * 3]; data[i * 4 + 1] = q[i * 3 + 1]; data[i * 4 + 2] = q[i * 3 + 2]; }
    this.basisTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.basisTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8_SNORM, 4096, rows, 0, gl.RGBA, gl.BYTE, data);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    this.coefTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.coefTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, NE, 1, 0, gl.RED, gl.FLOAT, new Float32Array(NE));
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    this.coef = new Float32Array(NE);
    // geometry
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    this.baseBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.baseBuf);
    gl.bufferData(gl.ARRAY_BUFFER, H.T, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.skinBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.skinBuf);
    gl.bufferData(gl.ARRAY_BUFFER, H.skin, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    this.colBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, H.col, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, false, 0, 0);
    this.joints = new Float32Array(64);
    for (let j = 0; j < 4; j++) this.joints[j * 16] = this.joints[j * 16 + 5] = this.joints[j * 16 + 10] = this.joints[j * 16 + 15] = 1;
    this.ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, H.tris, gl.STATIC_DRAW);
    this.nIdx = H.tris.length;
    this.base = new Float32Array(H.T);
  },
  setIdentity(alpha) {   // alpha: rendered identity coefficients (length NIr)
    const {V, idQ, T} = H, NI = H.NIr, si = H.siR, b = this.base, n = V * 3;
    b.set(T);
    for (let k = 0; k < NI; k++) {
      const c = alpha[k] * si[k];
      if (c === 0) continue;
      const o = k * n;
      for (let i = 0; i < n; i++) b[i] += c * idQ[o + i];
    }
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.baseBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b);
  },
  setExpression(beta) {
    for (let k = 0; k < H.NEr; k++) this.coef[k] = beta && k < beta.length ? beta[k] * H.seR[k] * 127 : 0;
    const gl = this.gl; gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.coefTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, H.NEr, 1, gl.RED, gl.FLOAT, this.coef);
  },
  setJoints(mats) { this.joints.set(mats);
  },
  resize() {
    const c = this.gl.canvas, dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return dpr;
  },
  clear() {
    const gl = this.gl; gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  },
  // view: {x, y, w, h} in canvas pixels (top-left origin); cam: {f, cx, cy, W, H}
  draw(view, cam, R, t, mirror, color, alpha) {
    const gl = this.gl, c = gl.canvas;
    gl.viewport(view.x, c.height - view.y - view.h, view.w, view.h);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.pr); gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.basisTex);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.coefTex);
    gl.uniform1i(this.u.uBasis, 0); gl.uniform1i(this.u.uCoef, 1);
    gl.uniform1i(this.u.uNumExpr, H.NEr); gl.uniform1i(this.u.uV, H.V);
    gl.uniformMatrix4fv(this.u.uJ, false, this.joints);
    // OpenCV-style R (row-major) -> GLSL column-major mat3
    gl.uniformMatrix3fv(this.u.uR, false, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
    gl.uniform3fv(this.u.uT, t);
    const n = 0.05, fa = 50, sx = mirror ? -1 : 1;
    const a = (fa + n) / (fa - n), b = (-2 * fa * n) / (fa - n);
    // column-major projection from pinhole intrinsics (y down -> clip y up)
    const P = [
      sx * 2 * cam.f / cam.W, 0, 0, 0,
      0, -2 * cam.f / cam.H, 0, 0,
      sx * (2 * cam.cx / cam.W - 1), -(2 * cam.cy / cam.H - 1), a, 1,
      0, 0, b, 0];
    gl.uniformMatrix4fv(this.u.uProj, false, P);
    gl.uniform3fv(this.u.uColor, color); gl.uniform1f(this.u.uAlpha, alpha);
    if (alpha < 1) {
      // depth-only pre-pass so a see-through mesh shows just its front surface
      gl.colorMask(false, false, false, false);
      gl.drawElements(gl.TRIANGLES, this.nIdx, gl.UNSIGNED_SHORT, 0);
      gl.colorMask(true, true, true, true);
      gl.depthFunc(gl.LEQUAL);
    }
    gl.drawElements(gl.TRIANGLES, this.nIdx, gl.UNSIGNED_SHORT, 0);
  },
};


// --------------------------------------------------------------------------
// Manipulation panel: take over, or add to, the tracked face
// --------------------------------------------------------------------------
// Expression sliders are named OpenXR blendshapes. They're turned into GNM
// expression coefficients with GNM's OpenXR->PCA matrix (for the 3D head) and
// added to the outgoing blendshapes as-is (for Send to apps).
const PANEL = {
  identity: [
    {group: 'Head shape', items: [0, 1, 2, 3, 4].map((k) => ({id: `id${k}`, label: `Head PC ${k + 1}`, comp: k, min: -3, max: 3}))},
    {group: 'Teeth', items: [0, 1, 2].map((k) => ({id: `teeth${k}`, label: `Teeth PC ${k + 1}`, comp: 173 + k, min: -3, max: 3}))},
    {group: 'Eyeballs', items: [0, 1].map((k) => ({id: `eyes${k}`, label: `Eyeball PC ${k + 1}`, comp: 170 + k, min: -3, max: 3}))},
  ],
  expression: [
    {group: 'Eyes', items: [
      {id: 'blinkL', label: 'Blink left', bs: ['eyes_closed_l']},
      {id: 'blinkR', label: 'Blink right', bs: ['eyes_closed_r']},
      {id: 'wide', label: 'Wide eyes', bs: ['upper_lid_raiser_l', 'upper_lid_raiser_r']},
      {id: 'squint', label: 'Squint', bs: ['lid_tightener_l', 'lid_tightener_r']}]},
    {group: 'Brows', items: [
      {id: 'browIn', label: 'Inner brows up', bs: ['inner_brow_raiser_l', 'inner_brow_raiser_r']},
      {id: 'browOut', label: 'Outer brows up', bs: ['outer_brow_raiser_l', 'outer_brow_raiser_r']},
      {id: 'browDown', label: 'Brows down', bs: ['brow_lowerer_l', 'brow_lowerer_r']}]},
    {group: 'Mouth & jaw', items: [
      {id: 'jaw', label: 'Jaw open', bs: ['jaw_drop']},
      {id: 'jawSide', label: 'Jaw sideways', bs: ['jaw_sideways_left'], neg: ['jaw_sideways_right'], bipolar: true},
      {id: 'smileL', label: 'Smile left', bs: ['lip_corner_puller_l']},
      {id: 'smileR', label: 'Smile right', bs: ['lip_corner_puller_r']},
      {id: 'frown', label: 'Frown', bs: ['lip_corner_depressor_l', 'lip_corner_depressor_r']},
      {id: 'pucker', label: 'Pucker', bs: ['lip_pucker_l', 'lip_pucker_r']},
      {id: 'funnel', label: 'Funnel', bs: ['lip_funneler_lb', 'lip_funneler_lt', 'lip_funneler_rb', 'lip_funneler_rt']},
      {id: 'stretch', label: 'Stretch', bs: ['lip_stretcher_l', 'lip_stretcher_r']},
      {id: 'mouthSide', label: 'Mouth sideways', bs: ['mouth_left'], neg: ['mouth_right'], bipolar: true}]},
    {group: 'Cheeks & nose', items: [
      {id: 'puff', label: 'Cheek puff', bs: ['cheek_puff_l', 'cheek_puff_r']},
      {id: 'cheekUp', label: 'Cheeks up', bs: ['cheek_raiser_l', 'cheek_raiser_r']},
      {id: 'sneer', label: 'Nose wrinkle', bs: ['nose_wrinkler_l', 'nose_wrinkler_r']}]},
    {group: 'Tongue & pupils', items: [
      {id: 'tongue', label: 'Tongue out', bs: ['tongue_out']},
      {id: 'tongueSide', label: 'Tongue sideways', bs: ['tongue_left'], neg: ['tongue_right'], bipolar: true},
      {id: 'pupil', label: 'Pupil size', comp: 382, min: -3, max: 3}]},
  ],
  pose: [
    {group: 'Neck', items: [
      {id: 'neckYaw', label: 'Neck turn', joint: 0, axis: 1}, {id: 'neckPitch', label: 'Neck nod', joint: 0, axis: 0},
      {id: 'neckRoll', label: 'Neck tilt', joint: 0, axis: 2}]},
    {group: 'Head', items: [
      {id: 'headYaw', label: 'Head turn', joint: 1, axis: 1}, {id: 'headPitch', label: 'Head nod', joint: 1, axis: 0},
      {id: 'headRoll', label: 'Head tilt', joint: 1, axis: 2}]},
    {group: 'Eyes (gaze)', items: [
      {id: 'eyeLYaw', label: 'Left eye left/right', joint: 2, axis: 1, max: 35}, {id: 'eyeLPitch', label: 'Left eye up/down', joint: 2, axis: 0, max: 35},
      {id: 'eyeRYaw', label: 'Right eye left/right', joint: 3, axis: 1, max: 35}, {id: 'eyeRPitch', label: 'Right eye up/down', joint: 3, axis: 0, max: 35}]},
  ],
};
for (const tab of Object.keys(PANEL)) for (const g of PANEL[tab]) for (const it of g.items) {
  if (tab === 'expression' && it.min === undefined) { it.min = -1; it.max = 1; }
  if (tab === 'pose') { it.max = it.max || 45; it.min = -it.max; }
}

const manip = {
  values: {},                                       // slider id -> value
  mode: {identity: 'learned', expression: 'track', pose: 'track'},
  gain: 1,                                          // exaggerate the tracked expression
  frozen: null,                                     // {e, R, t} snapshot of the tracked face
  get(id) { return this.values[id] || 0; },
  // Expression added by the sliders: GNM coefficients (for the head) and
  // blendshape offsets (for sending)
  sliderExpr() {
    const out = new Float64Array(H.NEr), bs = {};
    for (const g of PANEL.expression) for (const it of g.items) {
      const v = this.get(it.id);
      if (!v) continue;
      if (it.comp !== undefined) { out[it.comp] += v; continue; }
      const names = v < 0 && it.neg ? it.neg : it.bs, a = it.bipolar ? Math.abs(v) : v;
      for (const n of names) {
        bs[n] = (bs[n] || 0) + a;
        const i = H.bsNames.indexOf(n), row = i * H.NEr;
        for (let k = 0; k < H.NEr; k++) out[k] += a * H.o2p[row + k];
      }
    }
    return {pca: out, bs};
  },
  // Final expression (length NEr) from the tracked one (length NE or null)
  expression(tracked) {
    const e = new Float64Array(H.NEr), m = this.mode.expression;
    if (tracked && m !== 'override') for (let k = 0; k < tracked.length; k++) e[k] = tracked[k] * this.gain;
    if (m !== 'track') { const {pca} = this.sliderExpr(); for (let k = 0; k < e.length; k++) e[k] += pca[k]; }
    return e;
  },
  identity() {
    const a = new Float64Array(H.NIr), m = this.mode.identity;
    if (m !== 'override') a.set(fit.alpha);
    if (m !== 'learned') for (const g of PANEL.identity) for (const it of g.items) a[it.comp] += this.get(it.id);
    return a;
  },
  updateIdentity() { renderer.setIdentity(this.identity()); this.jointsDirty = true; },
  // Joint rotations (radians, model axes) and the 4 joint transforms
  jointRot() {
    const r = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
    if (this.mode.pose === 'track') return r;
    for (const g of PANEL.pose) for (const it of g.items) r[it.joint][it.axis] += (this.get(it.id) * Math.PI) / 180;
    return r;
  },
  jointMats() {
    const a = this.identity(), JP = H.meta.joint_positions, JB = H.meta.joint_id_basis, par = H.meta.joint_parents;
    const P = JP.map((p, j) => { const q = p.slice(); for (let k = 0; k < a.length; k++) if (a[k]) for (let c = 0; c < 3; c++) q[c] += a[k] * JB[k][j][c]; return q; });
    const rot = this.jointRot(), G = [], out = new Float32Array(64);
    for (let j = 0; j < 4; j++) {
      const Rj = rodrigues(rot[j]), pj = P[j], Rp = mat3vec(Rj, pj);
      const L = [Rj[0], Rj[1], Rj[2], pj[0] - Rp[0], Rj[3], Rj[4], Rj[5], pj[1] - Rp[1], Rj[6], Rj[7], Rj[8], pj[2] - Rp[2], 0, 0, 0, 1];
      G[j] = par[j] < 0 ? L : mat4mul(G[par[j]], L);
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out[j * 16 + c * 4 + r] = G[j][r * 4 + c];   // column-major
    }
    this.headRot = matmul3(rodrigues(rot[0]), rodrigues(rot[1]));   // neck * head, for sending
    return out;
  },
  // Blendshapes to send: tracked (mapper) + slider offsets, or sliders only
  blendshapesOut(trackedBs) {
    const m = this.mode.expression, {bs} = m === 'track' ? {bs: {}} : this.sliderExpr(), out = {};
    for (const n of H.bsNames) {
      let v = (m !== 'override' && trackedBs ? trackedBs[n] : 0) + (bs[n] || 0);
      out[n] = Math.round(Math.max(0, Math.min(1, v)) * 1e4) / 1e4;
    }
    if (this.mode.pose !== 'track') {   // gaze from the eye sliders
      const look = (deg) => Math.max(0, Math.min(1, deg / 30));
      for (const [side, y, p] of [['l', 'eyeLYaw', 'eyeLPitch'], ['r', 'eyeRYaw', 'eyeRPitch']]) {
        out[`eyes_look_left_${side}`] = look(this.get(y)); out[`eyes_look_right_${side}`] = look(-this.get(y));
        out[`eyes_look_up_${side}`] = look(-this.get(p)); out[`eyes_look_down_${side}`] = look(this.get(p));
      }
    }
    return out;
  },
};
function mat4mul(a, b) {
  const o = new Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[i * 4 + k] * b[k * 4 + j]; o[i * 4 + j] = s; }
  return o;
}

function buildPanel() {
  const root = $('panel');
  const tabs = root.querySelector('.ptabs'), body = root.querySelector('.pbody');
  const MODES = {identity: [['learned', 'Learned'], ['add', 'Add'], ['override', 'Override']],
    expression: [['track', 'Tracked'], ['add', 'Add'], ['override', 'Override']],
    pose: [['track', 'Tracked'], ['add', 'Add'], ['override', 'Override']]};
  const HELP = {identity: 'Head shape learned from your face, plus or instead of these components (σ units).',
    expression: 'Tracked expression, plus or instead of these named blendshapes.',
    pose: 'Tracked head pose, plus or instead of these joint rotations (degrees).'};
  const count = (t) => PANEL[t].reduce((a, g) => a + g.items.length, 0);
  let current = 'expression';
  const sliders = [];
  for (const t of Object.keys(PANEL)) {
    const b = document.createElement('button');
    b.className = 'ptab'; b.dataset.tab = t;
    b.innerHTML = `${t[0].toUpperCase() + t.slice(1)} <span class="pcount">${count(t)}</span>`;
    b.onclick = () => show(t);
    tabs.appendChild(b);
    const page = document.createElement('div');
    page.className = 'ppage'; page.dataset.tab = t;
    const head = document.createElement('div'); head.className = 'phead';
    head.innerHTML = `<div class="pseg">${MODES[t].map(([v, l]) => `<button data-mode="${v}">${l}</button>`).join('')}</div>
      <button class="preset">Reset</button>`;
    page.appendChild(head);
    const help = document.createElement('div'); help.className = 'phelp'; help.textContent = HELP[t]; page.appendChild(help);
    if (t === 'expression') {
      const ex = document.createElement('div'); ex.className = 'pcard';
      ex.innerHTML = `<div class="prow"><label title="Multiply the tracked expression">Exaggerate</label><input type="range" min="0" max="3" step="0.01" value="1" id="pGain"><output>×1.00</output></div>
        <div class="prow"><label title="Hold the current tracked expression and pose">Freeze face</label><input type="checkbox" id="pFreeze"><span class="pnote">hold the current tracked expression & pose</span></div>
        <div class="prow"><label title="Keep lips and cheeks outside the teeth and tongue (GNM's mouth collision test). Untick to compare.">Teeth & tongue behind lips</label><input type="checkbox" id="pCollide" checked><span class="pnote" id="pCollideNote">mouth collision test</span></div>
        <div class="prow"><label title="Lips that almost touch are pulled shut, as in GNM's own fitter (sticky lips). Untick to compare.">Sticky lips</label><input type="checkbox" id="pSticky" checked><span class="pnote" id="pStickyNote">closes near-shut lips</span></div>
        <div class="prow"><label title="Smooth the shown and sent face and head over time: steadier, but it trails fast expressions a little. Off by default.">Smoothing</label><input type="checkbox" id="pSmoothing"><span class="pnote">off = no lag</span></div>`;
      page.appendChild(ex);
    }
    for (const g of PANEL[t]) {
      const card = document.createElement('div'); card.className = 'pcard';
      card.innerHTML = `<div class="pgroup">${g.group} <span class="pcount">${g.items.length}</span></div>`;
      for (const it of g.items) {
        const row = document.createElement('div'); row.className = 'prow';
        const step = t === 'pose' ? 0.5 : 0.01;
        row.innerHTML = `<label>${it.label}</label><input type="range" min="${it.min}" max="${it.max}" step="${step}" value="0"><output>0.00</output>`;
        const inp = row.querySelector('input'), outp = row.querySelector('output');
        const fmtv = (v) => (t === 'pose' ? `${v > 0 ? '+' : ''}${v.toFixed(1)}°` : `${v > 0 ? '+' : ''}${v.toFixed(2)}`);
        const set = (v) => {
          manip.values[it.id] = v; inp.value = v; outp.textContent = v ? fmtv(v) : (t === 'pose' ? '0.0°' : '0.00');
          outp.classList.toggle('on', v !== 0);
          if (v !== 0 && manip.mode[t] === MODES[t][0][0]) setMode(t, 'add');   // touching a slider switches to Add
          if (t === 'identity') manip.updateIdentity(); else if (t === 'pose') manip.jointsDirty = true;
          redrawIfIdle();
        };
        inp.oninput = () => set(Number(inp.value));
        inp.ondblclick = () => set(0);
        sliders.push({tab: t, set});
        osc.add({address: `${t}/${it.id}`, label: it.label, group: `Panel: ${t} · ${g.group}`, type: 'float', min: it.min, max: it.max,
          unit: t === 'pose' ? 'degrees' : (it.comp !== undefined ? 'sigma' : undefined), get: () => manip.values[it.id] || 0, set: (v) => set(v)});
        card.appendChild(row);
      }
      page.appendChild(card);
    }
    head.querySelectorAll('[data-mode]').forEach((b) => (b.onclick = () => setMode(t, b.dataset.mode)));
    head.querySelector('.preset').onclick = () => sliders.filter((x) => x.tab === t).forEach((x) => x.set(0));
    osc.add({address: `${t}/mode`, label: `${t[0].toUpperCase() + t.slice(1)} mode`, group: `Panel: ${t}`, type: 'enum',
      options: MODES[t].map((m) => m[0]), get: () => manip.mode[t], set: (v) => setMode(t, v)});
    osc.add({address: `${t}/reset`, label: `Reset ${t} sliders`, group: `Panel: ${t}`, type: 'trigger', run: () => head.querySelector('.preset').click()});
    body.appendChild(page);
  }
  function setMode(t, m) {
    manip.mode[t] = m;
    root.querySelectorAll(`.ppage[data-tab="${t}"] [data-mode]`).forEach((b) => b.classList.toggle('sel', b.dataset.mode === m));
    root.querySelector(`.ptab[data-tab="${t}"]`).classList.toggle('active-mode', m !== MODES[t][0][0]);
    if (t === 'identity') manip.updateIdentity(); else manip.jointsDirty = true;
    redrawIfIdle();
  }
  function show(t) {
    current = t;
    root.querySelectorAll('.ptab').forEach((b) => b.classList.toggle('sel', b.dataset.tab === t));
    root.querySelectorAll('.ppage').forEach((p) => (p.hidden = p.dataset.tab !== t));
  }
  for (const t of Object.keys(PANEL)) setMode(t, manip.mode[t]);
  show(current);
  $('pGain').oninput = (e) => { manip.gain = Number(e.target.value); e.target.nextElementSibling.textContent = `×${manip.gain.toFixed(2)}`; redrawIfIdle(); };
  $('pGain').ondblclick = (e) => { e.target.value = 1; e.target.oninput(e); };
  $('pCollide').checked = fit.collide;
  $('pCollide').onchange = (e) => { fit.collide = e.target.checked; };
  $('pSticky').checked = fit.sticky;
  $('pSticky').onchange = (e) => { fit.sticky = e.target.checked; };
  $('pSmoothing').checked = SMOOTH;
  $('pSmoothing').onchange = (e) => { SMOOTH = e.target.checked; smoothExpr.reset(); smoothRot.reset(); smoothPos.reset(); };
  $('pFreeze').onchange = (e) => {
    manip.frozen = e.target.checked && view.R ? {e: Float64Array.from(view.e), R: view.R.slice(), t: view.t.slice()} : null;
    if (e.target.checked && !manip.frozen) e.target.checked = false;
  };
  $('pResetAll').onclick = () => {
    sliders.forEach((x) => x.set(0));
    for (const t of Object.keys(PANEL)) setMode(t, MODES[t][0][0]);
    $('pGain').value = 1; $('pGain').oninput({target: $('pGain')});
    $('pFreeze').checked = false; manip.frozen = null;
  };
}
function redrawIfIdle() { if (!state.running && renderer.gl && fit.K) draw(0.03, false, 0, 0); }


// --------------------------------------------------------------------------
// STL export for 3D printing: the head as currently shown, closed and upright
// --------------------------------------------------------------------------
let lastFinalE = null;

function currentVertices() {
  // identity (renderer.base) + expression, then the neck/head/eye joints
  const {V, NEr, exprQ, seR, skin} = H, n = V * 3;
  const p = Float64Array.from(renderer.base);
  const e = lastFinalE || new Float64Array(NEr);
  for (let k = 0; k < NEr; k++) {
    const c = e[k] * seR[k];
    if (!c) continue;
    const o = k * n;
    for (let i = 0; i < n; i++) p[i] += c * exprQ[o + i];
  }
  const J = manip.jointMats(), out = new Float64Array(n);
  for (let v = 0; v < V; v++) {
    const x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2];
    let ox = 0, oy = 0, oz = 0;
    for (let j = 0; j < 4; j++) {
      const w = skin[v * 4 + j] / 255;
      if (!w) continue;
      const m = j * 16;   // column-major 4x4
      ox += w * (J[m] * x + J[m + 4] * y + J[m + 8] * z + J[m + 12]);
      oy += w * (J[m + 1] * x + J[m + 5] * y + J[m + 9] * z + J[m + 13]);
      oz += w * (J[m + 2] * x + J[m + 6] * y + J[m + 10] * z + J[m + 14]);
    }
    out[3 * v] = ox; out[3 * v + 1] = oy; out[3 * v + 2] = oz;
  }
  return out;
}

function partTris(name) { const [o, len] = H.meta.parts[name]; return H.parts.subarray(o, o + len); }

// Keep the part of a closed-except-bottom surface above y = yc, and close the
// cut with a flat cap (so the print stands on a flat base).
function clipAndCap(P, tris, yc) {
  const pos = Array.from(P), out = [], segs = [], cache = new Map();
  const d = (i) => { const v = pos[3 * i + 1] - yc; return v === 0 ? 1e-12 : v; };
  const cut = (a, b) => {
    const key = a < b ? `${a}_${b}` : `${b}_${a}`;
    let i = cache.get(key);
    if (i === undefined) {
      const da = d(a), db = d(b), t = da / (da - db);
      i = pos.length / 3;
      for (let c = 0; c < 3; c++) pos.push(pos[3 * a + c] + t * (pos[3 * b + c] - pos[3 * a + c]));
      pos[3 * i + 1] = yc;
      cache.set(key, i);
    }
    return i;
  };
  for (let t = 0; t < tris.length; t += 3) {
    const v = [tris[t], tris[t + 1], tris[t + 2]], inside = v.map((i) => d(i) > 0);
    const k = inside.filter(Boolean).length;
    if (k === 3) { out.push(v[0], v[1], v[2]); continue; }
    if (k === 0) continue;
    const poly = []; let exit = -1;
    for (let q = 0; q < 3; q++) {
      const a = v[q], b = v[(q + 1) % 3], ia = inside[q], ib = inside[(q + 1) % 3];
      if (ia) poly.push(a);
      if (ia !== ib) {
        const c = cut(a, b); poly.push(c);
        if (ia) exit = c; else if (exit >= 0) { segs.push([exit, c]); exit = -1; } else poly.enter = c;
      }
    }
    if (exit >= 0 && poly.enter !== undefined) segs.push([exit, poly.enter]);
    for (let q = 1; q + 1 < poly.length; q++) out.push(poly[0], poly[q], poly[q + 1]);
  }
  // chain the cut segments into loops and fill each one
  const next = new Map(segs.map(([a, b]) => [a, b]));
  const used = new Set();
  let loops = 0;
  for (const [start] of segs) {
    if (used.has(start)) continue;
    const loop = []; let cur = start;
    while (cur !== undefined && !used.has(cur)) { used.add(cur); loop.push(cur); cur = next.get(cur); }
    if (loop.length < 3) continue;
    for (const [a, b, c] of earClip(loop, (i) => [pos[3 * i], pos[3 * i + 2]])) out.push(c, b, a);   // reversed: cap faces down
    loops++;
  }
  return {pos, tris: out, loops};
}

// Ear clipping of a simple polygon given as vertex ids; returns triangles in the polygon's winding
function earClip(ids, xy) {
  const pts = ids.map(xy), n = ids.length, idx = [...Array(n).keys()], tris = [];
  let area = 0;
  for (let i = 0; i < n; i++) { const a = pts[i], b = pts[(i + 1) % n]; area += a[0] * b[1] - b[0] * a[1]; }
  const sgn = area > 0 ? 1 : -1;
  const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const inTri = (p, a, b, c) => sgn * cross(a, b, p) > 0 && sgn * cross(b, c, p) > 0 && sgn * cross(c, a, p) > 0;
  let guard = 0;
  while (idx.length > 3 && guard++ < 10 * n * n) {
    let clipped = false;
    for (let i = 0; i < idx.length; i++) {
      const i0 = idx[(i + idx.length - 1) % idx.length], i1 = idx[i], i2 = idx[(i + 1) % idx.length];
      const a = pts[i0], b = pts[i1], c = pts[i2];
      if (sgn * cross(a, b, c) <= 1e-18) continue;   // reflex
      let ear = true;
      for (const j of idx) if (j !== i0 && j !== i1 && j !== i2 && inTri(pts[j], a, b, c)) { ear = false; break; }
      if (!ear) continue;
      tris.push([ids[i0], ids[i1], ids[i2]]); idx.splice(i, 1); clipped = true; break;
    }
    if (!clipped) { const i0 = idx[0]; for (let i = 1; i + 1 < idx.length; i++) tris.push([ids[i0], ids[idx[i]], ids[idx[i + 1]]]); return tris; }
  }
  if (idx.length === 3) tris.push(idx.map((i) => ids[i]));
  return tris;
}

// Close every open loop of a surface with an ear-clipped patch, projected on
// the plane given by xy(i) (used for the lips when the mouth cavity is removed)
function capLoops(pos, tris, xy) {
  const has = new Set();
  for (let t = 0; t < tris.length; t += 3) for (let q = 0; q < 3; q++) has.add(`${tris[t + q]}_${tris[t + (q + 1) % 3]}`);
  const next = new Map();
  for (let t = 0; t < tris.length; t += 3) for (let q = 0; q < 3; q++) {
    const a = tris[t + q], b = tris[t + (q + 1) % 3];
    if (!has.has(`${b}_${a}`)) next.set(a, b);
  }
  const used = new Set(), out = Array.from(tris);
  for (const start of next.keys()) {
    if (used.has(start)) continue;
    const loop = []; let cur = start;
    while (cur !== undefined && !used.has(cur)) { used.add(cur); loop.push(cur); cur = next.get(cur); }
    if (loop.length < 3) continue;
    for (const [a, b, c] of earClip(loop, xy)) out.push(c, b, a);
  }
  return out;
}

// Close the open rims of a part (eyeballs, teeth, tongue) with small fans
function fanCap(pos, tris) {
  const count = new Map();
  for (let t = 0; t < tris.length; t += 3) for (let q = 0; q < 3; q++) {
    const a = tris[t + q], b = tris[t + (q + 1) % 3];
    count.set(`${a}_${b}`, (count.get(`${a}_${b}`) || 0) + 1);
  }
  const next = new Map();
  for (const key of count.keys()) { const [a, b] = key.split('_').map(Number); if (!count.has(`${b}_${a}`)) next.set(a, b); }
  const used = new Set(), out = Array.from(tris);
  for (const start of next.keys()) {
    if (used.has(start)) continue;
    const loop = []; let cur = start;
    while (cur !== undefined && !used.has(cur)) { used.add(cur); loop.push(cur); cur = next.get(cur); }
    const c = pos.length / 3, m = [0, 0, 0];
    for (const i of loop) for (let k = 0; k < 3; k++) m[k] += pos[3 * i + k] / loop.length;
    pos.push(...m);
    for (let i = 0; i < loop.length; i++) out.push(loop[(i + 1) % loop.length], loop[i], c);
  }
  return out;
}

// Splits a triangle list into its separately connected pieces
function splitShells(tris) {
  const parent = new Map(), find = (x) => { while (parent.get(x) !== x) { parent.set(x, parent.get(parent.get(x))); x = parent.get(x); } return x; };
  for (const v of tris) if (!parent.has(v)) parent.set(v, v);
  for (let t = 0; t < tris.length; t += 3) { const a = find(tris[t]); parent.set(find(tris[t + 1]), a); parent.set(find(tris[t + 2]), a); }
  const groups = new Map();
  for (let t = 0; t < tris.length; t += 3) { const r = find(tris[t]); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(tris[t], tris[t + 1], tris[t + 2]); }
  return [...groups.values()];
}

function signedVolume(pos, tris) {
  let v = 0;
  for (let t = 0; t < tris.length; t += 3) {
    const a = 3 * tris[t], b = 3 * tris[t + 1], c = 3 * tris[t + 2];
    v += pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1]) - pos[a + 1] * (pos[b] * pos[c + 2] - pos[b + 2] * pos[c])
       + pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]);
  }
  return v / 6;
}

let manifoldLib = null;
async function getManifold() {
  if (!manifoldLib) {
    const Module = (await import(`./lib/manifold/manifold.js?v=${ASSET_VERSION}`)).default;
    const wasm = await Module(); wasm.setup(); manifoldLib = wasm;
  }
  return manifoldLib;
}

// Builds the printable solid. eyes: 'merged' | 'sockets'; mouth: 'filled' | 'open'
async function buildPrintMesh({heightMM = 100, base = 'bust', eyes = 'merged', mouth = 'filled'} = {}) {
  const P = currentVertices();
  const yc = H.meta.cut_heights[base] ?? H.meta.cut_heights.bust;
  let skinTris = Array.from(partTris('skin'));
  if (mouth === 'filled') {   // remove the inner mouth cavity; the lips get closed below
    const sock = new Uint8Array(H.V); for (const i of H.meta.mouth_sock) sock[i] = 1;
    const kept = [];
    for (let t = 0; t < skinTris.length; t += 3) if (!(sock[skinTris[t]] && sock[skinTris[t + 1]] && sock[skinTris[t + 2]])) kept.push(skinTris[t], skinTris[t + 1], skinTris[t + 2]);
    skinTris = kept;
  }
  const skinPart = clipAndCap(P, skinTris, yc);
  const pos = skinPart.pos;
  let skin = skinPart.tris;
  if (mouth === 'filled') skin = capLoops(pos, skin, (i) => [pos[3 * i], pos[3 * i + 1]]);   // seen from the front
  const shells = [skin];
  const extra = [...(eyes === 'merged' ? ['left_eye', 'right_eye'] : []), ...(mouth === 'open' ? ['upper_teeth_and_gums', 'lower_teeth_and_gums', 'tongue'] : [])];
  for (const n of extra) for (const piece of splitShells(Array.from(partTris(n)))) shells.push(fanCap(pos, piece));   // e.g. eyeball + cornea
  for (const tr of shells) if (signedVolume(pos, tr) < 0) for (let t = 0; t < tr.length; t += 3) { const x = tr[t + 1]; tr[t + 1] = tr[t + 2]; tr[t + 2] = x; }
  // model (y up, face +z) -> printer mm (z up, face -y), standing on z = 0
  let minY = Infinity, maxY = -Infinity, cx = 0, cz = 0, n = 0;
  for (const i of new Set(shells.flat())) { const y = pos[3 * i + 1]; if (y < minY) minY = y; if (y > maxY) maxY = y; cx += pos[3 * i]; cz += pos[3 * i + 2]; n++; }
  cx /= n; cz /= n;
  const k = heightMM / (maxY - minY);
  const nv = pos.length / 3, mm = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) { mm[3 * i] = (pos[3 * i] - cx) * k; mm[3 * i + 1] = -(pos[3 * i + 2] - cz) * k; mm[3 * i + 2] = Math.max(0, (pos[3 * i + 1] - minY) * k); }
  // Boolean union of all parts into ONE solid. Eyeballs (and teeth/tongue)
  // sit in their sockets with a small gap, so they'd print as loose pieces:
  // grow each one a little around its own centre until it joins the head.
  const M = await getManifold();
  const toManifold = (tr, scale = 1) => {
    const used = [...new Set(tr)], remap = new Map(used.map((v, j) => [v, j]));
    const c = [0, 0, 0];
    for (const v of used) for (let q = 0; q < 3; q++) c[q] += mm[3 * v + q] / used.length;
    const vp = new Float32Array(used.length * 3);
    used.forEach((v, j) => { for (let q = 0; q < 3; q++) vp[3 * j + q] = c[q] + (mm[3 * v + q] - c[q]) * scale; });
    const mesh = new M.Mesh({numProp: 3, vertProperties: vp, triVerts: Uint32Array.from(tr, (v) => remap.get(v))});
    mesh.merge();
    const m = new M.Manifold(mesh);
    if (m.status() !== 'NoError') { m.delete?.(); throw new Error(m.status()); }
    return m;
  };
  const bodies = (m) => { const parts = m.decompose(); const n = parts.length; parts.forEach((x) => x.delete?.()); return n; };
  let solid = toManifold(shells[0]);
  const skipped = [], grown = [];
  for (let idx = 1; idx < shells.length; idx++) {
    let joined = null;
    for (const f of [1, 1.03, 1.06, 1.1, 1.15]) {
      let part;
      try { part = toManifold(shells[idx], f); } catch (e) { console.warn('part', idx, 'is not a closed solid:', e.message); break; }
      const u = M.Manifold.union(solid, part); part.delete?.();
      if (window.__stlDebug) console.log('STLDBG part', idx, 'scale', f, 'bodies before', bodies(solid), 'after', bodies(u));
      if (bodies(u) === bodies(solid)) { joined = u; if (f > 1) grown.push(Math.round((f - 1) * 100)); break; }
      u.delete?.();
    }
    if (joined) { solid.delete?.(); solid = joined; } else skipped.push(idx);
  }
  const out = solid.getMesh();
  const info = {genus: solid.genus(), volume: solid.volume(), parts: bodies(solid), skipped, grown};
  solid.delete?.();
  const vp = out.vertProperties, np = out.numProp, tv = out.triVerts;
  return {tris: tv, X: (i) => vp[i * np], Y: (i) => vp[i * np + 1], Z: (i) => vp[i * np + 2], info};
}

function writeSTL(mesh) {
  const nt = mesh.tris.length / 3, buf = new ArrayBuffer(84 + 50 * nt), dv = new DataView(buf);
  const head = 'GNM Face Tracker head - https://pdaa.github.io/gnm-face-tracker/';
  for (let i = 0; i < 80; i++) dv.setUint8(i, i < head.length ? head.charCodeAt(i) : 32);
  dv.setUint32(80, nt, true);
  let o = 84;
  const t = mesh.tris;
  for (let f = 0; f < nt; f++) {
    const a = t[3 * f], b = t[3 * f + 1], c = t[3 * f + 2];
    const ax = mesh.X(a), ay = mesh.Y(a), az = mesh.Z(a), bx = mesh.X(b), by = mesh.Y(b), bz = mesh.Z(b), cx = mesh.X(c), cy = mesh.Y(c), cz = mesh.Z(c);
    let nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay), ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az), nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    for (const v of [nx, ny, nz, ax, ay, az, bx, by, bz, cx, cy, cz]) { dv.setFloat32(o, v, true); o += 4; }
    dv.setUint16(o, 0, true); o += 2;
  }
  return buf;
}

async function exportSTL() {
  const opts = {heightMM: Math.max(10, Math.min(1000, Number($('stlHeight').value) || 100)), base: $('stlBase').value,
                eyes: $('stlEyes').value, mouth: $('stlMouth').value};
  let mesh;
  try { mesh = await buildPrintMesh(opts); }
  catch (e) { console.error(e); $('stlStatus').textContent = `Export failed: ${e.message}`; return; }
  const blob = new Blob([writeSTL(mesh)], {type: 'model/stl'});
  const a = document.createElement('a');
  a.download = `gnm-head-${opts.heightMM}mm-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.stl`;
  a.href = URL.createObjectURL(blob); a.click(); window.countDownload?.();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  const {info} = mesh;
  $('stlStatus').textContent = `Saved ${(mesh.tris.length / 3).toLocaleString()} triangles, ${(blob.size / 1e6).toFixed(1)} MB, ` +
    `${opts.heightMM} mm tall. ${info.parts === 1 ? 'One solid' : `${info.parts} solids`}, ${(info.volume / 1000).toFixed(0)} cm³ of material.` +
    (info.grown.length ? ` Eyes/teeth enlarged ${Math.max(...info.grown)}% so they join the head.` : '') +
    (info.skipped.length ? ` (${info.skipped.length} part(s) left out: they wouldn't join the head)` : '');
  window.__lastSTL = {blob, opts, info};
}
function initSTL() {
  $('btnSTL').onclick = (e) => { e.stopPropagation(); $('stlMenu').hidden = !$('stlMenu').hidden; $('outMenu').hidden = true; };
  $('stlMenu').addEventListener('click', (e) => e.stopPropagation());
  document.addEventListener('click', () => { $('stlMenu').hidden = true; });
  $('stlGo').onclick = () => { $('stlStatus').textContent = 'Building one solid…'; setTimeout(exportSTL, 20); };
}


// --------------------------------------------------------------------------
// 3D head view controls: mouse / touch / keys (view only, not sent anywhere)
// --------------------------------------------------------------------------
const orbit = {
  yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0,       // targets
  cur: {yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0}, // eased values that are drawn
  turntable: false, last: 0,
  reset() { Object.assign(this, {yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0}); this.kick(); },
  clamp() { this.pitch = Math.max(-85, Math.min(85, this.pitch)); this.zoom = Math.max(0.35, Math.min(5, this.zoom)); },
  zoomBy(f) { this.zoom *= f; this.clamp(); this.kick(); },
  tick() {   // ease towards the targets; keeps animating while needed
    const now = performance.now(), dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 0.016;
    this.last = now;
    if (this.turntable) this.yaw += 25 * dt;
    const k = 1 - Math.exp(-dt * 18);
    let moving = this.turntable;
    for (const key of ['yaw', 'pitch', 'zoom', 'panX', 'panY']) {
      const diff = this[key] - this.cur[key];
      this.cur[key] += diff * k;
      if (Math.abs(diff) > (key === 'zoom' ? 1e-4 : key.startsWith('pan') ? 1e-5 : 0.01)) moving = true;
    }
    this.moving = moving;
    return this.cur;
  },
  kick() {   // redraw while the camera is idle (no video running)
    if (state.running || this.raf) return;
    const step = () => { this.raf = 0; if (state.running || !renderer.gl || !fit.K) return; draw(0.03, false, 0, 0); if (this.moving) this.raf = requestAnimationFrame(step); };
    this.raf = requestAnimationFrame(step);
  },
  init() {
    const el = $('panelPane');
    el.tabIndex = 0;
    el.title = 'Drag: rotate · right-drag / Shift-drag: pan · scroll: zoom · double-click: reset\nKeys: arrows rotate, Shift+arrows pan, + / − zoom, 0 or R reset, T turntable';
    const pts = new Map();
    let mode = null, lastX = 0, lastY = 0, pinch0 = 0, zoom0 = 1;
    const unitsPerPx = () => (2.05 * H.meta.units_extent) / this.zoom / (1.4 * el.clientHeight);
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    el.addEventListener('pointerdown', (e) => {
      el.focus({preventScroll: true});
      el.setPointerCapture(e.pointerId);
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); zoom0 = this.zoom; mode = 'pinch'; }
      else { mode = e.button === 2 || e.button === 1 || e.shiftKey ? 'pan' : 'rotate'; lastX = e.clientX; lastY = e.clientY; }
      el.classList.add('dragging');
      this.turntable = false;
    });
    el.addEventListener('pointermove', (e) => {
      if (!pts.has(e.pointerId)) return;
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (mode === 'pinch' && pts.size === 2) {
        const [a, b] = [...pts.values()];
        this.zoom = zoom0 * Math.hypot(a[0] - b[0], a[1] - b[1]) / Math.max(pinch0, 1); this.clamp();
      } else if (mode === 'rotate') {
        this.yaw += (e.clientX - lastX) * 0.45; this.pitch += (e.clientY - lastY) * 0.45; this.clamp();
      } else if (mode === 'pan') {
        const u = unitsPerPx(); this.panX += (e.clientX - lastX) * u; this.panY += (e.clientY - lastY) * u;
      }
      lastX = e.clientX; lastY = e.clientY;
      this.kick();
    });
    const up = (e) => { pts.delete(e.pointerId); if (pts.size === 0) { mode = null; el.classList.remove('dragging'); } else if (pts.size === 1) { const [p] = [...pts.values()]; lastX = p[0]; lastY = p[1]; mode = 'rotate'; } };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;   // lines -> px
      this.zoomBy(Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0015)));   // ctrl = trackpad pinch
    }, {passive: false});
    el.addEventListener('dblclick', () => this.reset());
    el.addEventListener('keydown', (e) => {
      const step = e.altKey ? 2 : 10, u = (2.05 * H.meta.units_extent) / this.zoom * 0.04;
      const k = e.key;
      if (k === 'ArrowLeft') { if (e.shiftKey) this.panX -= u; else this.yaw -= step; }
      else if (k === 'ArrowRight') { if (e.shiftKey) this.panX += u; else this.yaw += step; }
      else if (k === 'ArrowUp') { if (e.shiftKey) this.panY -= u; else this.pitch -= step; }
      else if (k === 'ArrowDown') { if (e.shiftKey) this.panY += u; else this.pitch += step; }
      else if (k === '+' || k === '=') this.zoom *= 1.15;
      else if (k === '-' || k === '_') this.zoom /= 1.15;
      else if (k === '0' || k === 'r' || k === 'R') { this.reset(); e.preventDefault(); return; }
      else if (k === 't' || k === 'T') this.turntable = !this.turntable;
      else if (k === 'f' || k === 'F') { this.yaw = 0; this.pitch = 0; }     // front
      else if (k === 's' || k === 'S') { this.yaw = 90; this.pitch = 0; }    // side
      else return;
      e.preventDefault(); this.clamp(); this.kick();
    });
  },
};

// --------------------------------------------------------------------------
// UI + main loop
// --------------------------------------------------------------------------
const video = $('video'), lmCanvas = $('lmCanvas'), lmCtx = lmCanvas.getContext('2d');
const frameCanvas = $('frameCanvas'), frameCtx = frameCanvas.getContext('2d');
let capCanvas = null, capCtx = null;   // the frame being analysed (shown together with its results)
const view = {R: null, t: null, e: null, pts: null, time: 0};   // last shown tracking state
let pendingSend = null;
const stage = $('stage');
const state = {running: false, src: null, w: 0, h: 0, lastT: 0, fps: 0, stream: null};
const stats = {frames: 0, tracked: 0, rms: [], poses: [], shown: [], exprShown: [], lmMs: [], fitMs: []};
window.__gnm = {stats, fit, tracker, osc, get H() { return H; }, get sender() { return sender; }};
const smoothExpr = new OneEuro(2.0, 0.25), smoothRot = new RotSmoother(1.2, 0.6), smoothPos = new OneEuro(1.2, 4.0);
// smoothing of what's shown and sent: off by default (no lag behind fast expressions); ?smooth=1 or the panel switch turns it on
let SMOOTH = params.get('smooth') === '1';
let lastPred = null;

function applyToggles() {
  stage.classList.toggle('nopanel', !$('tPanel').checked);
  $('work').classList.toggle('nopanel', !$('tSide').checked);
  if (!state.running && renderer.gl && fit.K) requestAnimationFrame(() => draw(0.03, false, 0, 0));
  const m = $('tMirror').checked;
  frameCanvas.classList.toggle('mirror', m); lmCanvas.classList.toggle('mirror', m);
}
for (const id of ['tPanel', 'tMirror', 'tSide']) $(id).addEventListener('change', applyToggles);
$('btnCalib').onclick = () => fit.recalibrate();
$('btnShot').onclick = saveImage;

async function startSource(kind, deviceId) {
  stopSource();
  try {
    if (kind === 'cam') {
      const constraints = {video: {width: {ideal: 1280}, height: {ideal: 720}, ...(deviceId ? {deviceId: {exact: deviceId}} : {})}, audio: false};
      state.stream = await navigator.mediaDevices.getUserMedia(constraints);
      video.srcObject = state.stream; video.loop = false;
      await listCameras();
    } else {
      video.srcObject = null; video.src = kind; video.loop = true;
    }
    await video.play();
  } catch (e) {
    showError(kind === 'cam'
      ? `Could not open the webcam: ${e.message}\nAllow camera access for this page (the camera icon in the address bar) and try again.`
      : `Could not play the video: ${e.message}`);
    return;
  }
  await new Promise((r) => (video.videoWidth ? r() : video.addEventListener('loadedmetadata', r, {once: true})));
  state.w = video.videoWidth; state.h = video.videoHeight;
  stage.style.setProperty('--ar', `${state.w}/${state.h}`); stage.style.setProperty('--arn', String(state.w / state.h));
  lmCanvas.width = state.w; lmCanvas.height = state.h;
  frameCanvas.width = state.w; frameCanvas.height = state.h;
  capCanvas = new OffscreenCanvas(state.w, state.h); capCtx = capCanvas.getContext('2d', {willReadFrequently: false});
  view.time = 0;
  fit.setCamera(state.w, state.h); fit.reset(); tracker.roi = null;
  smoothExpr.reset(); smoothRot.reset(); smoothPos.reset();
  $('btnCalib').disabled = false; $('btnShot').disabled = false;
  if (!state.running) { state.running = true; loop(); }
}
function stopSource() {
  if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
}
async function listCameras() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const sel = $('camSelect');
  const cur = state.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  sel.innerHTML = '';
  devs.forEach((d, i) => { const o = document.createElement('option'); o.value = d.deviceId; o.textContent = d.label || `Camera ${i + 1}`; if (d.deviceId === cur) o.selected = true; sel.appendChild(o); });
  sel.hidden = devs.length < 2;
}
$('camSelect').onchange = (e) => startSource('cam', e.target.value);
$('btnCam').onclick = () => startSource('cam');
$('btnSample').onclick = () => startSource($('sampleSelect').value);
$('sampleSelect').onchange = () => { if (state.running && !state.stream) startSource($('sampleSelect').value); };

function showError(msg) {
  $('overlay').classList.remove('hidden');
  $('loadTitle').textContent = 'Something went wrong';
  $('err').textContent = msg;
  document.querySelector('.progress').style.display = 'none';
}

function nextFrame() {
  // Wait for a new camera/video frame (don't re-analyse the same picture).
  if ('requestVideoFrameCallback' in video) return new Promise((r) => video.requestVideoFrameCallback(() => r()));
  return new Promise((r) => requestAnimationFrame(() => r()));
}

async function loop() {
  while (state.running) {
    if (video.readyState < 2 || video.paused) { await new Promise((r) => requestAnimationFrame(r)); continue; }
    if (pendingSend) { await pendingSend; pendingSend = null; }   // one model run at a time
    const t0 = performance.now();
    const dt = state.lastT ? (t0 - state.lastT) / 1000 : 1 / 30;
    state.lastT = t0;
    state.fps = state.fps ? 0.9 * state.fps + 0.1 / Math.max(dt, 1e-3) : 1 / Math.max(dt, 1e-3);
    capCtx.drawImage(video, 0, 0, state.w, state.h);
    let pred = null, lmMs = 0, fitMs = 0, ok = false;
    try {
      pred = await tracker.step(capCanvas, state.w, state.h);
      lmMs = performance.now() - t0;
      if (pred) {
        const t1 = performance.now();
        ok = fit.step(pred.pts, $('tExpr').checked, pred.sig);
        fitMs = performance.now() - t1;
        if (!ok) tracker.roi = null;
      }
    } catch (e) { console.error(e); showError(String(e.stack || e)); state.running = false; break; }
    stats.frames++;
    const holding = !ok && view.R && performance.now() - view.time < HOLD_MS;
    if (ok) {
      stats.tracked++;
      stats.rms.push(fit.rms(pred.pts));
      const e = eulerDeg(fit.R);
      stats.poses.push([e.yaw, e.pitch, e.roll]);
      stats.lmMs.push(lmMs); stats.fitMs.push(fitMs);
    } else if (!holding) {
      // lost for a while: start over (keep the learned head shape)
      fit.reset(); smoothExpr.reset(); smoothRot.reset(); smoothPos.reset(); view.R = null;
    }
    lastPred = ok ? pred : null;
    draw(dt, ok, lmMs, fitMs, holding);
    await nextFrame();
  }
}

function draw(dt, ok, lmMs, fitMs, holding = false) {
  const mirror = $('tMirror').checked;
  if (capCanvas) frameCtx.drawImage(capCanvas, 0, 0);
  lmCtx.clearRect(0, 0, state.w, state.h);
  const dpr = renderer.resize();
  renderer.clear();
  const sr = stage.getBoundingClientRect(), vr = $('videoPane').getBoundingClientRect(), pr = $('panelPane').getBoundingClientRect();
  const toView = (r) => ({x: Math.round((r.left - sr.left) * dpr), y: Math.round((r.top - sr.top) * dpr), w: Math.round(r.width * dpr), h: Math.round(r.height * dpr)});
  const hud = [];
  const FRONT = [1, 0, 0, 0, -1, 0, 0, 0, -1];   // face looking at the camera
  let R = null, t = null, trackedE = null, live = ok || holding;
  if (ok) {
    const e = SMOOTH ? smoothExpr.filter(fit.full(), dt) : fit.full();
    R = SMOOTH ? smoothRot.filter(fit.R, dt) : fit.R.slice(); t = Array.from(SMOOTH ? smoothPos.filter(fit.t, dt) : fit.t);
    view.R = R; view.t = t; view.e = Float64Array.from(e); view.pts = lastPred.pts; view.time = performance.now();
    trackedE = e;
    const eu = eulerDeg(R);
    stats.shown.push([eu.yaw, eu.pitch, eu.roll]);
    stats.exprShown.push(Array.from(e.slice(200, 210)));
    hud.push(`yaw ${fmt(eu.yaw)}  pitch ${fmt(eu.pitch)}  roll ${fmt(eu.roll)}`);
    if ($('tExpr').checked && fit.calib < CALIB_FRAMES) hud.push(`learning your face ${fit.calib}/${CALIB_FRAMES} – look at the camera`);
    if ($('tLandmarks').checked) drawLandmarks(lastPred.pts, R, t);
  } else if (holding) {
    R = view.R; t = view.t; trackedE = view.e;   // brief dropout: keep showing the last pose
    hud.push('…');
  } else {
    hud.push(video.src.includes('/samples/') || state.stream ? 'looking for a face…' : '');
  }
  if (!$('tExpr').checked) trackedE = null;
  if (manip.frozen) { trackedE = manip.frozen.e; R = manip.frozen.R; t = manip.frozen.t; live = true; hud.push('frozen'); }
  // --- manipulation: tracked (+ sliders | sliders only)
  const Rg = manip.mode.pose === 'override' || !R ? FRONT : R;
  const finalE = manip.expression(trackedE);
  lastFinalE = finalE;
  renderer.setExpression(finalE);
  renderer.setJoints(manip.jointMats());
  const Rsend = matmul3(Rg, manip.headRot);
  const eu = eulerDeg(Rsend);
  const manipulated = manip.mode.expression !== 'track' || manip.mode.pose !== 'track' || manip.mode.identity !== 'learned' || manip.gain !== 1;
  if (manipulated) hud.push('manipulated');
  $('iPose').textContent = live || manip.mode.pose === 'override' ? `yaw ${eu.yaw.toFixed(0)}°  pitch ${eu.pitch.toFixed(0)}°  roll ${eu.roll.toFixed(0)}°` : '–';
  // --- send to apps
  const sending = live || manip.mode.expression === 'override' || manip.mode.pose === 'override';
  if (sender.enabled && sender.mapper && sending) {
    const msg = {t: Date.now() / 1000, found: true, yaw: eu.yaw, pitch: eu.pitch, roll: eu.roll,
      rvec: quatToVec(rotToQuat(Rsend)), quat: rotToQuat(Rsend), tvec: t || [0, 0, 0.6], confidence: lastPred ? 1 / (1 + lastPred.medSigma) : 0,
      image: {w: state.w, h: state.h}, manipulated};
    if (manip.mode.pose !== 'track') {   // gaze from the eye sliders (degrees; yaw + = your left, pitch + = down)
      msg.eyes = {lYaw: manip.get('eyeLYaw'), lPitch: manip.get('eyeLPitch'), rYaw: manip.get('eyeRYaw'), rPitch: manip.get('eyeRPitch')};
    }
    if (lastPred) {
      const [bx0, by0, bx1, by1] = bbox(lastPred.pts);
      msg.face = {x: (bx0 + bx1) / 2, y: (by0 + by1) / 2, w: bx1 - bx0, h: by1 - by0, scale: (bx1 - bx0) / (0.25 * state.w)};
    }
    // Blendshapes = mapper(tracked expression x gain) + slider offsets
    const trackedOnly = new Float64Array(H.NEr);
    if (trackedE && manip.mode.expression !== 'override') for (let k = 0; k < trackedE.length; k++) trackedOnly[k] = trackedE[k] * manip.gain;
    pendingSend = sender.blendshapes(trackedOnly).then((bs) => { msg.blendshapes = manip.blendshapesOut(bs); sender.send(msg); showBlendshapes(msg.blendshapes); })
      .catch((err) => console.warn('blendshape mapping failed', err));
  } else if (sender.enabled && (state.stream || video.src)) sender.send({t: Date.now() / 1000, found: false});
  // --- render
  const cam = {f: fit.K.f, cx: fit.K.cx, cy: fit.K.cy, W: state.w, H: state.h};
  if (live && t && $('tMesh').checked) renderer.draw(toView(vr), cam, Rg, t, mirror, [0.62, 0.82, 1.0], 0.62);
  if ($('tPanel').checked) {
    // orbit view: user rotation (camera space) on top of the face's pose
    const v = orbit.tick();
    const d2r = Math.PI / 180, sx = mirror ? -1 : 1;
    const Rview = matmul3(rodrigues([v.pitch * d2r, 0, 0]), rodrigues([0, -sx * v.yaw * d2r, 0]));
    const Rp = matmul3(Rview, Rg);
    const dist = (2.05 * H.meta.units_extent) / v.zoom;
    const Rc = mat3vec(Rp, H.cm);
    const tp = [sx * v.panX - Rc[0], v.panY - Rc[1], dist - Rc[2]];
    const pcam = {f: 1.4 * state.h, cx: state.w / 2, cy: state.h / 2, W: state.w, H: state.h};
    renderer.draw(toView(pr), pcam, Rp, tp, mirror, [0.60, 0.79, 0.97], 1.0);
  }
  $('hud').textContent = hud.join('\n');
  $('iFps').textContent = `${state.fps.toFixed(1)} fps`;
  $('iLm').textContent = `${lmMs.toFixed(0)} ms`;
  $('iFit').textContent = `${fitMs.toFixed(0)} ms`;
  const cn = $('pCollideNote');
  if (cn) cn.textContent = !fit.collide ? 'off' : (fit.mouthHits || fit.tongueHits) ? `fixing ${(fit.mouthHits || 0) + (fit.tongueHits || 0)} lip points now` : 'nothing to fix now';
  const sn = $('pStickyNote');
  if (sn) sn.textContent = !fit.sticky ? 'off' : fit.stickyHits ? `closing ${fit.stickyHits} lip gaps now` : 'lips apart or shut';
}
const fmt = (v) => (v >= 0 ? '+' : '') + v.toFixed(1);

function drawLandmarks(pts, R, t) {
  const g = lmCtx, conn = H.conn;
  g.lineWidth = Math.max(1, state.w / 900);
  g.strokeStyle = 'rgba(140,205,255,0.55)';
  g.beginPath();
  for (const [a, b] of conn) { g.moveTo(pts[2 * a], pts[2 * a + 1]); g.lineTo(pts[2 * b], pts[2 * b + 1]); }
  g.stroke();
  g.fillStyle = 'rgba(230,244,255,0.9)';
  const r = Math.max(1, state.w / 700);
  for (let i = 0; i < 729; i++) g.fillRect(pts[2 * i] - r / 2, pts[2 * i + 1] - r / 2, r, r);
  // head axes
  const {f, cx, cy} = fit.K, L = 0.6 * H.lmWidth, c = H.cm;
  const proj = (v) => { const p = mat3vec(R, v); const z = p[2] + t[2]; return [f * (p[0] + t[0]) / z + cx, f * (p[1] + t[1]) / z + cy]; };
  const o = proj(c);
  [[[L, 0, 0], '#ff4d4d'], [[0, L, 0], '#4dff6a'], [[0, 0, L], '#4da6ff']].forEach(([d, col]) => {
    const e = proj([c[0] + d[0], c[1] + d[1], c[2] + d[2]]);
    g.strokeStyle = col; g.lineWidth = Math.max(2, state.w / 400);
    g.beginPath(); g.moveTo(o[0], o[1]); g.lineTo(e[0], e[1]); g.stroke();
  });
}

// --------------------------------------------------------------------------
// OSC in: everything in the page can be set from other apps (via the relay)
// --------------------------------------------------------------------------
function setupOsc() {
  const G = 'Panel: expression';
  osc.input('pGain', 'expression/exaggerate', 'Exaggerate (multiply the tracked expression)', G);
  osc.input('pFreeze', 'expression/freeze', 'Freeze face (hold expression & pose)', G);
  osc.button('pResetAll', 'panel/reset', 'Reset the whole panel', 'Panel');
  osc.input('pCollide', 'tracking/collide', 'Teeth & tongue behind lips (mouth collisions)', 'Tracking');
  osc.input('pSticky', 'tracking/sticky', 'Sticky lips', 'Tracking');
  osc.input('pSmoothing', 'tracking/smoothing', 'Smoothing (off by default: no lag)', 'Tracking');
  osc.input('tExpr', 'tracking/expressions', 'Track expressions', 'Tracking');
  osc.button('btnCalib', 'tracking/recalibrate', 'Learn my face again', 'Tracking');
  osc.add({address: 'tracking/shape_from_keyframes', label: 'Learn the head shape from keyframes spread over time (as Google\'s fitter)', group: 'Tracking', type: 'bool', get: () => ID_JOINT, set: (v) => { ID_JOINT = v; fit.recalibrate(); }});
  const tune = (name, label, min, max, get, set, note) => osc.add({address: `tracking/${name}`, label, group: 'Tracking (advanced)', type: 'float', min, max, get, set, note});
  tune('mouth_weight', 'Extra weight on lip & teeth landmarks', 0, 10, () => MOUTH_W, (v) => { MOUTH_W = v; });
  tune('sticky_gap', 'Sticky lips: close gaps below (mm)', 0, 5, () => STICKY_GAP * 1000, (v) => { STICKY_GAP = v / 1000; });
  tune('sticky_weight', 'Sticky lips strength', 0, 10, () => STICKY_W, (v) => { STICKY_W = v; });
  tune('collide_weight', 'Mouth collision strength', 0, 30, () => COLLIDE_W, (v) => { COLLIDE_W = v; });
  tune('tongue_reg', 'Tongue calmness', 0, 0.01, () => TONGUE_REG, (v) => { TONGUE_REG = v; }, 'higher = the tongue moves less');
  tune('tongue_gap', 'Tongue: lips must be this far apart', 0, 0.05, () => TG_GAP0, (v) => { TG_GAP0 = v; }, 'face units (lip gap / face size)');
  tune('tongue_sig_start', 'Tongue: tip uncertainty where it starts to count as out', 0.5, 3, () => TG_SIG0, (v) => { TG_SIG0 = v; }, 'x the median landmark uncertainty; hidden is ~0.7');
  tune('tongue_sig_full', 'Tongue: tip uncertainty where it is fully out', 0.5, 5, () => TG_SIG1, (v) => { TG_SIG1 = v; }, 'x the median landmark uncertainty; out is 1.5-5');
  tune('tongue_past_start', 'Tongue: start letting it out when the tip is this far past the lower lip', -0.03, 0.05, () => TG_PAST0, (v) => { TG_PAST0 = v; }, 'face units');
  tune('tongue_past_full', 'Tongue: fully free when the tip is this far past the lower lip', -0.02, 0.08, () => TG_PAST1, (v) => { TG_PAST1 = v; }, 'face units');
  tune('damp', 'Expression damping (ties to the previous frame)', 0, 0.01, () => DAMP, (v) => { DAMP = v; });
  tune('smooth_expr', 'Expression smoothing (lower = smoother)', 0.05, 10, () => smoothExpr.mc, (v) => { smoothExpr.mc = v; }, 'One Euro min cutoff (Hz)');
  tune('smooth_rot', 'Head rotation smoothing (lower = smoother)', 0.05, 10, () => smoothRot.f.mc, (v) => { smoothRot.f.mc = v; }, 'One Euro min cutoff (Hz)');
  tune('smooth_pos', 'Head position smoothing (lower = smoother)', 0.05, 10, () => smoothPos.mc, (v) => { smoothPos.mc = v; }, 'One Euro min cutoff (Hz)');
  const V = 'View';
  osc.input('tLandmarks', 'view/points', 'Show landmark points', V);
  osc.input('tMesh', 'view/mesh_on_face', 'Show mesh on face', V);
  osc.input('tPanel', 'view/head', 'Show 3D head', V);
  osc.input('tMirror', 'view/mirror', 'Mirror', V);
  osc.input('tSide', 'view/panel', 'Show the control panel', V);
  const ov = (k, label, min, max, unit) => osc.add({address: `view/${k}`, label, group: V, type: 'float', min, max, unit,
    get: () => orbit[k], set: (v) => { orbit[k] = v; orbit.clamp(); orbit.kick(); }});
  ov('yaw', '3D view: turn', -180, 180, 'degrees'); ov('pitch', '3D view: tilt', -85, 85, 'degrees'); ov('zoom', '3D view: zoom', 0.35, 5);
  osc.add({address: 'view/turntable', label: '3D view: turntable', group: V, type: 'bool', get: () => !!orbit.turntable, set: (v) => { orbit.turntable = v; orbit.kick(); }});
  osc.add({address: 'view/reset', label: '3D view: reset camera', group: V, type: 'trigger', run: () => orbit.reset()});
  const S = 'Source';
  osc.button('btnCam', 'source/webcam', 'Start the webcam', S);
  osc.input('sampleSelect', 'source/sample_choice', 'Which sample video', S);
  osc.button('btnSample', 'source/sample', 'Play the sample video', S);
  const X = 'Export';
  osc.button('btnShot', 'export/image', 'Save an image', X);
  osc.input('stlHeight', 'export/stl_height', 'STL height (mm)', X, {type: 'float', min: 10, max: 1000});
  osc.input('stlBase', 'export/stl_base', 'STL base', X);
  osc.input('stlEyes', 'export/stl_eyes', 'STL eyes', X);
  osc.input('stlMouth', 'export/stl_mouth', 'STL mouth', X);
  osc.button('stlGo', 'export/stl', 'Export STL (downloads a file)', X);
  $('oscCount').textContent = `${osc.params.size} addresses`;
  $('oscMap').onclick = () => osc.download();
  osc.onMessage = (address, args, ok) => {
    const el = $('oscLast');
    el.textContent = `${ok ? '✓' : '✗ unknown'} ${address} ${args.map((a) => (typeof a === 'number' ? Math.round(a * 1000) / 1000 : a)).join(' ')}`;
    el.className = ok ? 'ostatus ok' : 'ostatus';
  };
}

function saveImage() {
  const out = document.createElement('canvas');
  const gl = $('glCanvas');
  out.width = gl.width; out.height = gl.height;
  const g = out.getContext('2d');
  const sr = stage.getBoundingClientRect(), vr = $('videoPane').getBoundingClientRect();
  const dpr = gl.width / sr.width;
  const vx = (vr.left - sr.left) * dpr, vy = (vr.top - sr.top) * dpr, vw = vr.width * dpr, vh = vr.height * dpr;
  g.fillStyle = '#0b0d10'; g.fillRect(0, 0, out.width, out.height);
  g.save();
  if ($('tMirror').checked) { g.translate(vx + vw, vy); g.scale(-1, 1); g.drawImage(frameCanvas, 0, 0, vw, vh); g.drawImage(lmCanvas, 0, 0, vw, vh); }
  else { g.drawImage(frameCanvas, vx, vy, vw, vh); g.drawImage(lmCanvas, vx, vy, vw, vh); }
  g.restore();
  g.drawImage(gl, 0, 0);
  const a = document.createElement('a');
  a.download = `gnm-face-${Date.now()}.png`; a.href = out.toDataURL('image/png'); a.click(); window.countDownload?.();
}

// --------------------------------------------------------------------------
async function main() {
  setupVersion(import.meta.url, 'gnm-face-tracker');
  try {
    if (!window.isSecureContext) throw new Error('This page must be opened over https (or localhost) to use the webcam.');
    const bufs = {};
    await Promise.all(Object.keys(files).map(async (k) => { bufs[k] = await fetchBuf(k); }));
    setupHead(bufs);
    fit.init();
    renderer.init($('glCanvas'));
    await initModel(bufs.tflite);
    $('iBackend').textContent = backendName;
    $('overlay').classList.add('hidden');
    $('btnCam').disabled = false; $('btnSample').disabled = false;
    applyToggles();
    buildPanel();
    initSTL();
    setupOsc();
    orbit.init();
    // idle 3D head before a source is started
    stage.style.setProperty('--ar', '16/9'); stage.style.setProperty('--arn', String(16 / 9));
    state.w = 1280; state.h = 720; fit.setCamera(1280, 720);
    renderer.resize(); renderer.clear(); draw(0.03, false, 0, 0);
    const auto = params.get('video');
    if (auto) { if ([...$('sampleSelect').options].some((o) => o.value === auto)) $('sampleSelect').value = auto; startSource(auto); }
  } catch (e) {
    console.error(e);
    showError(String(e.message || e));
  }
}
addEventListener('resize', () => { if (!state.running && renderer.gl) draw(0.03, false, 0, 0); });
main();
