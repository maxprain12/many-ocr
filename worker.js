// Reads pictures away from the page, so the page stays alive while it works.
// Everything it fetches comes from this same site; it never sends anything.
import * as ort from "./ort/ort.wasm.bundle.min.mjs";
import "./lib/jsQR.js";
import { Reader, FILES } from "./engine.js";
import { pictures } from "./twin.js";

const WASM = "ort/ort-wasm-simd-threaded.wasm", SIZE = { [WASM]: 14848852, "models/lines.onnx": 1138090, "models/read_e.onnx": 1380974, "models/big_c.onnx": 1964420, "models/fix_a.onnx": 3883839 };
const total = Object.values(SIZE).reduce((a, b) => a + b); let got = 0;

async function get(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const o = [], s = r.body.getReader(); let n = 0;
  for (;;) { const { done, value } = await s.read(); if (done) break; o.push(value); n += value.length; got += value.length; postMessage({ is: "loading", part: Math.min(1, got / total) }); }
  const a = new Uint8Array(n); n = 0; for (const v of o) { a.set(v, n); n += v.length; } return a;
}

const ready = (async () => {
  const [wasm, ...nets] = await Promise.all([get(WASM), ...Object.values(FILES).map(f => get("models/" + f))]), by = Object.fromEntries(Object.values(FILES).map((f, i) => [f, nets[i]]));
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm; const r = await Reader.load(ort, f => by[f]); postMessage({ is: "ready" }); return r;
})();
ready.catch(e => postMessage({ is: "broken", why: String(e.message || e) }));

/** The QR code of the page, if it has one: where it is and what it says */
function code(g) {
  const z = Math.max(1, Math.max(g.w, g.h) / 1500), w = Math.floor(g.w / z), h = Math.floor(g.h / z), d = new Uint8ClampedArray(w * h * 4);
  for (let y = 0, n = 0; y < h; y++) for (let x = 0; x < w; x++, n += 4) { let s = 0, k = 0; for (let Y = Math.floor(y * z); Y < Math.min(g.h, (y + 1) * z); Y++) for (let X = Math.floor(x * z); X < Math.min(g.w, (x + 1) * z); X++) { s += g.d[Y * g.w + X]; k++; } d[n] = d[n + 1] = d[n + 2] = s / k; d[n + 3] = 255; }
  const q = self.jsQR(d, w, h, { inversionAttempts: "dontInvert" }); if (!q || !q.data) return null; const P = [q.location.topLeftCorner, q.location.topRightCorner, q.location.bottomRightCorner, q.location.bottomLeftCorner], X = P.map(p => p.x * z), Y = P.map(p => p.y * z), m = (Math.max(...X) - Math.min(...X)) * .04;
  return { x0: Math.max(0, Math.min(...X) - m), y0: Math.max(0, Math.min(...Y) - m), x1: Math.min(g.w, Math.max(...X) + m), y1: Math.min(g.h, Math.max(...Y) + m), kind: "qr", data: q.data };
}

let turn = Promise.resolve();
onmessage = ({ data: { id, w, h, d, known } }) => {               // known: the lines a PDF already had; then only the pictures are looked for
  turn = turn.then(async () => {
    const r = known || await ready, t = performance.now();
    const page = known || await r.read({ w, h, d }, (i, n, box) => postMessage({ is: "line", id, i, n, box }));
    const ms = performance.now() - t, q = code({ w, h, d }), P = pictures({ w, h, d }, page.lines).map(p => ({ ...p, kind: "picture" })).filter(p => !q || Math.min(p.x1, q.x1) - Math.max(p.x0, q.x0) < .3 * (p.x1 - p.x0) || Math.min(p.y1, q.y1) - Math.max(p.y0, q.y0) < .3 * (p.y1 - p.y0)); if (q) P.push(q);
    postMessage({ is: "page", id, page, pics: P.sort((a, b) => a.y0 - b.y0), ms });
  }).catch(e => postMessage({ is: "failed", id, why: String(e.message || e) }));
};
