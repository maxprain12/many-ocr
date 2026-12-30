// Reads pictures away from the page, so the page stays alive while it works.
// Everything it fetches comes from this same site; it never sends anything.
import * as ort from "./ort/ort.wasm.bundle.min.mjs";
import { Reader, FILES } from "./engine.js";

const WASM = "ort/ort-wasm-simd-threaded.wasm", SIZE = { [WASM]: 14848852, "models/lines.onnx": 1138090, "models/read_e.onnx": 1380969, "models/big_c.onnx": 1964420, "models/fix_a.onnx": 3883839 };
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

let turn = Promise.resolve();
onmessage = ({ data: { id, w, h, d } }) => {
  turn = turn.then(async () => {
    const r = await ready, t = performance.now();
    const page = await r.read({ w, h, d }, (i, n, box) => postMessage({ is: "line", id, i, n, box }));
    postMessage({ is: "page", id, page, ms: performance.now() - t });
  }).catch(e => postMessage({ is: "failed", id, why: String(e.message || e) }));
};
