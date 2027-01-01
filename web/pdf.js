// PDF pages as pictures, with PDF.js. Loaded only when somebody opens a PDF; everything comes from this same site.
import * as lib from "./lib/pdf/pdf.min.mjs";
import { layer } from "./pdftext.js";
const at = f => new URL(`lib/pdf/${f}`, import.meta.url).href;
lib.GlobalWorkerOptions.workerSrc = at("pdf.worker.min.mjs");

const scaled = p => { const v = p.getViewport({ scale: 1 }), long = Math.max(v.width, v.height), short = Math.min(v.width, v.height); return p.getViewport({ scale: Math.min(Math.max(2200 / long, 900 / short), Math.sqrt(16e6 / (v.width * v.height))) }); };

/** -> { count, draw(n) -> canvas, text(n, grey of that canvas) -> { page } or { why } }. The long side is about 200 dots per inch on A4 */
export async function open(bytes, away) {      // away: it goes on drawing when the tab is not in front
  const task = lib.getDocument({ data: bytes, wasmUrl: at("wasm/"), standardFontDataUrl: at("fonts/"), enableXfa: false }), doc = await task.promise;
  return {
    count: doc.numPages, close: () => task.destroy(),
    async draw(n) {
      const p = await doc.getPage(n), w = scaled(p);
      const c = document.createElement("canvas"); c.width = Math.round(w.width); c.height = Math.round(w.height); await p.render({ canvas: c, viewport: w, background: "#fff", intent: away ? "print" : "display" }).promise; p.cleanup(); return c;
    },
    async text(n, g) { try { const p = await doc.getPage(n); return await layer(p, scaled(p), g, lib); } catch { return { why: "none" }; } },
  };
}
