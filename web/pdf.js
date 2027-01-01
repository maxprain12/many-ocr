// PDF pages as pictures, with PDF.js. Loaded only when somebody opens a PDF; everything comes from this same site.
import * as lib from "./lib/pdf/pdf.min.mjs";
const at = f => new URL(`lib/pdf/${f}`, import.meta.url).href;
lib.GlobalWorkerOptions.workerSrc = at("pdf.worker.min.mjs");

/** -> { count, draw(n) -> canvas }. The long side is about 200 dots per inch on A4 */
export async function open(bytes, away) {      // away: it goes on drawing when the tab is not in front
  const task = lib.getDocument({ data: bytes, wasmUrl: at("wasm/"), standardFontDataUrl: at("fonts/"), enableXfa: false }), doc = await task.promise;
  return {
    count: doc.numPages, close: () => task.destroy(),
    async draw(n) {
      const p = await doc.getPage(n), v = p.getViewport({ scale: 1 }), long = Math.max(v.width, v.height), short = Math.min(v.width, v.height), z = Math.min(Math.max(2200 / long, 900 / short), Math.sqrt(16e6 / (v.width * v.height))), w = p.getViewport({ scale: z });
      const c = document.createElement("canvas"); c.width = Math.round(w.width); c.height = Math.round(w.height); await p.render({ canvas: c, viewport: w, background: "#fff", intent: away ? "print" : "display" }).promise; p.cleanup(); return c;
    },
  };
}
