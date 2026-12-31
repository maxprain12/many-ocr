# many-ocr in the browser

**[maxprain12.github.io/many-ocr](https://maxprain12.github.io/many-ocr/)**: choose a photo of a receipt or a PDF and get its digital twin: the text in its place, tables, pictures, Markdown and JSON. Nothing is uploaded: the reader runs in the tab.

| File | What it does |
|---|---|
| `engine.js` | the default mode of [many_ocr/engine.py](../many_ocr/engine.py) in plain JavaScript, with the same function names |
| `worker.js` | loads the four networks and reads away from the page |
| `twin.js` | from lines to a document: straightens the page, finds shop, date, tax number and total, rebuilds tables, checks the sums, cuts out pictures, writes Markdown, JSON and CSV. Rules and geometry, no network |
| `pdf.js` | draws the pages of a PDF with PDF.js, loaded only when somebody opens one |
| `zip.js` | packs everything in one download |
| `app.js`, `words.js`, `index.html`, `style.css` | the page, in English and Spanish, with the brand of Many Agents |

The site is the branch `gh-pages`: these files, plus `lines`, `read_e`, `big_c` and `fix_a` from [many_ocr/models](../many_ocr/models) in `models/`, the sample photos, and `ort.wasm.bundle.min.mjs` with `ort-wasm-simd-threaded.wasm` from [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web) 1.31.1 (MIT) in `ort/`, [PDF.js](https://mozilla.github.io/pdf.js/) and [jsQR](https://github.com/cozmo/jsQR) (Apache 2.0) in `lib/`, and the font [Inter](https://rsms.me/inter/) (OFL) and the logo of Many Agents in `brand/`. To run it on your computer, serve that branch with any static server.

## Does it read the same as the Python package?

Almost: the networks give the same numbers, and the straightened lines differ by one or two grey levels, because OpenCV and Pillow round in their own way. That changes a few doubtful letters, in both directions.

| Same pictures, both versions | 68 real receipts from Spain | 100 scanned receipts (SROIE, validation) |
|---|---|---|
| Lines with exactly the same text | 93.5 % | 95.7 % |
| Words (F1), browser minus Python | +0.11 ± 0.28 | +0.20 ± 0.13 |
| Amounts (F1), browser minus Python | −0.22 ± 0.73 | −0.08 ± 0.17 |
| Median time per page, one core of an i7-12700 | 0.87 s against 0.16 s | 1.24 s against 0.22 s |

± is one standard error over receipts. The browser was measured with the same WebAssembly file in Node, while the graphics card was training; a phone will be slower. The Spanish receipts are the ones from Spain in the training part of [Sr-Carlos/tickets-de-la-compra](https://huggingface.co/datasets/Sr-Carlos/tickets-de-la-compra) (photos of Open Prices, CC BY-SA 4.0): used to measure, never to train.

## Does it understand the receipt?

228 validation receipts: 60 of SROIE, 100 of CORD and 68 from Spain. The rules of `twin.js` were written looking only at half of them; this is the other half. No exam was opened.

| Found and right | SROIE | CORD | Both |
|---|---|---|---|
| Total | 25 / 30 | 44 / 48 | 69 / 78 |
| Date | 29 / 30 | | |
| Shop | 27 / 30 | | |
| Items, name and price together | | 105 / 125 | |

- In the receipts from Spain only 9 of that half have a known total, and 8 were right. Many of those photos are cut, so their sums rarely add up.
- When the sums of a receipt matched, its total was right in 88 of 92 checks. It is a good sign, not a guarantee.
- Every line that was read goes to exactly one block: nothing is lost on the way.
- Pictures and PDF have only been tried on a few documents; they have no figure yet.

## Limits

- PDF pages are read as pictures, even when the PDF already has its own text.
- It is built for receipts. Simple invoices work; long documents with several columns are not its job.

- Only the default mode, not `--accurate`.
- Photos above 16 megapixels are shrunk to that size, the most that phones allow.
- HEIC photos open only in browsers that can show them, such as Safari.
