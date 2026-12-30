# many-ocr in the browser

**[maxprain12.github.io/many-ocr](https://maxprain12.github.io/many-ocr/)**: choose a photo of a receipt and get its text. The photo is not uploaded: the reader runs in the tab.

| File | What it does |
|---|---|
| `engine.js` | the default mode of [many_ocr/engine.py](../many_ocr/engine.py) in plain JavaScript, with the same function names |
| `worker.js` | loads the four networks and reads away from the page |
| `app.js`, `index.html`, `style.css` | the page, in English and Spanish |

The site is the branch `gh-pages`: these files, plus `lines`, `read_e`, `big_c` and `fix_a` from [many_ocr/models](../many_ocr/models) in `models/`, the sample photos, and `ort.wasm.bundle.min.mjs` with `ort-wasm-simd-threaded.wasm` from [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web) 1.31.1 (MIT) in `ort/`. To run it on your computer, serve that branch with any static server.

## Does it read the same as the Python package?

Almost: the networks give the same numbers, and the straightened lines differ by one or two grey levels, because OpenCV and Pillow round in their own way. That changes a few doubtful letters, in both directions.

| Same pictures, both versions | 68 real receipts from Spain | 100 scanned receipts (SROIE, validation) |
|---|---|---|
| Lines with exactly the same text | 93.5 % | 95.7 % |
| Words (F1), browser minus Python | +0.11 ± 0.28 | +0.20 ± 0.13 |
| Amounts (F1), browser minus Python | −0.22 ± 0.73 | −0.08 ± 0.17 |
| Median time per page, one core of an i7-12700 | 0.87 s against 0.16 s | 1.24 s against 0.22 s |

± is one standard error over receipts. The browser was measured with the same WebAssembly file in Node, while the graphics card was training; a phone will be slower. The Spanish receipts are the ones from Spain in the training part of [Sr-Carlos/tickets-de-la-compra](https://huggingface.co/datasets/Sr-Carlos/tickets-de-la-compra) (photos of Open Prices, CC BY-SA 4.0): used to measure, never to train.

## Limits

- Only the default mode, not `--accurate`.
- Photos above 16 megapixels are shrunk to that size, the most that phones allow.
- HEIC photos open only in browsers that can show them, such as Safari.
