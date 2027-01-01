# many-ocr in the browser

**[maxprain12.github.io/many-ocr](https://maxprain12.github.io/many-ocr/)**: choose a photo of a receipt or a PDF and get its digital twin: the text in its place, tables, pictures, Markdown and JSON. Nothing is uploaded: the reader runs in the tab.

| File | What it does |
|---|---|
| `engine.js` | the default mode of [many_ocr/engine.py](../many_ocr/engine.py) in plain JavaScript, with the same function names |
| `worker.js` | loads the four networks and reads away from the page |
| `twin.js` | from lines to a document: straightens the page, finds shop, date, tax number and total, rebuilds tables, checks the sums, cuts out pictures, writes Markdown, JSON and CSV. Rules and geometry, no network |
| `pdf.js`, `pdftext.js` | draws the pages of a PDF, and takes the text a page already has when it can be trusted |
| `pdf.js` | draws the pages of a PDF with PDF.js, loaded only when somebody opens one |
| `zip.js` | packs everything in one download |
| `app.js`, `words.js`, `index.html`, `style.css` | the page, in English and Spanish, with the brand of Many Agents |

The site is the branch `gh-pages`: these files, plus `lines`, `read_e`, `big_c` and `fix_a` from [many_ocr/models](../many_ocr/models) in `models/`, the sample photos, and `ort.wasm.bundle.min.mjs` with `ort-wasm-simd-threaded.wasm` from [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web) 1.31.1 (MIT) in `ort/`, [PDF.js](https://mozilla.github.io/pdf.js/) and [jsQR](https://github.com/cozmo/jsQR) (Apache 2.0) in `lib/`, and the font [Inter](https://rsms.me/inter/) (OFL) and the logo of Many Agents in `brand/`. To run it on your computer, serve that branch with any static server.

## The invoice portal

**[maxprain12.github.io/many-ocr/portal.html](https://maxprain12.github.io/many-ocr/portal.html)**: drop a `.zip`, PDFs or photos. Each invoice becomes a record (`many-ocr.invoice/1`) and the records fill a dashboard: total, base and tax, by month and by issuer. Every field is joined to its place on the page. What you correct is kept apart from what was read. Export to CSV, JSON or `.zip`.

| File | What it does |
|---|---|
| `portal.html`, `portal.js`, `portal.css`, `portal-words.js`, `theme.js` | the portal: queue, dashboard, review |
| `dto.js` | from a reading to a record: fields with their evidence, checks, reasons to review it, repeated invoices |
| `store.js` | saves records, readings and files in IndexedDB, in this browser |
| `unzip.js` | opens the `.zip` file by file, up to 80 MB each |

It uses IndexedDB and not cookies: a cookie holds about 4 KB and is sent to the server with every request. Clearing the data of the site deletes everything, and nothing passes from one browser to another. Every page under `maxprain12.github.io` shares that storage.

An invoice goes to review when a sum fails, a main field is missing or was read with doubts, or it is repeated. A repeated one is not added up twice.

**Tried only with invented invoices.** 24, drawn for this in seven designs. The rules were written looking at 12 of them; the other 12, in three other designs, were read once and then two faults were fixed, so their second column is no longer a clean test.

| Found and right | The 12 of the rules | The other 12, first time | After fixing two faults |
|---|---|---|---|
| Total, number, due date, base | 12 / 12 | 12 / 12 | 12 / 12 |
| Tax | 12 / 12 | 7 / 12 | 11 / 12 |
| Issuer | 12 / 12 | 8 / 12 | 8 / 12 |
| Customer | 12 / 12 | 8 / 12 | 8 / 12 |
| Lines, with quantity and amount | 39 / 40 | 31 / 42 | 31 / 42 |
| Some field wrong and no warning | 0 / 12 | 2 / 12 | 0 / 12 |

**Then thirty more, in thirty designs**, also invented: several tax rates, income tax withheld, discounts, one and two pages. The rules for base, tax and withholding were written looking at 15; the other 15 were counted once.

| Found and right, the 15 counted once | Rules of before | Rules of now |
|---|---|---|
| Total | 15 / 15 | 15 / 15 |
| Base | 10 / 15 | 15 / 15 |
| Tax | 11 / 15 | 15 / 15 |
| Number | 14 / 15 | 14 / 15 |
| Tax numbers, two each | 23 / 30 | 23 / 30 |
| Customer | 9 / 15 | 9 / 15 |
| Issuer | 7 / 15 | 7 / 15 |
| Complete lines | 126 / 140 | 131 / 140 |
| Invoices with everything right | 3 / 15 | 7 / 15 |
| Wrong and sent to review | 11 / 12 | 6 / 8 |

Names are the weak point: a customer without a label, a name and its tax number on one line, or a name on two lines. Two of those 15 came out wrong without a warning; with the rules of before it was one.

One design, with issuer and customer in a narrow side column, still mixes them up; those invoices go to review. There is no figure yet for real invoices.

## Does it read the same as the Python package?

Almost: the networks give the same numbers, and the straightened lines differ by one or two grey levels, because OpenCV and Pillow round in their own way. That changes a few doubtful letters, in both directions.

| Same pictures, both versions | 68 real receipts from Spain | 100 scanned receipts (SROIE, validation) |
|---|---|---|
| Lines with exactly the same text | 93.7 % | 96.0 % |
| Words (F1), browser minus Python | +0.04 ± 0.31 | +0.02 ± 0.13 |
| Amounts (F1), browser minus Python | −0.78 ± 0.40 | +0.08 ± 0.17 |
| Median time per page, one core of an i7-12700 | 0.87 s against 0.16 s | 1.24 s against 0.22 s |

Measured with many-ocr-19, which the page uses since 1 January 2027; the times are those of many-ocr-18, the same network. ± is one standard error over receipts. The browser was measured with the same WebAssembly file in Node, while the graphics card was training; a phone will be slower. The Spanish receipts are the ones from Spain in the training part of [Sr-Carlos/tickets-de-la-compra](https://huggingface.co/datasets/Sr-Carlos/tickets-de-la-compra) (photos of Open Prices, CC BY-SA 4.0): used to measure, never to train.

## Does it understand the receipt?

Counted with many-ocr-18. With many-ocr-19 only the half used to write the rules was counted again: no field went down (its totals, 82 of 92 both times). The invoice tables above are also from many-ocr-18.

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

## PDFs that already have their text

Since 1 January 2027 a page with its own text is not read: `pdftext.js` takes that text with its places, and the rest (twin, tables, fields) goes on as before. The page says where the text comes from and has a button to read it with many-ocr all the same. The JSON says it too, page by page (`read_by`).

A page goes to the reader when it has no text, a picture covers more than 30 % of it, its text is invisible, its letters have no known meaning, most of it is turned, or it is a form that was filled in. Words that leave no ink on the paper are left out.

Tried with the sample invoice and with six PDFs made for this: scanned, scanned with a hidden reading behind, one page of each kind, white words on white paper, letters without names, and a turned page. Each went where it should. In the thirty invented invoices above, taking the text gives the same fields as reading them, and one line more (266 of 275, before 265): on clean PDFs the reader was already right, and the faults that are left come from the rules, not from the letters. It has not been tried on real invoices.

## Limits

- The text of a PDF is taken as it is: a name that is drawn as a logo, or letters turned into outlines, are not in it. The button reads the page with many-ocr instead.
- It is built for receipts. Simple invoices work; long documents with several columns are not its job.

- Only the default mode, not `--accurate`.
- Photos above 16 megapixels are shrunk to that size, the most that phones allow.
- HEIC photos open only in browsers that can show them, such as Safari.
