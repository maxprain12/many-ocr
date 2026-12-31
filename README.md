# many-ocr

**Receipts and tickets to text on one CPU core, offline.** 20 MB with the models inside. No GPU, no PyTorch, no cloud.

**[Try it in your browser](https://maxprain12.github.io/many-ocr/)**: nothing to install, and the photo is not uploaded. For a folder of invoices, there is an [invoice portal](https://maxprain12.github.io/many-ocr/portal.html).

English | [Español](README_es.md)

![Whole pages: accuracy against time](docs/paginas.svg)

## Quick start

```
pip install "git+https://github.com/maxprain12/many-ocr"
many-ocr ticket.jpg
```

```python
import many_ocr
print(many_ocr.read("ticket.jpg").text)
```

Python 3.10 or later. More options (JSON with boxes, folders, decimal comma): [docs/uso.md](docs/uso.md). Packed versions: [Releases](https://github.com/maxprain12/many-ocr/releases).

## Results

Whole pages, exact words (F1), one core of an i7-12700. Rivals run with their factory settings.

| | many-ocr-19 (default) | PP-OCRv6 small | Tesseract 5 |
|---|---|---|---|
| Scanned receipts (SROIE, exam) | **92.8** | 88.1 | 74.2 |
| Photographs (CORD, exam) | 84.8 | 84.6 | 45.7 |
| 193 field photographs | 89.6 | **90.1** | 66.2 |
| 87 receipts from Spain, amounts | **97.7** | 97.2 | 63.1 |
| 87 receipts from Spain, all words | 93.2 | **96.1** | 70.5 |
| Median time per exam page | **0.16 s** | 3.2 s | 0.23 s |

**Where it loses.** On varied receipt photographs (WildReceipt) PP-OCRv6 small finds the text better (Hmean 74.1 against 72.0) and reads it better (84.6 % against 80.5 %); small pictures are our weakest point. It also reads more words right on receipts from Spain, and is well ahead on those of other countries (amounts, F1 82.8 against 73.1), where many-ocr-19 still mixes up commas and dots. On cropped lines of CORD, OCRia-nano-1.5 is ahead (85.8 % against 84.0 %). many-ocr has studied receipts of the same kind as SROIE, never CORD. It is built for receipts: do not expect the same on other documents, and check the amounts. All tables, and how to read them: [docs/resultados.md](docs/resultados.md).

The times, the field photographs, the WildReceipt figures and the two comparisons below were measured with many-ocr-18. many-ocr-19 is the same network, with one reader trained further on amounts with a decimal comma.

**Against a vision-language model.** PaddleOCR-VL-1.6, an open model of about a billion parameters, is 3.25 ± 1.09 points behind on the mean of three validation sets, and takes 66 s a page on one core against 0.13 s (9 pages). Much of that distance comes from pages where it repeats text without stopping; without them it ties on 800 pages of CORD. Tables and limits: [docs/modelo-grande.md](docs/modelo-grande.md) (in Spanish).

**Against the closest rival.** SumoOCR tiny (1.04 M parameters) is no slower than many-ocr on one core (median 126 ms against 129; mean 114 against 147) and reads worse: 5.38 ± 0.29 points fewer words on the mean of five validation sets. Both stay on the frontier. On that same mean PP-OCRv6 small reads 0.63 ± 0.25 points better than many-ocr and takes about 13 times longer. Tables and limits: [docs/sumoocr.md](docs/sumoocr.md) (in Spanish).

## Models

| Mode | Version | What it does |
|---|---|---|
| default | many-ocr-19 | line detector, small reader, bigger reader for doubtful lines, letter corrector |
| `--accurate` | many-ocr-16 | four readers and a vote; older and slower, and today it does not read better than the default |

Files, origin and checksums: [many_ocr/models/README.md](many_ocr/models/README.md).

## Repository

| Folder | What is inside |
|---|---|
| [many_ocr/](many_ocr) | the package that `pip` installs, with its models |
| [research/](research) | the code that made it: datasets, readers, correction, whole pages, studies |
| [benchmark/](benchmark) | our numbers and those of the rivals, and the exam of each version |
| [results/](results) | the numbers behind every table |
| [web/](web) | the version that runs in the browser |
| [tools/](tools) | `run.py` starts any script by name; packaging, charts and reports |
| [tests/](tests) | tests of the package |
| [docs/](docs) | guides, results and the log of every experiment (in Spanish) |

```
python tools/run.py                  # lists every script
python tools/run.py chart_pages      # runs one; the training recipes are in docs/reproducir.md
```

## Documentation

[Usage](docs/uso.md) · [Results](docs/resultados.md) · [The PP-OCRv6 tests on receipts](docs/validacion.md) · [Experiments, also the failed ones](docs/experimentos.md) · [Reproduce it](docs/reproducir.md) · [Data and licences](docs/datos.md) · [Field tests](docs/PRUEBAS.md) · [Log](docs/REGISTRO.md) · [Roadmap](docs/ROADMAP.md)

## Licence

Free for noncommercial use; **commercial use needs the author's permission** ([how to ask](COMMERCIAL.md)). Code and weights are under the [PolyForm Noncommercial License 1.0.0](LICENSE). Version 0.3.0 and everything before it came out under MIT and keeps it. The drawn training lines use texts from Wikipedia (CC BY-SA); every source is in [docs/datos.md](docs/datos.md).
