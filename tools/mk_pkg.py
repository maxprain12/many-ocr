"""Writes the installable package next to the research scripts: model files under plain names, command line, pyproject."""
import hashlib, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT; P = OUT / "many_ocr"; M = P / "models"; M.mkdir(parents=True, exist_ok=True)
MODELS = dict(lines="det2", read_a="pb_10_q8", read_b="hz_11_q8", read_c="pf_10_q8", read_d="hy_11_q8", read_e="cm_11_q8", big_a="pb_b_q8", big_b="pf_b_q8", big_c="gx_b_q8", fix_a="pb_diff_s0", fix_b="pf_diff_s0")
for a, b in MODELS.items(): shutil.copyfile(ROOT / f"onnx/{b}.onnx", M / f"{a}.onnx")
(M / "README.md").write_text("Trained weights of many-ocr-19 (fast: lines, read_e, big_c, fix_a) and many-ocr-16 (accurate: all but read_e and big_c), under the PolyForm Noncommercial License 1.0.0 like the code (up to version 0.3.0, MIT). Trained on SROIE and CORU / ReceiptSense (both CC BY 4.0) and on synthetic lines; read_e also on lines with a decimal comma of the Portuguese invoices and receipts of Cruz and Castelli ([1](https://zenodo.org/records/7213544), [2](https://zenodo.org/records/6371710), CC BY 4.0) and on amounts of the first two whose decimal dot was redrawn as a comma; CORD was never trained on.\n\nThe synthetic lines of many-ocr-19 and many-ocr-16 (and of many-ocr-12, the fast mode until version 0.2.0) were drawn with texts from [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), which are licensed [CC BY-SA](https://en.wikipedia.org/wiki/Wikipedia:Copyrights).\n\n| File | Research name | SHA-256 |\n|---|---|---|\n" + "".join(f"| {a}.onnx | {b} | {hashlib.sha256((M / f'{a}.onnx').read_bytes()).hexdigest()} |\n" for a, b in MODELS.items()), encoding="utf-8", newline="\n")
(P / "__init__.py").write_text('''"""many-ocr: receipts and tickets to text on one CPU core, offline."""
from .engine import Line, Page, Reader

__version__ = "0.4.0"
__all__ = ["Line", "Page", "Reader", "read"]
_readers = {}


def read(picture, mode="fast"):
    """One call: many_ocr.read("ticket.jpg").text"""
    if mode not in _readers: _readers[mode] = Reader(mode)
    return _readers[mode].read(picture)
''', encoding="utf-8", newline="\n")
(P / "__main__.py").write_text('''import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__

KINDS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def draw(path, page, out):
    """The picture with a box on every line: green = printed, orange = found but too doubtful."""
    from PIL import Image, ImageDraw, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); d = ImageDraw.Draw(im); w = max(2, max(im.size) // 600)
    for lines, c in ((page.lines, (0, 160, 90)), (page.doubtful, (240, 130, 0))):
        for l in lines: d.line([tuple(p) for p in l.box] + [tuple(l.box[0])], fill=c, width=w)
    im.save(out)


def main(argv=None):
    a = argparse.ArgumentParser(prog="many-ocr", description="Reads receipts and tickets on one CPU core, offline.")
    a.add_argument("pictures", nargs="+", help="photos or scans, or folders with them")
    a.add_argument("--accurate", action="store_true", help="many-ocr-16: four readers and a vote, slower; in our tests the fast mode now reads as well or better")
    a.add_argument("--json", action="store_true", help="text, confidence and box of every line")
    a.add_argument("--out", metavar="FOLDER", help="write one file per picture instead of printing")
    a.add_argument("--draw", metavar="FOLDER", help="also save each picture with the lines it found")
    a.add_argument("--no-turn", action="store_true", help="do not look for pictures lying on their side or upside down")
    a.add_argument("--decimal", choices=["auto", ",", ".", "as-read"], default="auto", help="sign before the cents: auto follows the majority of the receipt; for Spanish tickets use ,")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--version", action="version", version=__version__)
    a = a.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    from .engine import Reader
    files = []
    for p in map(Path, a.pictures): files += sorted(f for f in p.iterdir() if f.suffix.lower() in KINDS) if p.is_dir() else [p]
    if not files: print("many-ocr: no pictures there", file=sys.stderr); return 1
    r = Reader("accurate" if a.accurate else "fast", a.threads, not a.no_turn, a.decimal); bad = 0; all_ = []
    for d in (a.out, a.draw):
        if d: Path(d).mkdir(parents=True, exist_ok=True)
    for f in files:
        try: t = time.perf_counter(); page = r.read(f); ms = 1000 * (time.perf_counter() - t)
        except Exception as e: print(f"many-ocr: {f}: {e}", file=sys.stderr); bad += 1; continue
        if a.draw: draw(f, page, Path(a.draw) / (f.stem + ".png"))
        o = dict(file=f.name, ms=round(ms), **page.to_dict())
        if a.out: (Path(a.out) / (f.stem + (".json" if a.json else ".txt"))).write_text(json.dumps(o, ensure_ascii=False, indent=1) if a.json else page.text + "\\n", encoding="utf-8")
        elif a.json: all_.append(o)
        else: print((f"== {f.name}\\n" if len(files) > 1 else "") + page.text)
    if all_: print(json.dumps(all_ if len(files) > 1 else all_[0], ensure_ascii=False, indent=1))
    return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
''', encoding="utf-8", newline="\n")
(OUT / "pyproject.toml").write_text('''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "many-ocr"
version = "0.4.0"
description = "Receipts and tickets to text on one CPU core, offline"
readme = "README.md"
requires-python = ">=3.10"
license = { text = "PolyForm-Noncommercial-1.0.0" }
dependencies = ["numpy>=1.26", "onnxruntime>=1.18", "opencv-python-headless>=4.8", "pillow>=10", "rapidfuzz>=3.6"]

[project.urls]
Repository = "https://github.com/maxprain12/many-ocr"

[project.scripts]
many-ocr = "many_ocr.__main__:main"

[tool.setuptools]
packages = ["many_ocr"]

[tool.setuptools.package-data]
many_ocr = ["models/*.onnx", "models/README.md"]
''', encoding="utf-8", newline="\n")
(OUT / "tests").mkdir(exist_ok=True)
(OUT / "tests/test_same.py").write_text('''"""The package must read exactly what the research scripts read.   python tools/run.py test_same   (needs the data; 160 validation receipts, no exam page)
Compares many_ocr with team.py long19 / shk+ under OCR_QUANT=q8, line by line, in the detector's own order."""
import os, sys
from multiprocessing import Pool
from pathlib import Path
os.environ["OCR_QUANT"] = "q8"; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def job(lo):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import team
    from bench import sess
    from detect import Detect
    from many_ocr import Reader
    from many_ocr.engine import DROP, detect
    from page_eval import grey
    from pages import pages
    d = Detect(sess("det2")); T = team.make(["long19", "shk+"]); R = {"long19": Reader("fast"), "shk+": Reader("accurate")}; o = []
    for _, im, _ in pages("val")[lo:lo + 20]:
        g = grey(im); a = team.read(im, d, T)
        for n, r in R.items():
            b = [r.line(g, q) for q in detect(r.det, g)]; b = [x[0] for x in b if x and x[1] > DROP]; o.append((n, len(b), a[n] == b))
    return o


if __name__ == "__main__":
    with Pool(8) as p: R = [x for v in p.map(job, range(0, 160, 20)) for x in v]
    for n in ("long19", "shk+"): v = [x for x in R if x[0] == n]; print(n, "receipts", len(v), "lines", sum(x[1] for x in v), "identical receipts", sum(x[2] for x in v))
    assert all(x[2] for x in R); print("SAMEDONE")
''', encoding="utf-8", newline="\n")
print("bytes", sum(f.stat().st_size for f in M.glob("*.onnx")))
