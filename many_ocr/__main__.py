import argparse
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
        if a.out: (Path(a.out) / (f.stem + (".json" if a.json else ".txt"))).write_text(json.dumps(o, ensure_ascii=False, indent=1) if a.json else page.text + "\n", encoding="utf-8")
        elif a.json: all_.append(o)
        else: print((f"== {f.name}\n" if len(files) > 1 else "") + page.text)
    if all_: print(json.dumps(all_ if len(files) > 1 else all_[0], ensure_ascii=False, indent=1))
    return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
