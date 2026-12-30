"""The engines of others on the 3,000 Turkish pieces kept apart by turk.py, as they come (run with .venv-ref). Only what they read counts: the times are not kept, the machine may be busy."""
import io, json, os, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SET = os.environ.get("TURKSET", "turk_test.json"); ROOT = Path(__file__).resolve().parents[1]; src = (ROOT / "benchmark/engines_real.py").read_text(encoding="utf-8"); sys.argv = sys.argv[:1]
g = {"__file__": str(ROOT / "benchmark/engines_real.py"), "__name__": "x"}; exec(src.split("key = lambda")[0], g)
z = zipfile.ZipFile(ROOT.parent / "turk" / "repo.zip"); T = json.load(open(ROOT / SET, encoding="utf-8"))
X = [np.asarray(Image.open(io.BytesIO(z.read("Receipt-Dataset-main/OCR Dataset/" + n))).convert("L"), np.uint8) for n, _ in T]; R = {}
for n, mk in {"Tesseract-5": lambda: g["up"](g["Tess"]()), "PP-OCRv6-tiny": lambda: g["paddle"]("PPOCRV6", "TINY", "CH"), "PP-OCRv6-small": lambda: g["paddle"]("PPOCRV6", "SMALL", "CH"),
              "PP-OCRv5-latin": lambda: g["paddle"]("PPOCRV5", "MOBILE", "LATIN")}.items():
    f = mk(); R[n] = [f(x) for x in X]; print(n, round(100 * float(np.mean([a.strip() == t for a, (_, t) in zip(R[n], T)])), 2), flush=True)
    json.dump(R, open(ROOT / ("results_turk_ref_val.json" if "val" in SET else "results_turk_ref.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("TURKREF")
