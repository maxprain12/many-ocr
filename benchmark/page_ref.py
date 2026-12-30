"""Rivals on WHOLE pages (run with .venv-ref). Saves, per page: PP-OCR's detector boxes (control for our detector) and the text of complete systems.
  page_ref.py val|test|photo [IMAGE]      one pinned core; ms are only valid with the machine otherwise idle."""
import ctypes, io, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); src = (ROOT / "benchmark/engines_real.py").read_text(encoding="utf-8")
split = sys.argv[1]; sys.argv = sys.argv[:1] + sys.argv[2:]; argv = sys.argv; sys.argv = argv[:1]
g = {"__file__": str(ROOT / "benchmark/engines_real.py"), "__name__": "x"}; exec(src.split("key = lambda")[0], g)
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
from pages import pages


def rapid(v, m, l, text=True):
    e = RapidOCR(params={"Det.ocr_version": OCRVersion[v], "Det.model_type": ModelType[m], "Rec.ocr_version": OCRVersion[v], "Rec.model_type": ModelType[m], "Rec.lang_type": LangRec[l],
                         "EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error"})
    def f(a):
        r = e(np.ascontiguousarray(a[..., ::-1]), use_det=True, use_cls=False, use_rec=text)
        return (([] if r.txts is None else list(r.txts)), []) if text else ([], [] if r.boxes is None else np.asarray(r.boxes, float).round(1).tolist())
    return f


def tess():
    t = g["Tess"](); t.l.TessBaseAPISetPageSegMode(t.a, 3)
    from PIL import Image
    return lambda a: (t(np.asarray(Image.fromarray(a).convert("L"))).split("\n"), [])


P = pages(split, argv[1:]); f0 = ROOT / f"results_page_ref_{split}.json"; res = {}
if os.environ.get("EVERY"): P = P[::int(os.environ["EVERY"])]; f0 = ROOT / f"results_page_ms_{split}.json"          # clean timing on a subset
mk = {"PP-OCRv6 small": lambda: rapid("PPOCRV6", "SMALL", "CH"), "PP-OCRv6 tiny": lambda: rapid("PPOCRV6", "TINY", "CH"), "Tesseract 5": tess,
      "det PP-OCRv6 small": lambda: rapid("PPOCRV6", "SMALL", "CH", False), "det PP-OCRv6 tiny": lambda: rapid("PPOCRV6", "TINY", "CH", False)}
for n, f in mk.items():
    try: f = f()
    except Exception as e: print(n, "SKIP", repr(e)[:200], flush=True); continue
    f(P[0][1]); T, B, ms = [], [], []
    for _, a, _ in P: t = time.perf_counter(); x, b = f(a); ms.append(1000 * (time.perf_counter() - t)); T.append(x); B.append(b)
    res[n] = dict(text=T, boxes=B, ms=ms); print(n, "median ms", round(float(np.median(ms))), "lines", sum(map(len, T)), "boxes", sum(map(len, B)), flush=True)
f0.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8"); print("REFDONE")
