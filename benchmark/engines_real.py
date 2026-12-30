"""Reference OCR engines on REAL receipt lines (native-resolution crops of real.py), batch 1, one pinned logical core.
SROIE labels are all capitals, so SROIE is scored ignoring case for every system; CORD is scored exactly."""
import ctypes, json, os, sys, time, unicodedata
from pathlib import Path
os.environ["OMP_THREAD_LIMIT"] = "1"
import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "tools/mamba/envs/tess"
N = int(sys.argv[1]) if len(sys.argv) > 1 else None
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""
k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
print("pinned", bool(k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))), flush=True)
z = np.load(ROOT / "data/real_test.npz"); sh = z["shape"].astype(np.int64); o = np.r_[0, np.cumsum(sh.prod(1))]; pix = z["pix"]
G = [pix[o[i]:o[i + 1]].reshape(sh[i]) for i in range(len(sh))]; ys = [str(t) for t in z["text"]]; src = z["src"]
loose = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c) and not c.isspace())


class Tess:
    """Tesseract 5 LSTM through its C API, so process start-up is not charged to it."""
    def __init__(s):
        b = ENV / "Library/bin"; s.h = os.add_dll_directory(str(b))
        os.environ["PATH"] = str(b) + ";" + os.environ["PATH"]
        s.l = l = ctypes.CDLL(str(sorted(b.glob("*tesseract*.dll"))[0])); V, C, I = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        l.TessVersion.restype = C; s.version = l.TessVersion().decode()
        l.TessBaseAPICreate.restype = V
        l.TessBaseAPIInit2.argtypes = [V, C, C, I]; l.TessBaseAPISetPageSegMode.argtypes = [V, I]
        l.TessBaseAPISetImage.argtypes = [V, C, I, I, I, I]; l.TessBaseAPISetSourceResolution.argtypes = [V, I]
        l.TessBaseAPIGetUTF8Text.argtypes = [V]; l.TessBaseAPIGetUTF8Text.restype = V; l.TessDeleteText.argtypes = [V]
        s.a = l.TessBaseAPICreate()
        assert l.TessBaseAPIInit2(s.a, str(ENV / "share/tessdata").encode(), b"spa+eng", 1) == 0, "tesseract init"
        l.TessBaseAPISetPageSegMode(s.a, 7)                            # single text line

    def __call__(s, g):
        g = np.pad(g, 10, constant_values=int(np.median(g)))           # Tesseract wants a margin around the line
        s.l.TessBaseAPISetImage(s.a, g.tobytes(), g.shape[1], g.shape[0], 1, g.shape[1]); s.l.TessBaseAPISetSourceResolution(s.a, 200)
        p = s.l.TessBaseAPIGetUTF8Text(s.a)
        if not p: return ""
        t = ctypes.string_at(p).decode("utf-8", "replace").strip(); s.l.TessDeleteText(p)
        return t


def paddle(v, m, l):
    e = RapidOCR(params={"Rec.ocr_version": OCRVersion[v], "Rec.model_type": ModelType[m], "Rec.lang_type": LangRec[l],
                         "EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                         "Global.log_level": "error", "Global.text_score": 0.0})
    def f(g):
        r = e(np.repeat(g[..., None], 3, 2), use_det=False, use_cls=False, use_rec=True)
        return r.txts[0] if r.txts else ""
    return f


def up(f, h=48):
    """Tesseract reads small crops better when enlarged; the resize is charged to it."""
    from PIL import Image
    def g(a): return f(np.asarray(Image.fromarray(a).resize((max(8, round(a.shape[1] * h / a.shape[0])), h), Image.BILINEAR)) if a.shape[0] < h else a)
    return g


key = lambda s, k: s.upper() if k == "sroie" else s
res = {}; f0 = ROOT / "results_real_ref.json"
for n, mk in {"Tesseract 5 spa+eng": lambda: Tess(), "Tesseract 5 spa+eng (x48)": lambda: up(Tess()), "PP-OCRv6 tiny": lambda: paddle("PPOCRV6", "TINY", "CH"),
              "PP-OCRv6 small": lambda: paddle("PPOCRV6", "SMALL", "CH"), "PP-OCRv5 latin mobile": lambda: paddle("PPOCRV5", "MOBILE", "LATIN")}.items():
    f = mk(); [f(g) for g in G[:30]]
    out, t = [], []
    for g in G:
        a = time.perf_counter(); out.append(f(g)); t.append(1000 * (time.perf_counter() - a))
    res[n] = dict(ms_mean=float(np.mean(t)), ms_p90=float(np.quantile(t, .9)))
    for s in ("sroie", "cord"):
        i = np.flatnonzero(src == s); ed = np.array([Levenshtein.distance(key(out[j].strip(), s), key(ys[j], s)) for j in i])
        res[n][s] = dict(line_acc=100 * float((ed == 0).mean()), cer=100 * float(ed.sum()) / sum(len(ys[j]) for j in i), n=len(i))
    res[n]["out"] = out
    print(n, {k: v for k, v in res[n].items() if k != "out"}, flush=True)
    f0.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
print("DONE", flush=True)
