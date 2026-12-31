"""Field test of the installable package on photographs that no version was trained, tuned or chosen on, against the same rivals.
  python tools/run.py field ours|rivals SET             text of every picture, 8 processes          -> results_field_SET_{ours,rivals}.json   (rivals: .venv-ref)
  python tools/run.py field ms|msref SET                one pinned core, machine idle, every 6th picture
  python tools/run.py field show SET                    table, paired bootstrap over receipts, results/field_SET.csv
SETS: srd     193 hand-held photos of US restaurant receipts with their whole text (Auad et al., SIBGRAPI 2024, zenodo.org/records/13688441, CC BY 4.0)
      es      200 generated Spanish tickets, printed and photographed by es_tickets.py
      wear    the first 64 receipts of srd under 14 kinds of bad photograph; wear2, the next 64, kept unseen until the fixes were done
Score: words of the receipt, exact (capitals and accents count), order ignored; and amounts, the words with two decimals."""
import csv, json, os, re, sys, time, unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; SRD, ES = ROOT.parent / "srd-raw", ROOT / "data/es"
MONEY = re.compile(r"^[-(]?[$€]?-?\d{1,3}(?:[.,]?\d{3})*[.,]\d\d[)€]?$")
WEAR = ["as it is", "tilt 5", "tilt 10", "tilt 20", "turn 90", "turn 180", "turn 270", "half size", "third size", "blur", "shake", "dark", "jpeg 15", "shadow"]
NAMES = {"fast": "many-ocr-19", "accurate": "many-ocr-16"}


def files(s):
    if s == "es": return sorted(ES.glob("*.jpg"))
    F = sorted(SRD.glob("*.jpg")); F = [f for f in F if (SRD / "Labels" / (f.stem + ".txt")).exists()]
    return F[:64] if s == "wear" else F[64:128] if s == "wear2" else F


def truth(f):
    t = (f.with_suffix(".txt") if f.parent == ES else SRD / "Labels" / (f.stem + ".txt")).read_bytes()
    try: t = t.decode("utf-8")
    except UnicodeDecodeError: t = t.decode("cp1252", "replace")                    # one label of srd
    return unicodedata.normalize("NFC", t.replace("\ufeff", "")).split()


def spoil(a, how, seed=0):
    import cv2
    H, W = a.shape[:2]; r = np.random.default_rng(seed); k = max(H, W) / 1000
    if how.startswith("tilt"):
        t = float(how[5:]) * (1 if seed % 2 else -1); M = cv2.getRotationMatrix2D((W / 2, H / 2), t, 1); c, s = abs(M[0, 0]), abs(M[0, 1]); w, h = int(H * s + W * c), int(H * c + W * s); M[:, 2] += [w / 2 - W / 2, h / 2 - H / 2]
        return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(90, 90, 90))
    if how.startswith("turn"): return np.ascontiguousarray(np.rot90(a, int(how[5:]) // 90))
    if how in ("half size", "third size"): z = 1 / 2 if how == "half size" else 1 / 3; return cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    if how == "blur": return cv2.GaussianBlur(a, (0, 0), 1.5 * k)
    if how == "shake": n = max(3, int(7 * k)); q = np.zeros((n, n), np.float32); q[n // 2] = 1 / n; M = cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), float(r.uniform(0, 180)), 1); q = cv2.warpAffine(q, M, (n, n)); return cv2.filter2D(a, -1, q / q.sum())
    if how == "dark": return np.clip(a * .25 + r.normal(0, 6, a.shape), 0, 255).astype(np.uint8)
    if how == "jpeg 15": return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], 1)
    if how == "shadow": x = np.linspace(-1, 1, W)[None] * np.cos(seed) + np.linspace(-1, 1, H)[:, None] * np.sin(seed); return (a * (.3 + .7 / (1 + np.exp(-12 * x)))[..., None]).astype(np.uint8)
    return a


def jobs(s):
    n = len(files(s)); return [(s, i, h) for h in (WEAR if s.startswith("wear") else WEAR[:1]) for i in range(0, n, 8)]


def pictures(s, lo, how):
    from PIL import Image, ImageOps
    for i, f in enumerate(files(s)[lo:lo + 8]): yield f.name, how, spoil(np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), how, lo + i)


def ours(a):
    import cv2; cv2.setNumThreads(1)
    Reader = __import__(os.environ.get("FIELD_PKG", "many_ocr")).Reader                 # another copy of the package, to compare
    R = {m: Reader(m) for m in NAMES}; o = []
    for f, how, im in pictures(*a):
        p = {m: r.read(im) for m, r in R.items()}; o.append(dict(file=f, how=how, turned=p["fast"].turned, read={NAMES[m]: [l.text for l in q.lines] for m, q in p.items()}))
    return o


def engines(cls):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    src = (ROOT / "benchmark/page_ref.py").read_text(encoding="utf-8").split("P = pages(split")[0]; sys.path.insert(0, str(ROOT)); keep = sys.argv; sys.argv = ["x", "val"]; g = {"__file__": str(ROOT / "benchmark/page_ref.py"), "__name__": "x"}; exec(src, g); sys.argv = keep

    def rapid(m):
        if not cls: f = g["rapid"]("PPOCRV6", m, "CH"); return lambda a: f(a)[0]
        e = RapidOCR(params={"Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": ModelType[m], "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType[m], "Rec.lang_type": LangRec.CH, "EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error"})
        def f(a): r = e(np.ascontiguousarray(a[..., ::-1]), use_det=True, use_cls=True, use_rec=True); return [] if r.txts is None else list(r.txts)
        return f
    t = g["tess"](); return {"PP-OCRv6 small": rapid("SMALL"), "PP-OCRv6 tiny": rapid("TINY"), "Tesseract 5": lambda a: t(a)[0]}


def rivals(a):
    import ctypes
    E = engines(a[2].startswith("turn")); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << 20) - 1))
    return [dict(file=f, how=how, read={n: e(im) for n, e in E.items()}) for f, how, im in pictures(*a)]


def ms(s, E):
    import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; assert k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))
    from PIL import Image, ImageOps
    P = [np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in files(s)[::6]]; g = ROOT / f"results_field_{s}_ms.json"; o = json.loads(g.read_text()) if g.exists() else {}
    for n, e in E.items():
        e(P[0]); t = []
        for im in P: q = time.perf_counter(); e(im); t.append(1000 * (time.perf_counter() - q))
        o[n] = t; print(n, "median ms", round(float(np.median(t))), "p90", round(float(np.quantile(t, .9))), "pictures", len(t), flush=True)
    g.write_text(json.dumps(o)); print("MSDONE")


def score(W, T, only=None):
    o = []
    for w, t in zip(W, T):
        a, b = Counter(w), Counter(unicodedata.normalize("NFC", " ".join(t)).split())
        if only: a, b = (Counter({k: v for k, v in c.items() if only.match(k)}) for c in (a, b))
        o.append((sum((a & b).values()), sum(a.values()), sum(b.values())))
    return np.array(o, float)


def f1(v, i=slice(None)): v = v[i]; return 200 * v[..., 0].sum(-1) / (v[..., 1].sum(-1) + v[..., 2].sum(-1))


def load(s):
    A, B = (json.loads((ROOT / f"results_field_{s}_{k}.json").read_text(encoding="utf-8")) for k in ("ours", "rivals")); assert [(a["file"], a["how"]) for a in A] == [(b["file"], b["how"]) for b in B]
    return [dict(a, read=a["read"] | b["read"]) for a, b in zip(A, B)]


def show(s):
    R = load(s); W = {f.name: truth(f) for f in files(s)}; g = ROOT / f"results_field_{s}_ms.json"; M = json.loads(g.read_text()) if g.exists() else {}; rows = []
    for how in dict.fromkeys(r["how"] for r in R):
        Q = [r for r in R if r["how"] == how]; w = [W[r["file"]] for r in Q]; N = list(Q[0]["read"]); V = {n: score(w, [r["read"][n] for r in Q]) for n in N}; C = {n: score(w, [r["read"][n] for r in Q], MONEY) for n in N}; i = np.random.default_rng(0).integers(0, len(Q), (4000, len(Q)))
        for n in N:
            h, a, b = V[n].sum(0); row = dict(photo=how, system=n, receipts=len(Q), recall=round(100 * h / a, 2), precision=round(100 * h / b, 2), f1=round(200 * h / (a + b), 2), amounts_f1=round(float(f1(C[n])), 2), amounts=int(C[n][:, 1].sum()), ms_median=round(float(np.median(M[n]))) if n in M else ""); rows.append(row); print(row)
        for n in N:
            for x in [x for x in ("many-ocr-12", "many-ocr-16", "many-ocr-18", "many-ocr-19") if x in V]:
                if n != x: print(f"    {how}: {x} - {n}: words {f1(V[x]) - f1(V[n]):+.2f}+-{(f1(V[x], i) - f1(V[n], i)).std():.2f}   amounts {f1(C[x]) - f1(C[n]):+.2f}+-{(f1(C[x], i) - f1(C[n], i)).std():.2f}")
    with open(ROOT / f"results/field_{s}.csv", "w", newline="\n", encoding="utf-8") as f: w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    if s.startswith("wear"): print("turned:", {h: Counter(r["turned"] for r in R if r["how"] == h) for h in WEAR})
    print("SHOWDONE")


if __name__ == "__main__":
    what, s = sys.argv[1:3]
    if what in ("ours", "rivals"):
        with Pool(8) as p: R = [x for v in p.map({"ours": ours, "rivals": rivals}[what], jobs(s), chunksize=1) for x in v]
        (ROOT / f"results_field_{s}_{what}{os.environ.get('FIELD_TAG', '')}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print(what, len(R), "FIELDDONE")
    elif what == "ms":
        from many_ocr import Reader
        ms(s, {n: Reader(m).read for m, n in NAMES.items()})
    elif what == "msref": ms(s, engines(False))
    else: show(s)
