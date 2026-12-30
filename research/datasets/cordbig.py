"""800 more CORD receipts for VALIDATION: the official train split. many-ocr has never trained on CORD, so these pages are as new to it as the test ones.
  cordbig.py ours OUT CONFIG...    (.venv)       CONFIG as in page_multi.py: DET , SMALL , BIG , vote|CORRECTOR , MARGIN , CONF       (MARGIN may be TOP:BOTTOM, or SMALL/BIG: each reader its own cut)
  cordbig.py rivals                (.venv-ref)   PP-OCRv6 small and tiny, Tesseract 5: text only
  cordbig.py show OUT A1+A2 B1+B2 [A B ...]      F1, and A - B with the bootstrap over receipts, seeds averaged
Every line of ours keeps its text, confidence and box, so later questions need no new reading. Several processes at once: NO times here."""
import io, json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N, STEP = 800, 20


def page(r):
    import numpy as np
    from PIL import Image
    w, q = [], []
    for l in json.loads(r["ground_truth"])["valid_line"]:
        by = {}
        for k in l["words"]: by.setdefault(k["row_id"], []).append(k)
        for ws in by.values():
            ws.sort(key=lambda k: k["quad"]["x1"]); a, b = ws[0]["quad"], ws[-1]["quad"]; w += " ".join(k["text"] for k in ws).split()
            q.append([[a["x1"], a["y1"]], [b["x2"], b["y2"]], [b["x3"], b["y3"]], [a["x4"], a["y4"]]])
    return np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")), w, q


def chunk(lo):
    """Pages lo .. lo + STEP, read one at a time."""
    import pyarrow.parquet as pq
    i = 0
    for k in range(4):
        f = pq.ParquetFile(ROOT / f"data/real/cord/train{k}.parquet"); n = f.metadata.num_rows
        if i + n > lo and i < lo + STEP:
            j = i
            for b in f.iter_batches(4):
                if j + b.num_rows > lo and j < lo + STEP:
                    for h, r in enumerate(b.to_pylist()):
                        if lo <= j + h < lo + STEP: yield page(r)
                j += b.num_rows
        i += n


def ours(a):
    lo, C = a
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import numpy as np
    from bench import sess, text
    from bench_real import prep
    from correct import Correct, soft
    from detect import Detect, cut
    from page_eval import grey
    from relook import SURE, vote, wider
    S = {}; get = lambda n: S.setdefault(n, None) or S.__setitem__(n, sess(n)) or S[n]

    def reader(small, big, how):
        r1, r2 = get(small), get(big)
        if how != "vote": return Correct(r1, r2, get(how), 1)
        def r(x, x2=None):
            l = r1.run(None, {"x": x})[1][0]; _, f = soft(l); r.conf = f[2]; a = f[0]
            if f[2] < SURE: _, g = soft(r2.run(None, {"x": wider(x if x2 is None else x2)})[1][0]); r.conf = max(f[2], g[2]); q = lambda v: (v[0], v[1], (v[0] > 0) | (v[1] < np.log(.98)), v[2]); a = vote(q(f), q(g))
            return text(a).strip()
        return r
    R = [(c, reader(*c.split(",")[1:4]), c.split(",")[4]) for c in C]; D = {d: Detect(get(d)) for d in {c.split(",")[0] for c in C}}; out = []
    for im, w, q in chunk(lo):
        g = grey(im); B = {d: f(g) for d, f in D.items()}; o = {}; X = {}
        for c, r, m in R:
            d = c.split(",")[0]; o[c] = []
            for v in m.split("/"):
                if (d, v) not in X: X[d, v] = {k: prep(x) for k, x in ((k, cut(g, grow(b, v))) for k, b in enumerate(B[d])) if x is not None and x.shape[0] >= 6}
            m, _, m2 = m.partition("/")
            for k, x in X[d, m].items(): t = r(x, X[d, m2].get(k)) if m2 else r(x); o[c].append((t, round(float(r.conf), 4), k))
        out.append(dict(words=w, quads=q, boxes={d: [np.asarray(b, float).round(1).tolist() for b in v] for d, v in B.items()}, read=o))
    return out


def rival(lo):
    src = (ROOT / "benchmark/page_ref.py").read_text(encoding="utf-8").split("P = pages(split")[0]; sys.path.insert(0, str(ROOT)); sys.argv = ["x", "val"]
    g = {"__file__": str(ROOT / "benchmark/page_ref.py"), "__name__": "x"}; exec(src, g)
    import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << 20) - 1))    # engines_real pins one core
    E = {"PP-OCRv6 small": g["rapid"]("PPOCRV6", "SMALL", "CH"), "PP-OCRv6 tiny": g["rapid"]("PPOCRV6", "TINY", "CH"), "Tesseract 5": g["tess"]()}
    return [{n: f(im)[0] for n, f in E.items()} for im, _, _ in chunk(lo)]


def grow(q, m):
    """Trim (< 0) or widen (> 0) a box by a fraction of its height: "M" both sides, "TOP:BOTTOM" each its own."""
    import numpy as np
    t, b = (float(v) for v in (str(m).split(":") * 2)[:2]); q = np.asarray(q, np.float32); v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; return q + np.stack([-v * t, -v * t, v * b, v * b])


def tally(W, T):
    import numpy as np
    o = []
    for w, t in zip(W, T): a, b = Counter(w), Counter(" ".join(t).split()); o.append((sum((a & b).values()), sum(a.values()), sum(b.values())))
    return np.array(o, float)


def load(out):
    """{name: (hits, true, printed) per page}, words of every page"""
    P = json.loads((ROOT / out).read_text(encoding="utf-8")); W = [p["words"] for p in P]
    R = {c: tally(W, [[t for t, k, _ in p["read"][c] if k > float(c.split(",")[5])] for p in P]) for c in P[0]["read"]}
    f = ROOT / "results_cordbig_ref.json"
    if f.exists():
        Q = json.loads(f.read_text(encoding="utf-8")); R |= {n: tally(W, [q[n] for q in Q]) for n in Q[0]}
    return R, W


if __name__ == "__main__":
    import numpy as np
    how = sys.argv[1]
    if how == "ours":
        import bench_real, correct
        C = sys.argv[3:]
        for c in C:
            d, s, b, h, *_ = c.split(",")
            for n, a in ((s, "small"), (b, "big")):
                x, k = ROOT / f"onnx/{n}.onnx", ROOT / f"ckpt/{n}.pt"
                if not x.exists() or (k.exists() and k.stat().st_mtime > x.stat().st_mtime): bench_real.export(n, a)      # never read with the ONNX of older weights
            if h != "vote" and not (ROOT / f"onnx/{h}.onnx").exists(): correct.export(h)
        with Pool(8) as p: R = [x for v in p.imap(ours, [(i, C) for i in range(0, N, STEP)]) for x in v]
        (ROOT / sys.argv[2]).write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("pages", len(R), "OURSDONE")
    elif how == "rivals":
        with Pool(8) as p: R = [x for v in p.imap(rival, range(0, N, STEP)) for x in v]
        (ROOT / "results_cordbig_ref.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("pages", len(R), "RIVALSDONE")
    else:
        R, W = load(sys.argv[2]); n = len(W); al = np.arange(n)[None]; i = np.random.default_rng(0).integers(0, n, (4000, n))
        f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1))
        for c, v in R.items(): h, a, b = v.sum(0); print(f"{c:45s} recall {100 * h / a:.2f} precision {100 * h / b:.2f} F1 {200 * h / (a + b):.2f}")
        for a, b in zip(sys.argv[3::2], sys.argv[4::2]):
            A, B = ([next(R[c] for c in R if c.startswith(k)) for k in g.split("+")] for g in (a, b)); m = lambda g, i: np.mean([f1(v, i) for v in g], 0)
            print(f"{a}  -  {b}\n    {m(A, al)[0] - m(B, al)[0]:+.2f}+-{(m(A, i) - m(B, i)).std():.2f}")
        print("SHOWDONE")
