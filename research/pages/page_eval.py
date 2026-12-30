"""many-ocr on WHOLE pages: our detector + many-ocr-08, against the same reader fed with PP-OCR's boxes and with the true boxes, and against complete rivals.
  page_eval.py val|test DET [--margin m]
Score: words of the page, order ignored, exact match (SROIE ignoring case). CORD does not label every printed word, so there only recall is fair."""
import json, sys, time
from collections import Counter
import numpy as np
import cv2; cv2.setNumThreads(1)
import torch; torch.set_num_threads(1)
from bench import sess
from bench_real import prep
from correct import Correct
from data import ROOT
from detect import Detect, cut
from pages import pages


def grey(a): return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def reader(): return Correct(sess("v8_long"), sess("v6_big"), sess("rd_diffline_s0"), 1)


def grow(q, m):
    """Trim (m < 0) or widen (m > 0) a quadrilateral vertically by a fraction of its height."""
    q = np.asarray(q, np.float32); v = ((q[3] - q[0]) + (q[2] - q[1])) / 2 * m; return q + np.stack([-v, -v, v, v])


def read(g, Q, r, m=0.):
    c = [cut(g, grow(q, m)) for q in Q]; return [r(prep(x)) for x in c if x is not None and x.shape[0] >= 6]


def tally(P, T):
    s = {}
    for (k, _, y), t in zip(P, T):
        f = (lambda w: w.upper()) if k == "sroie" else (lambda w: w)
        a, b = Counter(map(f, y["words"])), Counter(map(f, " ".join(t).split())); s.setdefault(k, []).append((sum((a & b).values()), sum(a.values()), sum(b.values())))
    return {k: np.array(v, float) for k, v in s.items()}


def show(n, s, ms=None):
    o = []
    for k, v in s.items(): h, a, b = v.sum(0); o.append(f"{k}: recall {100 * h / a:5.1f} precision {100 * h / b:5.1f} F1 {200 * h / (a + b):5.1f}")
    print(f"{n:32s}", " | ".join(o), "" if ms is None else f"| median ms/page {np.median(ms):.0f}", flush=True)


def paired(a, b, n=2000):
    """Bootstrap over receipts of the difference in recall and F1 (a - b)."""
    r = np.random.default_rng(0); o = []
    for k in a:
        i = r.integers(0, len(a[k]), (n, len(a[k]))); f = lambda v: (100 * v[i, 0].sum(1) / v[i, 1].sum(1), 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)))
        (ra, fa), (rb, fb) = f(a[k]), f(b[k]); o.append(f"{k}: recall {(ra - rb).mean():+.1f}+-{(ra - rb).std():.1f} F1 {(fa - fb).mean():+.1f}+-{(fa - fb).std():.1f}")
    return " | ".join(o)


if __name__ == "__main__":
    split, det = sys.argv[1:3]; P = pages(split); r = reader(); G = [grey(a) for _, a, _ in P]; ref = json.loads((ROOT / f"results_page_ref_{split}.json").read_text(encoding="utf-8")); out = {}
    M = [0.] if "--margin" not in sys.argv else [float(k) for k in sys.argv[sys.argv.index("--margin") + 1].split(",")]
    d = Detect(sess(det)); d(G[0]); B, td = [], []
    for g in G: t = time.perf_counter(); B.append(d(g)); td.append(1000 * (time.perf_counter() - t))
    print("detector median ms", round(float(np.median(td))), "boxes", sum(map(len, B)), "true", sum(len(p[2]["quads"]) for p in P))
    for m in M:
        for n, Q in {"ours": B, "PP-OCRv6 small boxes": ref["det PP-OCRv6 small"]["boxes"], "true boxes": [p[2]["quads"] for p in P]}.items():
            T, ms = [], []
            for g, q in zip(G, Q): t = time.perf_counter(); T.append(read(g, q, r, m)); ms.append(1000 * (time.perf_counter() - t))
            ms = np.array(ms) + (np.array(td) if n == "ours" else 0); out[n, m] = tally(P, T); show(f"08 + {n} {m:+.2f}", out[n, m], ms)
    for n in ("PP-OCRv6 small", "PP-OCRv6 tiny", "Tesseract 5"):
        if n in ref: out[n] = tally(P, ref[n]["text"]); show(n, out[n], ref[n]["ms"])
    for m in M: print(f"ours - PP boxes {m:+.2f}:", paired(out["ours", m], out["PP-OCRv6 small boxes", m]))
