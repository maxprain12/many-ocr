"""THE EXAM of many-ocr-16 = many-ocr-11 whose second pair of small readers (called only when the first two disagree) also studied shaken and blurred lines (shake.py).
  python tools/run.py exam16 clean            lines (SROIE, CORD, synthetic) and times, in turns with many-ocr-11. One pinned core, machine idle
  python tools/run.py exam16 worn | rivals    the exam receipts spoiled four ways (100 of CORD, the first 100 of SROIE that are not in train), 8 processes   (rivals: .venv-ref)
  python tools/run.py exam16 show             the spoiled receipts, paired, errors count receipts
Clean pages are scored apart:  OCR_QUANT=q8 python tools/run.py team test results_16_exam.json team+ shk+

Written before looking (24-12). 16 was chosen on validation (blend.py): the three clean sets hold, bad pictures +0.65+-0.14, and +0.51+-0.15 with other seeds.
What the exam must say for 16 to REPLACE 11: spoiled exam receipts 16 - 11 at 2 standard errors, and clean pages of SROIE and CORD not below -0.3. If not, it is
published as measured and 11 stays recommended. The damages are the ones we chose the readers with, drawn by the same function: this tests new receipts, not new damages."""
import json, os, sys, time
from multiprocessing import Pool

import numpy as np

KINDS = ("shake", "blur", "half size", "third size")


def spoiled(lo, how):
    """Twenty exam pages from lo on: 0-99 SROIE, 100-199 CORD."""
    import page_exam as e
    from cordbig import ROOT
    from field import spoil
    out = set(json.loads((ROOT / "results/sroie_test_in_train.json").read_text())); S = [i for i in range(361) if i not in out][:100] + list(range(361, 461)); want = S[lo:lo + 20]
    for i, (im, w, _) in zip(range(want[0], want[-1] + 1), e.chunk(want[0], want[-1] + 1)):
        if i in want: yield i, w, spoil(im, how, i)


def ours(a):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from detect import Detect
    from team import make, read
    D = Detect(sess("det2")); os.environ["OCR_QUANT"] = "q8"; R = make(["solo", "team+", "shk+"]); os.environ["OCR_QUANT"] = ""
    return [dict(i=i, how=a[1], words=w, read=read(im, D, R)) for i, w, im in spoiled(*a)]


def rivals(a):
    import ctypes
    from field import engines
    E = engines(False); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << 20) - 1))
    return [dict(i=i, how=a[1], words=w, read={n: e(im) for n, e in E.items()}) for i, w, im in spoiled(*a)]


def clean():
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import page_exam as e
    from bench import sess
    from bench_real import prep
    from data import ROOT
    from detect import Detect
    from q8_exam import row, turns
    from real import load
    from team import make, read
    e.pin(); os.environ["OCR_QUANT"] = "q8"; Q = {n: make([k]) for n, k in (("11", "team+"), ("16", "shk+"))}; os.environ["OCR_QUANT"] = ""; R = {n: next(iter(q.values())) for n, q in Q.items()}

    def paired(o, T, u=str): a, b = (np.array([u(x.strip()) == u(t) for x, t in zip(o[n], T)], float) for n in ("16", "11")); d = 100 * (a - b); return f"16 - 11 {d.mean():+.2f}+-{d.std() / len(d) ** .5:.2f}"
    X, T, S = load("real_test"); T = [str(t) for t in T]; S = np.array([str(s) for s in S])
    for r in R.values(): [r(prep(a), prep(a)) for a in X[:60]]
    out, ms = turns(X, R, lambda r, a: (lambda x: r(x, x))(prep(a))); res = {}
    for s in ("sroie", "cord"):
        i = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; g = lambda v: [v[j] for j in i]
        for n in R: r = row(g(out[n]), g(T), g(ms[n]), u); print(s, n, {k: round(v, 2) for k, v in r.items()}, flush=True); res.setdefault(n, {})[s] = r
        print("  ", s, paired({n: g(out[n]) for n in R}, g(T), u), flush=True)
    z = np.load(ROOT / "ref_test.npz"); T = [str(t) for t in z["T"]]; A = z["X"]; xs = [A[i][None, None, :, :w].copy() for i, w in enumerate(z["W"])]
    o2, m2 = turns(xs, R, lambda r, x: r(x, x))
    for n in R: res[n]["synthetic"] = row(o2[n], T, m2[n]); res[n]["ms_mean"] = float(np.mean(ms[n])); print("synthetic", n, {k: round(v, 2) for k, v in res[n]["synthetic"].items()}, flush=True)
    print("  ", paired(o2, T)); (ROOT / "results_16_lines.json").write_text(json.dumps(res), encoding="utf-8")
    P = [p[0] for p in e.chunk(0, e.N, 8)]; D = Detect(sess("det2")); [read(P[0], D, r) for r in Q.values()]; _, ms = turns(P, Q, lambda r, p: read(p, D, r)); e.keep({"shk+ q8": ms["16"], "team+ q8 beside 16": ms["11"]})
    print("pages", len(P), {n: f"median {np.median(v):.0f} mean {np.mean(v):.0f} ms" for n, v in ms.items()}); print("EXAM16CLEAN")


def show():
    from field import f1, score
    A, B = (json.load(open(f"results_16_{k}.json", encoding="utf-8")) for k in ("worn", "worn_ref")); assert [(a["i"], a["how"]) for a in A] == [(b["i"], b["how"]) for b in B]
    for s, ok in (("sroie", lambda r: r["i"] < 361), ("cord", lambda r: r["i"] >= 361), ("both", lambda r: True)):
        for how in ("all", *KINDS):
            I = [k for k, r in enumerate(A) if ok(r) and how in ("all", r["how"])]; ids = {}; g = np.array([ids.setdefault(A[k]["i"], len(ids)) for k in I]); u = lambda k, x: [w.upper() for w in x] if A[k]["i"] < 361 else x; W = [u(k, A[k]["words"]) for k in I]; V = {}
            for n, src in [(n, A) for n in A[0]["read"]] + [(n, B) for n in B[0]["read"]]: v = np.zeros((len(ids), 3)); np.add.at(v, g, score(W, [u(k, src[k]["read"][n]) for k in I])); V[n] = v
            b = np.random.default_rng(0).integers(0, len(ids), (4000, len(ids))); print(f"{s:6s}{how:11s}receipts {len(ids):3d}  " + "  ".join(f"{n} {f1(v):.2f}" for n, v in V.items()))
            print("      " + "  ".join(f"16 - {n} {f1(V['shk+']) - f1(v):+.2f}+-{(f1(V['shk+'], b) - f1(v, b)).std():.2f}" for n, v in V.items() if n != "shk+"))
    print("EXAM16SHOW")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "clean": clean()
    elif w == "show": show()
    else:
        with Pool(8) as p: R = [x for v in p.map({"worn": ours, "rivals": rivals}[w], [(lo, h) for h in KINDS for lo in range(0, 200, 20)], chunksize=1) for x in v]
        json.dump(R, open("results_16_worn.json" if w == "worn" else "results_16_worn_ref.json", "w", encoding="utf-8"), ensure_ascii=False); print("EXAM16", w, len(R))
