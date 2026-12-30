"""The strongest rival on lines, now on whole VALIDATION pages: OCRia-nano-1.5 reads the boxes of OUR detector (its own detector and layout are not measured).
Three cuts of the box; it gives no certainty, so nothing is dropped, and ours is shown with and without dropping doubtful lines. Readings of ours are the
stored ones. Four processes: accuracy only, no times.   python tools/run.py ocria_pages"""
import json
from multiprocessing import Pool

import numpy as np

CUTS = ("0", "-0.08", "0.06")


def job(a):
    import ctypes, cv2
    what, lo = a
    from engine_ocria import read
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << 20) - 1)); cv2.setNumThreads(1)
    from bench import sess
    from cordbig import chunk, grow
    from detect import Detect, cut
    from page_eval import grey
    d = Detect(sess("det2")); out = []
    if what == "cord": P = [(im, w) for im, w, _ in chunk(lo)]
    else:
        from pages import pages
        P = [(im, y["words"]) for s, im, y in pages("val") if s == "sroie"][lo:lo + 20]
    for im, w in P:
        g = grey(im); B = d(g); o = {}
        for m in CUTS: X = [cut(g, grow(b, m)) for b in B]; o[m] = [read(x) for x in X if x is not None and x.shape[0] >= 6]
        out.append(dict(set=what, words=w, read=o))
    return out


if __name__ == "__main__":
    from cordbig import ROOT, tally
    from team import f1
    with Pool(4) as p: R = [x for v in p.map(job, [("cord", i) for i in range(0, 800, 20)] + [("sroie", i) for i in (0, 20, 40)], chunksize=1) for x in v]
    (ROOT / "results_ocria_pages.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8"))
    for s, solo, team in (("cord", "results_s_big_fp.json", "results_q_big_q8.json"), ("sroie", "results_s_val_fp.json", "results_q_val_q8.json")):
        Q = [r for r in R if r["set"] == s]; A, B = ([p for p in J(f) if p["set"] == s] for f in (solo, team)); assert len(Q) == len(A) == len(B) and all(a["words"] == q["words"] for a, q in zip(A, Q)); u = str.upper if s == "sroie" else str
        W = [[u(w) for w in q["words"]] for q in Q]; V = {f"OCRia, cut {m}": tally(W, [[u(t) for t in q["read"][m]] for q in Q]) for m in CUTS} | {"many-ocr-09": tally(W, [[u(t) for t in p["read"]["solo"]] for p in A]), "many-ocr-11": tally(W, [[u(t) for t in p["read"]["team+"]] for p in B])}
        r = np.random.default_rng(0).integers(0, len(Q), (4000, len(Q)))
        for n, v in V.items(): h, t, k = v.sum(0); z = V["many-ocr-11"]; print(f"{s:5s} {n:18s} recall {100 * h / t:.2f} precision {100 * h / k:.2f} F1 {200 * h / (t + k):.2f}   many-ocr-11 minus it {f1(z, slice(None)) - f1(v, slice(None)):+.2f}+-{(f1(z, r) - f1(v, r)).std():.2f}")
    print("OCRIAPAGESDONE")
