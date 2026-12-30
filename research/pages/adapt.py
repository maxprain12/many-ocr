"""H94: a reader that adjusts to each receipt without training. Receipt printers use letters of very different width; the readers saw mostly normal ones.
Before reading, the page tries its eight longest lines at several widths and keeps the width the small reader is surest of; then the whole page is read so.
  python tools/run.py adapt read SET       SET: srd | big (800 CORD validation receipts) | val (60 SROIE + 100 CORD validation)   -> results_adapt_SET.json
  python tools/run.py adapt show
Written before looking (24-12): DEV is the even half of srd. DECIDES, on CORD 800 and on the odd half of srd: "page" minus "one" at 2 standard errors in both.
ADOPT in the package: 3 in one of the two, and neither SROIE nor the other below -0.3. CONTROL "other": the width chosen by ANOTHER receipt (the next one),
same spread of widths, so that only the adjustment itself can win. "all125": every page at 1.25, in case wider is simply better."""
import json, sys
from multiprocessing import Pool

import numpy as np

W = (.85, 1., 1.2, 1.45, 1.75)


def job(a):
    import cv2; cv2.setNumThreads(1)
    from PIL import Image
    from many_ocr import engine as E
    s, lo = a; r = E.Reader("fast"); m = r.m[0]

    def wide(x, f):
        if f == 1: return x
        w = max(16, round(x.shape[3] * f / 8) * 8); return np.asarray(Image.fromarray(x[0, 0]).resize((w, 32), Image.BILINEAR), np.float32)[None, None]
    if s == "srd":
        from field import files, truth
        P = [(E.picture(f), truth(f), "srd") for f in files("srd")[lo:lo + 20]]
    elif s == "big":
        import cordbig; P = [(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), w, "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), y["words"], k) for k, im, y in pages("val")[lo:lo + 20]]
    out = []; prev = 1.
    for g, w, k in P:
        B = E.detect(r.det, g); X = [E.cut(g, b, *E.CUTS[0]) for b in B]; X = [x for x in X if x is not None]; big = sorted(X, key=lambda x: -x.shape[3])[:8]
        c = {f: float(np.mean([E.soft(m.r.run(None, {"x": wide(x, f)})[1][0])[1][2] for x in big])) if big else 0. for f in W}; best = max(W, key=lambda f: c[f] + .005 * (f == 1)); T = {}
        for f in {1., 1.25, best, prev}: T[f] = [t for t, q, _ in (m(wide(x, f)) for x in X) if q > E.DROP]
        out.append(dict(set=k, words=w, width=best, sure=[c[f] for f in W], read=dict(one=T[1.], page=T[best], other=T[prev], all125=T[1.25]))); prev = best
    return out


if __name__ == "__main__":
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[2]
    if sys.argv[1] == "read":
        s = sys.argv[2]; n = dict(srd=193, big=800, val=160)[s]
        with Pool(8) as p: R = [x for v in p.map(job, [(s, i) for i in range(0, n, 20)], chunksize=1) for x in v]
        assert len(R) == n; (ROOT / f"results_adapt_{s}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("ADREAD", s)
    else:
        from collections import Counter
        from field import f1, score
        S, C, V = (json.loads((ROOT / f"results_adapt_{s}.json").read_text(encoding="utf-8")) for s in ("srd", "big", "val"))
        for tag, Q in (("srd even (dev)", S[::2]), ("srd odd", S[1::2]), ("CORD 800", C), ("SROIE 60", [p for p in V if p["set"] == "sroie"]), ("CORD 100", [p for p in V if p["set"] == "cord"])):
            u = (lambda x: [w.upper() for w in x]) if "SROIE" in tag else (lambda x: x); Z = {n: score([u(p["words"]) for p in Q], [u(p["read"][n]) for p in Q]) for n in Q[0]["read"]}; i = np.random.default_rng(0).integers(0, len(Q), (4000, len(Q)))
            print(tag, {n: round(float(f1(v)), 2) for n, v in Z.items()}, "widths", dict(sorted(Counter(p["width"] for p in Q).items())))
            for a, b in (("page", "one"), ("page", "other"), ("all125", "one")): print(f"    {a} - {b}: {f1(Z[a]) - f1(Z[b]):+.2f}+-{(f1(Z[a], i) - f1(Z[b], i)).std():.2f}")
        print("ADSHOW")
