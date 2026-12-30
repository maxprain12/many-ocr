"""H94: a reader that takes in the look of each receipt before reading it. Nothing is trained and no label is used.
Every normalisation layer of the small reader keeps the mean and variance of its training lines. Here they move a share A of the way towards those of the page
being read: all the lines of the page go through the reader once, side by side, layer by layer; then the page is read with the result. The rest of the "fast"
mode (bigger reader when in doubt, corrector) is untouched. Original weights in 32 bits, not INT8.
  python tools/run.py norm_page read OUT        srd, wear2, 800 CORD validation receipts, validation pages (the pictures of blend.py)
  python tools/run.py norm_page show OUT

Written before looking (24-12). The answer is A = 0.2; 0.1 and 0.3 only show the slope. CONTROL "other": the statistics of ANOTHER page (in wear2, with the same
kind of damage), so that only what is particular to this receipt can win.
DECIDES: own - other, mean of CORD 800 and wear2, at 2 standard errors. ADOPT: own - none on that mean at 3, and srd, CORD 800, SROIE none below -0.3.
The four damages of one receipt count as one receipt in the errors. If DECIDES and ADOPT fail, normalisation per page is closed."""
import json, sys
from multiprocessing import Pool

import numpy as np

SHARES = (.1, .2, .3); KINDS = ("shake", "blur", "half size", "third size")


def shim(name):
    """The small reader in PyTorch with movable statistics, dressed as the ONNX session that the engine expects."""
    import torch
    from model import load_reader
    from train2 import CK
    torch.set_num_threads(1); net = load_reader(CK / f"{name}.pt", "small").cpu().float().eval(); N = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    base = [(m.running_mean.clone(), m.running_var.clone()) for m in N]

    class Session:
        def set(s, S):
            for m, (a, b) in zip(N, S or base): m.running_mean.copy_(a); m.running_var.copy_(b)

        def learn(s, X, share):
            """Statistics for a page: each layer sees what the already moved layers before it produce."""
            s.set(None); H = []

            def pre(m, i):
                x = i[0]; m.running_mean.lerp_(x.mean((0, 2, 3)), share); m.running_var.lerp_(x.var((0, 2, 3), unbiased=False), share)
            for m in N: H.append(m.register_forward_pre_hook(pre))
            with torch.inference_mode(): net(torch.from_numpy(np.concatenate(X, 3)))
            for h in H: h.remove()
            S = [(m.running_mean.clone(), m.running_var.clone()) for m in N]; s.set(None); return S

        def run(s, _, d):
            with torch.inference_mode(): h, l = net(torch.from_numpy(d["x"]))
            return [h.numpy(), l.numpy()]
    return Session()


def job(a):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import engine as E
    s, lo, how = a; r = E.Reader("fast"); m = r.m[0]; m.r = shim("pb_10"); gray = lambda im: E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY))
    if s in ("srd", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f, h) for f, h, im in pictures(s, lo, how)]
    elif s == "big":
        import cordbig; P = [(im, w, str(lo + i), "cord800") for i, (im, w, _) in enumerate(cordbig.chunk(lo))]
    else:
        from pages import pages; P = [(im, y["words"], str(lo + i), k) for i, (k, im, y) in enumerate(pages("val")[lo:lo + 20])]
    X = []
    for im, *_ in P: g = gray(im); X.append([x for x in (E.cut(g, b, *E.CUTS[0]) for b in E.detect(r.det, g)) if x is not None])
    S = [{t: m.r.learn(x, t) for t in SHARES} if x else {t: None for t in SHARES} for x in X]; out = []
    for i, (im, w, f, h) in enumerate(P):
        T = {}
        for k, st in [("none", None)] + [(f"own{t}", S[i][t]) for t in SHARES] + [(f"other{t}", S[i - 1][t]) for t in SHARES]:
            m.r.set(st); T[k] = [t for t, q, *_ in (m(x) for x in X[i]) if q > E.DROP]
        out.append(dict(set=s, file=f, how=h, words=w, read=T))
    return out


if __name__ == "__main__":
    what, f = sys.argv[1:3]
    if what in ("read", "try"):
        J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
        if what == "try": J = [J[0], J[26], J[-1]]
        with Pool(8 if what == "read" else 3) as p: R = [x for v in p.map(job, J, chunksize=1) for x in v]
        json.dump(R, open(f, "w", encoding="utf-8"), ensure_ascii=False); print("NPREAD", len(R))
    else:
        from blend import by_receipt
        from field import f1, score
        R = json.load(open(f, encoding="utf-8")); K = list(R[0]["read"]); Z = {}
        for g, ok in {"wear2": lambda r: r["set"] == "wear2", **{k: (lambda r, k=k: r["how"] == k) for k in KINDS}, "srd": lambda r: r["set"] == "srd", "cord800": lambda r: r["how"] == "cord800", "sroie60": lambda r: r["how"] == "sroie"}.items():
            P = [r for r in R if ok(r)]
            if not P: continue
            u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); V = {k: by_receipt(P, score([u(r["words"]) for r in P], [u(r["read"][k]) for r in P])) for k in K}
            n = len(V["none"]); b = np.random.default_rng(0).integers(0, n, (4000, n)); Z[g] = {k: (f1(v), f1(v, b)) for k, v in V.items()}; o = Z[g]["none"]
            print(f"{g:11s}{len(P):4d} pages {n:4d} receipts  none {o[0]:.2f}  " + "  ".join(f"{k} {v[0] - o[0]:+.2f}+-{(v[1] - o[1]).std():.2f}" for k, v in Z[g].items() if k != "none"))
        if {"cord800", "wear2"} <= set(Z):
            for t in SHARES:
                for a, c in ((f"own{t}", f"other{t}"), (f"own{t}", "none"), (f"other{t}", "none")):
                    d = [(Z[g][a][0] - Z[g][c][0], Z[g][a][1] - Z[g][c][1]) for g in ("cord800", "wear2")]; print(f"  {a} - {c}: mean of cord800 and wear2 {(d[0][0] + d[1][0]) / 2:+.3f}+-{((d[0][1] + d[1][1]) / 2).std():.3f}")
        print("NPSHOW")
