"""Is the eye of sign_eye.py seeing, or only leaning towards the comma? Control: the readers' OWN odds of comma against dot at each sign, plus a constant
chosen on the other half of the receipts (what H50 did). Same signs, same texts, same receipts.   python tools/run.py sign_ctrl read | show"""
import json, os, sys
from multiprocessing import Pool
os.environ["OCR_QUANT"] = "q8"
import numpy as np
from data import ROOT, STOI
import sign_eye as e


def odds(tap, x):
    """log p(comma) - log p(dot) in the frames around position x of the input"""
    l = tap.v[1][0]; st = tap.w / len(l); c = int(x / st); l = l[max(0, c - 1):c + 2]; f = lambda v: np.logaddexp.reduce(v); return float(f(l[:, STOI[","]]) - f(l[:, STOI["."]]))


def job(a):
    from bench_real import prep
    from correct import Correct
    from cordbig import chunk, grow
    from detect import cut
    from page_eval import grey
    what, lo = a; sess, det = e.tools(); t1, t2 = e.Tap(sess("pb_10")), e.Tap(sess("pb_b")); R = Correct(t1, t2, sess("pb_diff_s0"), 1); O = []
    if what == "cord": P = [im for im, _, _ in chunk(lo)]
    else:
        from pages import pages as load
        P = [im for _, im, _ in load("val")[lo:lo + 20]]
    for i, im in enumerate(P, lo):
        g = grey(im); n = 0
        for b in det(g):
            c = cut(g, grow(b, "-0.08"))
            if c is None or c.shape[0] < 6: continue
            k = R.calls; t = R(prep(c))
            if R.conf <= -.2: continue
            w = e.width(c); S = e.signs(t1, t, w)
            for j, u in S: a = odds(t1, u * w); O.append((i, n, j, a, (a + odds(t2, u * w * t2.w / t1.w)) / 2 if R.calls > k else a))
            n += 1
    return O


if __name__ == "__main__":
    if sys.argv[1] == "read":
        for w, n in (("cord", 800), ("val", 160)):
            with Pool(8) as p: R = p.map(job, [(w, i) for i in range(0, n, 20)], chunksize=1)
            np.save(ROOT / f"eye_odds_{w}.npy", np.array([o for r in R for o in r], float))
        print("ODDSREAD")
    else:
        import torch
        from cordbig import tally
        def data(w):
            X, K, G = e.load(w); d = {tuple(o[:3]): o[4] for o in np.load(ROOT / f"eye_odds_{w}.npy")}; r = np.array([d.get(tuple(k[:3]), np.nan) for k in K]); assert not np.isnan(r).any(), np.isnan(r).sum(); return X, K, G, r
        X, K, G, r = data("cord"); XS, KS, GS, rs = data("val"); y = e.truth(K, G); k = y >= 0; W = [p["words"] for p in G]; base = tally(W, [p["read"] for p in G]); half = np.random.default_rng(5).permutation(800) < 400
        f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); al = np.arange(800)[None]; bt = np.random.default_rng(0).integers(0, 800, (4000, 800))
        sro = {i for i, p in enumerate(GS) if p["set"] == "sroie"}; up = lambda L: [[t.upper() for t in q] for q in L]; ws = up([GS[i]["words"] for i in sorted(sro)]); sf = lambda L: (lambda v: 200 * v[0] / (v[1] + v[2]))(tally(ws, up([L[i] for i in sorted(sro)])).sum(0)); sb = sf([p["read"] for p in GS])
        def two(make, make_s, grid):
            """the constant picked on one half is used on the other; SROIE with the mean of the two"""
            T = [tally(W, e.fixed(K, G, *make(g))) for g in grid]; o = base.copy(); pick = []
            for h in (half, ~half): b = max(range(len(grid)), key=lambda j: f1(T[j], np.flatnonzero(~h)[None])[0]); o[h] = T[b][h]; pick.append(grid[b])
            return o, pick, sf(e.fixed(KS, GS, *make_s(pick[0]))) - sb, sf(e.fixed(KS, GS, *make_s(pick[1]))) - sb
        B = [-1., 0., .5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 99.]; T_ = [0., 1., 2., 3., 4., 6., 8., 99.]; D = {"lean": [two(lambda g: (r + g, 0), lambda g: (rs + g, 0), B)]}
        print("readers' own odds AUC %.2f" % e.auc(r[k], y[k])); D["eye"], D["eye+odds"], D["fair"] = [], [], []; Q = []
        for s in range(3):
            m = e.net().cuda(); m.load_state_dict(torch.load(ROOT / f"ckpt/eye_trim_{s}.pt")); m.eval(); q, qs = e.score(m, X[:, 2]), e.score(m, XS[:, 2]); Q.append(q)
            D["eye"].append(two(lambda g: (q, g), lambda g: (qs, g), T_)); D["eye+odds"].append(two(lambda g: (q + r + g, 0), lambda g: (qs + rs + g, 0), B)); D["fair"].append(two(lambda g: (q + r + g, 0), lambda g: (qs + rs + g, 0), [0.]))      # fair: nothing chosen on CORD
            print(f"  eye {s} AUC {e.auc(q[k], y[k]):.2f}   eye+odds {e.auc((q + r)[k], y[k]):.2f}")
        g = lambda n, i: np.mean([f1(o[0], i) for o in D[n]], 0)
        for n in D: print(f"{n:9s} - many-ocr-12 {g(n, al)[0] - f1(base, al)[0]:+.3f}+-{(g(n, bt) - f1(base, bt)).std():.3f}   chosen {[o[1] for o in D[n]]}   SROIE {[(round(o[2], 2), round(o[3], 2)) for o in D[n]]}")
        for a, b in (("eye", "lean"), ("eye+odds", "lean"), ("fair", "lean"), ("fair", "eye")): print(f"{a} - {b}: {g(a, al)[0] - g(b, al)[0]:+.3f}+-{(g(a, bt) - g(b, bt)).std():.3f}")
        for n, v in (("odds", r), ("eye", Q[0]), ("eye+odds", Q[0] + r)): t = np.quantile(v[y == 0], .976); print(f"{n:9s} commas right when 97.6% of the dots are: {100 * (v[y == 1] > t).mean():.1f}%")
        print("CTRLSHOW")
