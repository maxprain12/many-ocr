"""H88: a receipt is printed with one typeface on one printer, so its clear letters are templates for its doubtful ones. Nothing is trained.
First the readers go over all the lines. Then every letter seen with certainty leaves its features in the memory of THAT receipt (one mean per letter), and each
doubtful frame is compared with that memory: L x (cosine - mean cosine) is added to the odds of the letters the memory knows. The corrector reads on from there.
CONTROL: the same sum with the memory of ANOTHER receipt.   python tools/run.py glyph read | show"""
import json, os, sys
from multiprocessing import Pool
os.environ["OCR_QUANT"] = "q8"
import numpy as np
from data import NCLS, ROOT

LAMS = (.5, 1., 2., 5., 10.); SURE, DOUBT = .95, .9


def soft(l): p = np.exp(l - l.max(-1, keepdims=True)); return p / p.sum(-1, keepdims=True)


def memory(V):
    """[(h, l)] of the lines of one receipt -> (centre, scale, letters known, their unit templates) or None"""
    if not V: return None
    H, p = np.concatenate([h for h, _ in V]), np.concatenate([soft(l) for _, l in V]); a, q = p.argmax(1), p.max(1); k = (a > 0) & (a < NCLS) & (q > SURE)
    if k.sum() < 20: return None
    c, s = H[k].mean(0), H[k].std(0) + 1e-3; C = [c_ for c_ in np.unique(a[k]) if (k & (a == c_)).sum() > 2]
    if len(C) < 4: return None
    M = np.stack([((H[k & (a == c_)] - c) / s).mean(0) for c_ in C]); return c, s, np.array(C), M / np.linalg.norm(M, axis=1, keepdims=True)


def facts(p, q, C):
    """What a doubtful frame knows about itself and about the memory (glyph_fit.py): p (n,classes) odds, q (n,known letters) cosines"""
    o = np.sort(p, 1)[:, ::-1]; z = np.sort(q, 1)[:, ::-1]; a = p[:, 1:].argmax(1) + 1; at = np.array([np.flatnonzero(C == x)[0] if (C == x).any() else -1 for x in a])
    return np.stack([o[:, 0], o[:, 0] - o[:, 1], p[:, 0], z[:, 0], z[:, 0] - z[:, 1], (at >= 0) * 1., np.where(at >= 0, q[np.arange(len(q)), at], 0.), np.full(len(q), len(C) / 40)], 1).astype(np.float32)


def recall(h, l, m, lam):
    """lam: a number, or a function of facts() that gives one number per frame"""
    if m is None or (not callable(lam) and not lam): return l
    p = soft(l); d = (p.max(1) < DOUBT) & (p[:, 0] < .9)
    if not d.any(): return l
    c, s, C, M = m; v = (h[d] - c) / s; v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6; q = v @ M.T; o = l.copy(); lam = lam(facts(p[d], q, C))[:, None] if callable(lam) else lam; o[np.ix_(np.flatnonzero(d), C)] += lam * (q - q.mean(1, keepdims=True)); return o


class Say:
    """Stands where a reader stood and gives a prepared answer."""
    def run(s, *_): return s.v


def plan(): return [("none", "own", 0., 0.)] + [(f"{w} {v:g}", w, v, v) for w in ("own", "other") for v in LAMS]


def job(a):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from bench_real import prep
    from cordbig import chunk, grow
    from correct import Correct
    from detect import Detect, cut
    from page_eval import grey
    from relook import SURE as CALL, wider
    from correct import soft as conf
    what, lo, make = a; todo = make(); d = Detect(sess("det2")); r1, r2, net = sess("pb_10"), sess("pb_b"), sess("pb_diff_s0")
    if what == "big": P = [(im, w, "cord") for im, w, _ in chunk(lo)]
    else:
        from pages import pages
        P = [(im, y["words"], k) for k, im, y in pages("val")[lo:lo + 20]]
    A = []
    for im, w, k in P:
        g = grey(im); L = []
        for b in d(g):
            x = cut(g, grow(b, "-0.08"))
            if x is None or x.shape[0] < 6: continue
            x = prep(x); f = lambda o: (o[0][0], o[1][0]); u = f(r1.run(None, {"x": x})); L.append((u, f(r2.run(None, {"x": wider(x)})) if conf(u[1])[1][2] < CALL else None))
        A.append((L, memory([u for u, _ in L]), memory([v for _, v in L if v is not None])))
    out = []; S1, S2 = Say(), Say(); C = Correct(S1, S2, net, 1); x = np.zeros((1, 1, 32, 64), np.float32)
    for i, (im, w, k) in enumerate(P):
        o = {}
        for name, who, g1, g2 in todo:
                j = i if who == "own" else (i + 7) % len(P); T = []
                for (u, v) in A[i][0]:
                    q = recall(*u, A[j][1], g1); S1.v = (u[0][None], q[None])
                    if v is None: S2.v = S1.v; quiet = conf(q)[1][2] < CALL                      # the second reader was not called on this line: do not call it now
                    else: quiet = False; S2.v = (v[0][None], recall(*v, A[j][2], g2)[None])
                    if quiet: S1.v = (u[0][None], u[1][None])
                    t = C(x)
                    if C.conf > -.2: T.append(t)
                o[name] = T
        out.append(dict(set=k, words=w, read=o))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "read":
        for w, n in (("val", 160), ("big", 800)):
            with Pool(8) as p: R = [x for r in p.map(job, [(w, i, plan) for i in range(0, n, 20)], chunksize=1) for x in r]
            assert len(R) == n; (ROOT / f"results_glyph_{w}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
        print("GLYPHREAD")
    else:
        from cordbig import tally
        J = lambda w: json.loads((ROOT / f"results_glyph_{w}.json").read_text(encoding="utf-8")); P, S = J("big"), [p for p in J("val") if p["set"] == "sroie"]
        f = lambda v, i: 200 * v[i, 0].sum(-1) / (v[i, 1].sum(-1) + v[i, 2].sum(-1)); V = {n: tally([p["words"] for p in P], [p["read"][n] for p in P]) for n in P[0]["read"]}; up = lambda t: [x.upper() for x in t]; U = {n: tally([up(p["words"]) for p in S], [up(p["read"][n]) for p in S]) for n in V}
        bt = np.random.default_rng(0).integers(0, 800, (4000, 800)); bs = np.random.default_rng(0).integers(0, len(S), (4000, len(S))); half = np.random.default_rng(5).permutation(800) < 400; al = slice(None)
        for n in V: print(f"{n:9s} CORD F1 {f(V[n], al):.2f}  minus none {f(V[n], al) - f(V['none'], al):+.3f}+-{(f(V[n], bt) - f(V['none'], bt)).std():.3f}   SROIE {f(U[n], al) - f(U['none'], al):+.3f}+-{(f(U[n], bs) - f(U['none'], bs)).std():.3f}")
        B = {}
        for w in ("own", "other"):
            B[w] = V["none"].copy(); pick = []
            for h in (half, ~half): b = max([n for n in V if n.startswith(w + " ")], key=lambda n: f(V[n], np.flatnonzero(~h))); B[w][h] = V[b][h]; pick.append(b)      # strength chosen on the other half
            print(w, "chosen", pick, f"minus none {f(B[w], al) - f(V['none'], al):+.3f}+-{(f(B[w], bt) - f(V['none'], bt)).std():.3f}")
        print(f"DECIDES own - other {f(B['own'], al) - f(B['other'], al):+.3f}+-{(f(B['own'], bt) - f(B['other'], bt)).std():.3f}"); print("GLYPHSHOW")
