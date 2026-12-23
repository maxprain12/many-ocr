"""Evidence for comma against dot, amount by amount, from the two readers' own probabilities, summed over the page. VALIDATION only.
Line alone and whole page get the same treatment: one bias, learnt on the other half of the pages (20 random halvings)."""
import json, re, sys
from multiprocessing import Pool
import numpy as np
from data import CHARS, ROOT

CO, DO = CHARS.index(",") + 1, CHARS.index(".") + 1
A = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,]\d{3})+(?![\d])")


def odds(p):
    """log P(comma) - log P(dot) of every separator between a digit and three digits, in reading order."""
    a = p.argmax(-1); e = np.flatnonzero(np.diff(a)) + 1; b = np.r_[0, e]; e = np.r_[e, len(a)]; R = [(int(a[i]), i, j) for i, j in zip(b, e) if a[i] > 0]; dig = [CHARS[c - 1].isdigit() for c, _, _ in R]
    return [float(np.log(p[i:j, CO].max() + 1e-6) - np.log(p[i:j, DO].max() + 1e-6)) for k, (c, i, j) in enumerate(R) if c in (CO, DO) and k and dig[k - 1] and dig[k + 1:k + 4] == [True] * 3 and not (len(dig) > k + 4 and dig[k + 4])]


def job(c):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from bench_real import prep
    from correct import Correct, soft
    from detect import Detect, cut
    from page_eval import grey, grow
    from pages import pages
    from relook import wider
    det, small, big, how, m = c.split(","); r1, r2 = sess(small), sess(big); r = Correct(r1, r2, sess(how), 1); d = Detect(sess(det)); T = []
    for k, a, y in pages("val"):
        o = []
        if k == "cord":
            g = grey(a)
            for q in d(g):
                x = cut(g, grow(q, float(m)))
                if x is not None and x.shape[0] >= 6:
                    x = prep(x); t = r(x)
                    if r.conf > -.2: o.append([t, odds(soft(r1.run(None, {"x": x})[1][0])[0]), odds(soft(r2.run(None, {"x": wider(x)})[1][0])[0]) if A.search(t) else []])
        T.append(o)
    return c, T


if __name__ == "__main__":
    from page_eval import tally
    from pages import pages
    C = ["det2,v8_long,v6_big,rd_diffline_s0,-0.08"] + [f"det2,co_free_10,co_bfree,fr_plain_s{i},-0.08" for i in range(3)]
    P = pages("val"); I = [i for i, p in enumerate(P) if p[0] == "cord"]; Pc = [P[i] for i in I]; B = np.arange(-6, 6.1, .5); F = lambda v, i: 200 * v[i, 0].sum() / (v[i, 1].sum() + v[i, 2].sum())
    with Pool(4) as pool: R = dict(pool.map(job, C))
    fix = lambda t, s: A.sub(lambda m: re.sub("[.,]", "," if s > 0 else ".", m.group()), t); rng = np.random.default_rng(0); H = [rng.permutation(100) for _ in range(20)]
    for c in C:
        T = [R[c][i] for i in I]; t = lambda X: tally(Pc, X)["cord"]; base = t([[l[0] for l in o] for o in T])
        ln = lambda l, b: (np.mean(l[1]) if l[1] else 0) + (np.mean(l[2]) if l[2] else 0) + b
        line = [t([[fix(l[0], ln(l, b)) if l[1] or l[2] else l[0] for l in o] for o in T]) for b in B]
        page = []
        for b in B: page.append(t([[fix(l[0], sum(ln(l, b) for l in o if A.search(l[0]) and (l[1] or l[2]))) for l in o] if any(A.search(l[0]) and (l[1] or l[2]) for l in o) else [l[0] for l in o] for o in T]))
        print(f"\n{c}\n  alone {F(base, slice(None)):.2f}\n  line+bias", " ".join(f"{F(v, slice(None)):.1f}" for v in line), "\n  page+bias", " ".join(f"{F(v, slice(None)):.1f}" for v in page))
        out = {}
        for n, V in (("line", line), ("page", page)):
            s = np.zeros((20,) + base.shape)
            for z, h in enumerate(H):
                for tr, te in ((h[:50], h[50:]), (h[50:], h[:50])): s[z, te] = V[int(np.argmax([F(v, tr) for v in V]))][te]
            out[n] = s.mean(0)
        i = np.random.default_rng(1).integers(0, 100, (3000, 100)); f = lambda v: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1))
        for a, b in ((out["line"], base), (out["page"], base), (out["page"], out["line"])): print(f"  held out {F(a, slice(None)):.2f} - {F(b, slice(None)):.2f} = {F(a, slice(None)) - F(b, slice(None)):+.2f}+-{(f(a) - f(b)).std():.2f}")
    print("SEPDONE")
