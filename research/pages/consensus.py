"""H60: several readings of the same box settle on the text closest to all of them (minimum risk). Nothing is read again: texts and certainties kept by cordbig.py.
  python tools/run.py consensus OUT      800 CORD validation receipts"""
import json, sys
import numpy as np
from collections import Counter
from rapidfuzz.distance import Levenshtein as Lv
from cordbig import tally
P = json.load(open(sys.argv[1], encoding="utf-8")); C = list(P[0]["read"]); W = [p["words"] for p in P]
K = {"A": "det2,pb_10,pb_b,pb_diff_s0,-0.08,-0.2", "B": "det2,pb_11,pb_b,pb_diff_s0,-0.08,-0.2", "C": "det2,pb_11,pf_b,pb_diff_s0,-0.08,-0.2", "D": "det2,th_10,th_b,pb_diff_s0,-0.08,-0.2",
     "E": "det2,pf_10,pf_b,pf_diff_s0,-0.12:0,-0.2", "F": "det2,pf_11,pf_b,pf_diff_s0,-0.12:0,-0.2", "G": "det2,pb_10,pb_b,pb_diff_s0,-0.08/-0.12:0,-0.2", "H": "det2,pb_10,pf_b,pb_diff_s0,-0.08/-0.12:0,-0.2", "I": "det2,pb_10,pf_b,pb_diff_s0,-0.08,-0.2"}; p0 = K["A"]
R = {c: [{k: (t, q) for t, q, k in p["read"][c]} for p in P] for c in C}
def sure(L): return max(L, key=lambda v: v[1])
def risk(L):
    if len({t for t, _ in L}) == 1: return L[0][0], max(q for _, q in L)
    w = [np.exp(3 * q) for _, q in L]; return min(((sum(b * Lv.distance(t, u) for b, (u, _) in zip(w, L)) , -q, t) for t, q in L))[2], max(q for _, q in L)
def join(cs, how, cut=-.2, sure_at=0.):
    """sure_at: a first reading more certain than this is not checked against the others (their time is saved)."""
    T, more = [], [0, 0]
    for i in range(len(P)):
        o = []
        for k in R[cs[0]][i]:
            L = [R[c][i][k] for c in cs if k in R[c][i]]; more[1] += 1
            if L[0][1] > sure_at: t, q = L[0]
            else: t, q = how(L); more[0] += 1
            if q > cut: o.append(t)
        T.append(o)
    join.more = more[0] / more[1]; return tally(W, T)
F = lambda v, i=slice(None): 200 * v[i, 0].sum(-1) / (v[i, 1].sum(-1) + v[i, 2].sum(-1))
n = len(P); I = np.random.default_rng(0).integers(0, n, (3000, n)); base = join([p0], sure); B = F(base, I)
def show(name, v): print(f"{name:58s} F1 {F(v):.2f}  minus pb_diff_s0 {F(v) - F(base):+.2f}+-{(F(v, I) - B).std():.2f}", flush=True)
if __name__ == "__main__":
    for g in ("AB", "ABC", "ABCD", "ABD", "AE", "AEF", "ABE", "ABEF", "ABCDEF", "EF", "AI", "AH", "AGH", "AIE"): show("RISK " + g, join([K[c] for c in g], risk))
    for g in ("ABC", "ABE", "ABEF"):
        for c in (-.01, -.02, -.03, -.06, -.1): v = join([K[x] for x in g], risk, sure_at=c); show(f"RISK {g} only when the first is under {c}: {100 * join.more:.0f}% of lines", v)
    def cmp(a, b): x, y = (join([K[c] for c in g], risk) for g in (a, b)); print(f"{a} - {b}: {F(x) - F(y):+.2f}+-{(F(x, I) - F(y, I)).std():.2f}")
    [cmp(*g) for g in (("ABEF", "ABCD"), ("ABE", "ABC"), ("ABE", "ABD"), ("AEF", "ABD"), ("ABCDEF", "ABCD"))]
    # how sure is the group? the drop threshold is chosen on half of the receipts and scored on the other half, both ways
    GRID = {"max": [-.4, -.3, -.25, -.2, -.17, -.15, -.13, -.11, -.1, -.08, -.06], "mean": [-.8, -.6, -.5, -.4, -.35, -.3, -.25, -.22, -.2, -.17, -.15, -.12, -.1], "agree": [-.9, -.7, -.6, -.5, -.45, -.4, -.35, -.3, -.25, -.2, -.15]}
    def group(kind):
        def h(L):
            t, q = risk(L)
            if kind == "mean": q = float(np.mean([v for _, v in L]))
            if kind == "agree": q = q - float(np.mean([Lv.normalized_distance(t, u) for u, _ in L]))
            return t, q
        return h
    fold = np.arange(n) % 2; best = {}
    for g in ("A", "AB", "ABC", "ABCD", "AE", "ABE", "ABEF"):
        for kind in (("max",) if g == "A" else ("max", "mean", "agree")):
            V = {c: join([K[x] for x in g], group(kind), cut=c) for c in GRID[kind]}; v = np.zeros_like(base); pick = []
            for z in (0, 1): c = max(V, key=lambda c: F(V[c][fold != z])); pick.append(c); v[fold == z] = V[c][fold == z]
            best[g, kind] = v; h, a_, b_ = v.sum(0); d = F(v, I) - F(best["A", "max"], I); print(f"{g:5s} {kind:5s} cuts {pick} recall {100 * h / a_:.2f} precision {100 * h / b_:.2f} F1 {F(v):.2f}  minus A {F(v) - F(best['A', 'max']):+.2f}+-{d.std():.2f}", flush=True)
    for kind in ("max", "mean", "agree"):
        for x, y in (("ABEF", "ABCD"), ("ABE", "ABC"), ("AE", "AB")): u, v = best[x, kind], best[y, kind]; print(f"{kind} {x} - {y}: {F(u) - F(v):+.2f}+-{(F(u, I) - F(v, I)).std():.2f}")
    ref = json.load(open("results_cordbig_ref.json", encoding="utf-8")); pp = tally(W, [q["PP-OCRv6 small"] for q in ref])
    for q in (("ABEF", "agree"), ("ABE", "agree"), ("AE", "agree"), ("A", "max")): print(q, f"minus PP-OCRv6 small {F(best[q]) - F(pp):+.2f}+-{(F(best[q], I) - F(pp, I)).std():.2f}")
