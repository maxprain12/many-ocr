"""H61: what should the next member of the jury be? Same readings per box as cordbig.py, nothing is read again.   python tools/run.py jury_look OUT
A, B = trimmed cut; E, F = cut that keeps the foot. M = the mirror cut, that keeps the head of the line. C = the control: one more pair with the foot cut, another seed.
The jury is called as in team.py: two readings first, the rest only if they disagree; every certainty threshold is chosen on half of the receipts and scored on the other."""
import json, sys

import numpy as np

from cordbig import tally
from team import f1, settle

P = json.load(open(sys.argv[1], encoding="utf-8")); W = [p["words"] for p in P]; n = len(P)
K = {"A": "det2,pb_10,pb_b,pb_diff_s0,-0.08,-0.2", "B": "det2,pb_11,pb_b,pb_diff_s0,-0.08,-0.2", "E": "det2,pf_10,pf_b,pf_diff_s0,-0.12:0,-0.2", "F": "det2,pf_11,pf_b,pf_diff_s0,-0.12:0,-0.2",
     "M": "det2,ph_10,ph_b,pf_diff_s0,0:-0.12,-0.2", "C": "det2,pf_12,pf_b2,pf_diff_s0,-0.12:0,-0.2", "L": "det2,pl_10,pb_b,pb_diff_s0,-0.08,-0.2"}
R = {c: [{k: (t, q) for t, q, k in p["read"][v]} for p in P] for c, v in K.items()}; I = np.random.default_rng(0).integers(0, n, (3000, n)); fold = np.arange(n) % 2
CUTS = (-.35, -.3, -.25, -.2, -.17, -.15, -.13, -.11)


def jury(first, rest):
    S, more, tot = [], 0, 0
    for i in range(n):
        o = []
        for k in R[first[0]][i]:
            L = [R[c][i][k] for c in first if k in R[c][i]]; tot += 1
            if len({t for t, _ in L}) > 1: more += 1; L += [R[c][i][k] for c in rest if k in R[c][i]]
            o.append(settle(L))
        S.append(o)
    V = {c: tally(W, [[t for t, q in o if q > c] for o in S]) for c in CUTS}; v = np.zeros_like(V[-.2])
    for z in (0, 1): c = max(V, key=lambda c: f1(V[c][fold != z], slice(None))); v[fold == z] = V[c][fold == z]
    return v, more / tot


G = {}
for g in ("A", "E", "M", "C", "L", "AE", "AM", "AC", "EM", "AE+BF", "AE+BFM", "AE+BFC", "AE+M", "AE+C", "AM+BE", "AE+BFL", "LE+BF", "LE+AF"):
    a, _, b = g.partition("+"); G[g], m = jury(a, b); print(f"{g:8s} F1 {f1(G[g], slice(None)):.2f}  whole jury on {100 * m:.0f}% of the lines", flush=True)
for a, b in (("M", "E"), ("C", "E"), ("L", "A"), ("AM", "AC"), ("AE+M", "AE+C"), ("AE+BFM", "AE+BFC"), ("AE+BFM", "AE+BF"), ("AE+BFC", "AE+BF"), ("AE+BFL", "AE+BF"), ("LE+BF", "AE+BF"), ("AE+M", "AE+BF")):
    print(f"{a} - {b}: {f1(G[a], slice(None)) - f1(G[b], slice(None)):+.2f}+-{(f1(G[a], I) - f1(G[b], I)).std():.2f}")
print("JURYDONE")
