"""H26: readers that study what their partner misses, as the two members the jury calls when the first two clash.   python tools/run.py comp_look OUT
Nothing is read again. A, E are always the same. The other two, one per cut, come from one of three trainings with the same data, steps and seeds:
  co = as always (the control)     bo = lines weigh more the likelier A (or E) is to fail them (train3.py --boost)     se = weigh more the likelier it is to fail them itself"""
import json, sys

import numpy as np

from cordbig import tally
from team import f1, settle

P = json.load(open(sys.argv[1], encoding="utf-8")); W = [p["words"] for p in P]; n = len(P); I = np.random.default_rng(0).integers(0, n, (3000, n))
cfg = lambda r: f"det2,{r},pb_b,pb_diff_s0,-0.08,-0.2" if r.startswith("pb") or "_b" in r else f"det2,{r},pf_b,pf_diff_s0,-0.12:0,-0.2"
G = {"co": [("pb_11", "pf_11"), ("co_b13", "co_f13")], "bo": [("bo_b11", "bo_f11"), ("bo_b13", "bo_f13")], "se": [("se_b11", "se_f11")]}
R = {r: [{k: (t, q) for t, q, k in p["read"][cfg(r)]} for p in P] for r in ["pb_10", "pf_10"] + [r for v in G.values() for q in v for r in q]}


def jury(rest):
    S = []
    for i in range(n):
        o = []
        for k in R["pb_10"][i]:
            L = [R[c][i][k] for c in ("pb_10", "pf_10") if k in R[c][i]]
            if len({t for t, _ in L}) > 1: L += [R[c][i][k] for c in rest if k in R[c][i]]
            o.append(settle(L))
        S.append(o)
    return tally(W, [[t for t, q in o if q > -.2] for o in S])


solo = lambda r: tally(W, [[t for t, q in o.values() if q > -.2] for o in R[r]])
both = lambda a, b: np.mean([t != R[b][i][k][0] for i in range(n) for k, (t, _) in R[a][i].items() if k in R[b][i]])
F = lambda V, i: np.mean([f1(v, i) for v in V], 0); al = slice(None); J = {g: [jury(q) for q in v] for g, v in G.items()}; S = {g: [solo(r) for q in v for r in q] for g, v in G.items()}
for g in G:
    print(f"{g}: jury F1 {F(J[g], al):.2f} (seeds {' '.join('%.2f' % f1(v, al) for v in J[g])})   alone {F(S[g], al):.2f}   text differs from its partner's in {100 * np.mean([both(a, r) for q in G[g] for a, r in zip(('pb_10', 'pf_10'), q)]):.1f}% of the lines")
for a, b, k in (("bo", "co", 2), ("bo", "se", 1), ("se", "co", 1)):
    for name, V in (("jury", J), ("alone", S)):
        m = k if name == "jury" else 2 * k; print(f"{name}: {a} - {b} ({k} seeds)  {F(V[a][:m], al) - F(V[b][:m], al):+.2f}+-{(F(V[a][:m], I) - F(V[b][:m], I)).std():.2f}")
print("COMPDONE")
