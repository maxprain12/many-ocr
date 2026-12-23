"""H54: tiny boxes (one or two characters) must be surer than long ones to be kept. VALIDATION pages; the cut is chosen on one half of the receipts and measured on the other (20 halvings).
Control: one cut for every length, chosen in the same way."""
import json, sys
import numpy as np
from data import ROOT
from page_eval import tally
from pages import pages
P = pages("val"); R = json.loads((ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results_page_why.json")).read_text()); C = [-.3, -.25, -.2, -.15, -.12, -.1, -.08, -.06, -.04, -.02, -.01]
n = lambda t: sum(c.isalnum() for c in t); F = lambda v, i=slice(None): 200 * v[i, 0].sum() / (v[i, 1].sum() + v[i, 2].sum())
for c in (c for c in R if c.startswith("det2") and c.endswith("-0.08")):
    print(c); keep = lambda a, b: tally(P, [[t for t, k, _ in o if k > (a if n(t) > 2 else b)] for o in R[c]])
    G = {(a, b): keep(a, b) for a in C[:7] for b in C}; base = G[-.2, -.2]
    for s in ("sroie", "cord"):
        m = len(base[s]); rng = np.random.default_rng(0); o = {"one cut": np.zeros_like(base[s]), "cut by length": np.zeros_like(base[s])}; pick = []
        for _ in range(20):
            h = rng.permutation(m)
            for tr, te in ((h[:m // 2], h[m // 2:]), (h[m // 2:], h[:m // 2])):
                for k, K in (("one cut", [g for g in G if g[0] == g[1]]), ("cut by length", list(G))):
                    b = max(K, key=lambda g: F(G[g][s], tr)); o[k][te] += G[b][s][te] / 20
                pick.append(b)
        i = np.random.default_rng(1).integers(0, m, (3000, m)); f = lambda v: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); d = lambda a, b: f"{F(a) - F(b):+.2f}+-{(f(a) - f(b)).std():.2f}"
        print(f"  {s} fixed {F(base[s]):.2f} | one cut {F(o['one cut']):.2f} ({d(o['one cut'], base[s])}) | by length {F(o['cut by length']):.2f} ({d(o['cut by length'], base[s])}; over one cut {d(o['cut by length'], o['one cut'])}) | usual pick {max(set(pick), key=pick.count)}")
    # transfer: chosen on SROIE pages only, measured on CORD
    b = max(G, key=lambda g: F(G[g]["sroie"])); print(f"  chosen on SROIE {b}: CORD {F(G[b]['cord']):.2f}, SROIE {F(G[b]['sroie']):.2f}")
    for b in (-.2, -.15, -.1, -.06, -.04, -.02): print(f"   short cut {b}: " + " ".join(f"{s} {F(G[-.2, b][s]):.2f}" for s in ("sroie", "cord")))
