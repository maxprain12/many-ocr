"""Is a reader worse, or only less sure? The package leaves out lines read under a fixed confidence (-0.2), tuned on the old readers. Every reader keeps the SAME SHARE of its lines here, the least sure dropped first.
  python tools/run.py samekeep FILE A1[+A2] B1[+B2] ...   WildReceipt validation, from wildread.py; each group against the first; seeds averaged; bootstrap over pictures. Written after seeing cr_11 (H137), before seeing jp and jc (H147)."""
import json, sys
from pathlib import Path
import numpy as np
from realshake import found, printed, score, trip
R = json.load(open(Path(__file__).resolve().parents[2] / sys.argv[1], encoding="utf-8")); G = [g.split("+") for g in sys.argv[2:]]; n = len(R); al = np.arange(n); bo = np.random.default_rng(0).integers(0, n, (4000, n))
C = {k: np.sort([v[1] if v and v[0] else -99. for r in R for v in r["read"][k]])[::-1] for g in G for k in g}; T = len(C[G[0][0]]); ref = np.mean([(C[k] > -.2).mean() for k in G[0]])
print(n, "pictures; the first group keeps", f"{100 * ref:.1f}% of", T, "boxes at the usual cut")
m = lambda V, fn, g, i: np.mean([fn(V[k], i) for k in g], 0)
for name, share in (("usual cut -0.2", None), ("same share as the first", ref), ("80%", .80), ("85%", .85), ("90%", .90), ("no cut", 1.)):
    cut = {k: -.2 if share is None else float(C[k][min(T - 1, int(share * T))]) if share < 1 else -98. for k in C}
    V = {k: score(R, lambda r, k=k: printed(r, r["read"][k], cut[k])) for k in C}; print(name)
    for g in G: print(f"   {'+'.join(g):16s} found {m(V, found, g, al):.2f} triples {m(V, trip, g, al):.2f}   " + "   ".join(f"{m(V, f, g, al) - m(V, f, G[0], al):+.2f}+-{(m(V, f, g, bo) - m(V, f, G[0], bo)).std():.2f}" for f in (found, trip)) + "   cuts " + " ".join(f"{cut[k]:.3f}" for k in g))
print("SAMEKEEP")
