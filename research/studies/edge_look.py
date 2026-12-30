"""Digit groups whose thousands comma is printed as a dot, per crop margin (800 CORD validation pages).   python tools/run.py edge_look"""
import json, sys
from collections import Counter
from data import ROOT
P = json.loads((ROOT / (sys.argv[1:] or ["results_edge.json"])[0]).read_text(encoding="utf-8"))
for c in P[0]["read"]:
    n = Counter()
    for p in P:
        a, b = Counter(p["words"]), Counter(w for t, k, _ in p["read"][c] if k > -.2 for w in t.split()); D = lambda w: any(x.isdigit() for x in w)
        for x, y, z in ((",", ".", "comma->dot"), (".", ",", "dot->comma")):
            L = Counter()
            for w, k in (a - b).items():
                if D(w) and x in w: n[z] += min(k, (b - a)[w.replace(x, y)])
            n[z + " of"] += sum(k for w, k in a.items() if D(w) and x in w)
        E = b - a; n["minus added"] += sum(min(k, E["-" + w]) for w, k in (a - b).items())
    print(c, dict(n))
