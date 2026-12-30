"""Amounts only, with their error: a set of readers can gain words and lose prices. Same files as blend.py.
  python tools/run.py amounts BASE FILE        F1 on the amounts of each set of pages, every arm against BASE, bootstrap over receipts; then which mark was misread"""
import json, sys
from collections import Counter

import numpy as np

from blend import by_receipt
from field import MONEY, f1, score

base, f = sys.argv[1:3]; Q = json.load(open(f, encoding="utf-8")); A = {}
for k in Q[0]["read"]: n = k.split("|")[0]; A.setdefault(n[:-3] if n[-3:] in ("_10", "_11") else n, []).append(k)
for g, ok in dict(wear2=lambda r: r["set"] == "wear2", srd=lambda r: r["set"] == "srd", cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie").items():
    P = [r for r in Q if ok(r)]; W = [r["words"] for r in P]; V = {n: [by_receipt(P, score(W, [r["read"][k] for r in P], MONEY)) for k in ks] for n, ks in A.items()}; m = len(V[base][0]); b = np.random.default_rng(0).integers(0, m, (4000, m)); D = {n: (np.mean([f1(x) for x in v]), np.mean([f1(x, b) for x in v], 0)) for n, v in V.items()}
    print(f"{g:9s}" + "  ".join(f"{n} {v[0]:.2f}" + ("" if n == base else f" ({v[0] - D[base][0]:+.2f}+-{(v[1] - D[base][1]).std():.2f})") + " seeds " + "/".join(f"{f1(x):.1f}" for x in V[n]) for n, v in D.items()))
P = [r for r in Q if r["how"] == "cord800"]; swap = str.maketrans(",.", ".,")
for n, ks in A.items():
    c = Counter()
    for k in ks:
        for r in P:
            w = Counter(x for x in r["words"] if MONEY(x)) if callable(MONEY) else Counter(x for x in r["words"] if MONEY.search(x)); t = Counter(x for l in r["read"][k] for x in l.split())
            for x, q in (w - t).items():
                y = x.translate(swap); c["comma read as point" if "," in x and t[y] else "point read as comma" if "." in x and t[y] else "other"] += q
            c["amounts"] += sum(w.values())
    print(n, "CORD 800, share of the amounts lost:", "  ".join(f"{k} {100 * v / c['amounts']:.1f}%" for k, v in c.most_common() if k != "amounts"))
print("AMOUNTS")
