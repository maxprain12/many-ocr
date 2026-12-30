"""H122: which amounts of CORD (800 receipts of its training list, never the exam) does the attention reader lose? No training.
  python tools/run.py amounts_why FILE A B      amounts one arm finds and the other does not, what was printed instead, and how many receipts they come from
MONEY of field.py asks for two decimals. Indonesian receipts mostly write 25.000, so few words of CORD count: THOUSANDS is the same score on those."""
import json, re, sys
from collections import Counter

import numpy as np
from rapidfuzz.distance import Levenshtein as Lv

from field import MONEY, f1, score

THOU = re.compile(r"^[-(]?(?:Rp\.?)?\d{1,3}(?:[.,]\d{3})+[)]?$")
f, a, b = sys.argv[1:4]; P = [r for r in json.load(open(f, encoding="utf-8")) if r["how"] == "cord800"]; W = [r["words"] for r in P]
keys = lambda n: [k for k in P[0]["read"] if k.split("|")[0] in (n, n + "_10", n + "_11")]
i = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
for name, rx in (("two decimals", MONEY), ("thousands", THOU)):
    V = {n: [score(W, [r["read"][k] for r in P], rx) for k in keys(n)] for n in (a, b)}; m = lambda n, *x: np.mean([f1(v, *x) for v in V[n]], 0); v = V[a][0]
    print(f"{name}: {int(v[:, 1].sum())} in {int((v[:, 1] > 0).sum())} receipts; {a} {m(a):.2f}  {b} {m(b):.2f}  {b} - {a} {m(b) - m(a):+.2f}+-{(m(b, i) - m(a, i)).std():.2f}")
    for n in (a, b): print("   ", n, "found / in the label / printed", [tuple(int(x) for x in v.sum(0)) for v in V[n]])
lost, won, ex = Counter(), Counter(), []
for ka, kb in ((x, y) for x in keys(a) for y in keys(b)):
    for n, r in enumerate(P):
        w = Counter(x for x in r["words"] if MONEY.match(x)); A, B = (Counter(x for l in r["read"][k] for x in l.split()) for k in (ka, kb))
        for x, q in w.items():
            d = min(A[x], q) - min(B[x], q)
            if d > 0: lost[n] += d; y = min(B, key=lambda t: Lv.distance(t, x), default=""); ex.append((kb, n, x, y))
            if d < 0: won[n] -= d
print("lost", sum(lost.values()), "in", len(lost), "receipts, worst", lost.most_common(5), "| won", sum(won.values()), "in", len(won), "worst", won.most_common(5))
for e in ex[:45]: print("  ", *e)
print("WHY")
