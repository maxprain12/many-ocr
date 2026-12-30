"""H82: does the arithmetic of the receipt know which doubtful amount is right?   python tools/run.py sum_look
800 CORD validation receipts, the four readings of the jury already saved (results_jury.json); nothing is read again.
For every line where the readings clash in the digits of an amount: keep the jury's text unless ANOTHER reading balances with the rest of the page
(equal to a run of prices added up, a + b, a - b, quantity x price) and the jury's does not.
Controls: the same rule with the amounts of ANOTHER receipt (what chance alone balances), and swapping the same number of doubtful amounts at random.
Ceiling: always take the right reading when one of the four has it."""
import json, sys
from collections import Counter

import numpy as np

from balance import choose, qty, support, value
from cordbig import tally
from jury_keys import K
from team import f1, settle

sys.stdout.reconfigure(encoding="utf-8")
P = json.load(open("results_jury.json", encoding="utf-8")); W = [p["words"] for p in P]; n = len(P); I = np.random.default_rng(0).integers(0, n, (4000, n))
R = {c: [{k: (t, q) for t, q, k in p["read"][K[c]]} for p in P] for c in "AEBF"}


def run(mode, seed=0):
    rng = np.random.default_rng(seed); T, st = [], Counter()
    base = []
    for i in range(n):
        o = {}
        for k in R["A"][i]:
            L = [R[c][i][k] for c in "AE" if k in R[c][i]]
            if len({t for t, _ in L}) > 1: L += [R[c][i][k] for c in "BF" if k in R[c][i]]
            o[k] = (*settle(L), sorted({t for t, _ in L}))
        base.append(o)
    vals = [{k: value(t) for k, (t, q, _) in o.items() if q > -.2} for o in base]; Qs = [{qty(t) for t, *_ in o.values()} - {None} for o in base]
    for i, o in enumerate(base):
        src = (i + 397) % n if mode == "other" else i; out = []; truth = Counter(W[i])
        for k, (t, q, alts) in o.items():
            if q <= -.2: continue
            A = [a for a in alts if value(a) and value(a) != value(t)]
            if A:
                st["lines whose readings clash in an amount"] += 1; hit = lambda s: sum((Counter(s.split()) & truth).values()); new = t
                if mode == "ceiling": new = max([t, *A], key=hit)
                elif mode == "random":
                    if rng.random() < RATE: new = A[rng.integers(len(A))]
                else: new = choose(k, t, A, vals[src], Qs[src])
                if new != t: st["swapped"] += 1; d = hit(new) - hit(t); st["better" if d > 0 else "worse" if d < 0 else "same"] += 1
                t = new
            out.append(t)
        T.append(out)
    return tally(W, T), st, vals, Qs


RATE = 0
v, s, vals, Qs = run("sum"); RATE = s["swapped"] / max(1, s["lines whose readings clash in an amount"])
RATE, keep = 0, RATE; b = run("random")[0]; RATE = keep
print(f"jury F1 {f1(b, slice(None)):.2f}")
for name, (x, s, *_) in (("sum", run("sum")), ("other receipt", run("other")), ("random", run("random")), ("ceiling", run("ceiling"))):
    print(f"{name:14s} F1 {f1(x, slice(None)):.2f}  minus jury {f1(x, slice(None)) - f1(b, slice(None)):+.3f}+-{(f1(x, I) - f1(b, I)).std():.3f}  {dict(s)}")
# how often does a page balance at all?
ok = [np.mean([support(x, k, V, Q) > 0 for k, x in V.items() if x]) for V, Q in zip(vals, Qs) if any(V.values())]; ot = [np.mean([support(x, k, {j: y for j, y in vals[(i + 397) % n].items()}, Qs[(i + 397) % n]) > 0 for k, x in V.items() if x]) for i, V in enumerate(vals) if any(V.values())]
print(f"amounts that balance with their own page {100 * np.mean(ok):.0f}%, with another page {100 * np.mean(ot):.0f}%")
print("SUMDONE")
