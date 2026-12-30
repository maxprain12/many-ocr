"""Two groups of page readers on the same VALIDATION pages: F1 of A - B, seeds averaged, bootstrap over receipts. Reads what page_multi.py left.
python tools/run.py pages_pair results_X.json A1+A2 B1+B2 [A... B...]       A1 = the start of a configuration without its first field: SMALL,BIG,HOW,MARGIN"""
import json, sys

import numpy as np
from data import ROOT


def f1(v, i): return 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1))


R = json.loads((ROOT / sys.argv[1]).read_text())
for ga, gb in zip(sys.argv[2::2], sys.argv[3::2]):
    o = []
    for k in ("sroie", "cord"):
        A, B = ([next(np.array(R[c][k], float) for c in R if c.split(",", 1)[1].startswith(n)) for n in g.split("+")] for g in (ga, gb))
        n = len(A[0]); al = np.arange(n)[None]; i = np.random.default_rng(0).integers(0, n, (4000, n)); m = lambda g, i: np.mean([f1(v, i) for v in g], 0)
        o.append(f"{k} {m(A, al)[0]:.2f} against {m(B, al)[0]:.2f}: {m(A, al)[0] - m(B, al)[0]:+.2f}+-{(m(A, i) - m(B, i)).std():.2f}")
    print(f"{ga}  -  {gb}\n    " + " | ".join(o), flush=True)
print("PAIRDONE")
