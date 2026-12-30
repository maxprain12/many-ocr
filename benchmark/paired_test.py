"""Paired differences on the readings already stored by bench_real.py test (nothing is read again).   python tools/run.py paired_test NEW OLD"""
import json, sys

import numpy as np

from data import ROOT
from real import load

_, T, S = load("real_test"); S = np.array([str(s) for s in S]); R = json.loads((ROOT / "results_real_test.json").read_text(encoding="utf-8"))
for d in ("sroie", "cord"):
    u = (lambda v: v.upper()) if d == "sroie" else (lambda v: v)
    a, b = (np.array([u(o.strip()) == u(t) for o, t, s in zip(R[n]["out"], T, S) if s == d], float) for n in sys.argv[1:3]); x = 100 * (a - b)
    print(d, f"{100 * a.mean():.2f} vs {100 * b.mean():.2f}  {x.mean():+.2f}+-{x.std() / len(x) ** .5:.2f}  n={len(x)}")
