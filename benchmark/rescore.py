"""The line test without the 8 SROIE receipts that are also training images (dup_look.py). Stored readings are scored again, nothing is read.   python tools/run.py rescore"""
import json
import numpy as np
from data import D, ROOT
from real import load
_, T, S = load("real_test"); S = np.array([str(s) for s in S]); doc = np.load(D / "real_test.npz")["doc"]
bad = set(json.loads((ROOT / "results/sroie_test_in_train.json").read_text())); k = (S == "sroie"); clean = k & ~np.isin(doc, list(bad)); print("lines", k.sum(), "without the repeated receipts", clean.sum())
for f in ("results_real_test.json", "results_real_ref.json", "results_ocria.json"):
    R = json.loads((ROOT / f).read_text(encoding="utf-8"))
    for n, r in R.items():
        o = r.get("out") if isinstance(r, dict) else r
        if not o or len(o) != len(T): print("skip", f, n, type(r).__name__, len(o or [])); continue
        h = np.array([a.strip().upper() == t.upper() for a, t in zip(o, T)]); print(f"{n:40s} all {100 * h[k].mean():.2f}  clean {100 * h[clean].mean():.2f}  repeated {100 * h[k & ~clean].mean():.2f}")
