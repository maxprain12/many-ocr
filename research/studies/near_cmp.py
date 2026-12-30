"""Correctors on the readers that know neighbouring lines (nl_*) against the same correctors on the old readers (ml_*). Validation lines, mean of the seeds, +- clustered by receipt.
  python tools/run.py near_cmp [NEW OLD]      other pairs of families, for example fr nl"""
import sys

import numpy as np
from docnet import RES
from mixdoc import VAL

N, O = sys.argv[1:3] if len(sys.argv) > 2 else ("nl", "ml"); R = {}
for f in sorted(RES.glob("mix_*.npz")):
    n = f.stem[4:].rsplit("_s", 1)[0]
    if n in (f"{N}_diff", f"{N}_plain", f"{O}_diff", f"{O}_plain", "rd_diffline"): z = np.load(f); R.setdefault(n, []).append({k: z[k] for k in z.files})
print({k: len(v) for k, v in R.items()})
for a, ka, b, kb in ((f"{N}_diff", "vote", f"{O}_diff", "vote"), (f"{N}_diff", "g0 K1", f"{O}_diff", "g0 K1"), (f"{N}_diff", "g0 K8", f"{O}_diff", "g0 K8"), (f"{N}_plain", "g0 K1", f"{O}_plain", "g0 K1"),
                     (f"{N}_diff", "g0 K1", "rd_diffline", "g0 K1"), (f"{N}_plain", "g0 K1", "rd_diffline", "g0 K1"), (f"{N}_diff", "g0 K1", f"{N}_plain", "g0 K1"), (f"{N}_diff", "g0 K8", f"{N}_plain", "g0 K1")):
    o = []
    for v in VAL[:4]:
        x, y = (np.mean([z[f"{v}/{k}"] for z in R[n]], 0) for n, k in ((a, ka), (b, kb))); assert len(x) == len(y); d = 100 * (x - y); c = np.unique(R[a][0][f"{v}/rec"], return_inverse=True)[1]
        o.append(f"{v} {100 * x.mean():.2f} ({d.mean():+.2f}+-{np.sqrt((np.bincount(c, d - d.mean()) ** 2).sum()) / len(d):.2f})")
    print(f"{a} {ka} vs {b} {kb}".ljust(38), "  ".join(o))
print("NEARCMPDONE")
