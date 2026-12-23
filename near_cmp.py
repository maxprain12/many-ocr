"""Correctors on the readers that know neighbouring lines (nl_*) against the same correctors on the old readers (ml_*). Validation lines, mean of the seeds, +- clustered by receipt."""
import numpy as np
from docnet import RES
from mixdoc import VAL

R = {}
for f in sorted(RES.glob("mix_*.npz")):
    n = f.stem[4:].rsplit("_s", 1)[0]
    if n in ("nl_diff", "nl_plain", "ml_diff", "ml_plain", "rd_diffline"): z = np.load(f); R.setdefault(n, []).append({k: z[k] for k in z.files})
print({k: len(v) for k, v in R.items()})
for a, ka, b, kb in (("nl_diff", "vote", "ml_diff", "vote"), ("nl_diff", "g0 K1", "ml_diff", "g0 K1"), ("nl_diff", "g0 K8", "ml_diff", "g0 K8"), ("nl_plain", "g0 K1", "ml_plain", "g0 K1"),
                     ("nl_diff", "g0 K1", "rd_diffline", "g0 K1"), ("nl_plain", "g0 K1", "rd_diffline", "g0 K1"), ("nl_diff", "g0 K1", "nl_plain", "g0 K1"), ("nl_diff", "g0 K8", "nl_plain", "g0 K1")):
    o = []
    for v in VAL[:4]:
        x, y = (np.mean([z[f"{v}/{k}"] for z in R[n]], 0) for n, k in ((a, ka), (b, kb))); assert len(x) == len(y); d = 100 * (x - y); c = np.unique(R[a][0][f"{v}/rec"], return_inverse=True)[1]
        o.append(f"{v} {100 * x.mean():.2f} ({d.mean():+.2f}+-{np.sqrt((np.bincount(c, d - d.mean()) ** 2).sum()) / len(d):.2f})")
    print(f"{a} {ka} vs {b} {kb}".ljust(38), "  ".join(o))
print("NEARCMPDONE")
