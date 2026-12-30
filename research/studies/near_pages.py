"""near against blank on whole VALIDATION pages: F1, mean of the two seeds, bootstrap over receipts (H36). Reads what page_multi.py left."""
import json
import numpy as np
from data import ROOT


def f1(v, i): return 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1))


for m in ("0", "-0.08"):
    for det in ("det2", "true"):
        R = json.loads((ROOT / f"results_pm_nb_{det}_{m}.json").read_text()); o = []
        for k in ("sroie", "cord"):
            g = lambda n: [np.array(R[c][k], float) for c in R if c.split(",")[1].startswith(n) and c.split(",")[2] == "v6_big"]
            A, B = g("nb_near"), g("nb_blank"); assert len(A) == len(B) == 2; n = len(A[0]); al = np.arange(n)[None]; i = np.random.default_rng(0).integers(0, n, (4000, n))
            d = lambda i: np.mean([f1(v, i) for v in A], 0) - np.mean([f1(v, i) for v in B], 0)
            o.append(f"{k} near {np.mean([f1(v, al) for v in A]):.2f} blank {np.mean([f1(v, al) for v in B]):.2f} diff {d(al)[0]:+.2f}+-{d(i).std():.2f}")
        print(f"boxes {det}, margin {m}: ", " | ".join(o))
