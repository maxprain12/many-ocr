"""H63: readers that also study real photographs labelled by our own jury (wild.py).   python tools/run.py wild_look OUT
Same 800 CORD receipts, same boxes. Written before looking: DECIDES says whether unlabelled photographs teach; TEACHER, whether the jury is a better teacher than the reader itself."""
import re, sys

import numpy as np

from cordbig import load

R, W = load(sys.argv[1]); n = len(W); i = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n)[None]
f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); g = lambda small, big="pb_b", how="vote": R[next(c for c in R if c.startswith(f"det2,{small},{big},{how},"))]


def diff(name, A, B):
    m = lambda V, i: np.mean([f1(v, i) for v in V], 0); print(f"{name:58s} {m(A, al)[0]:.2f} vs {m(B, al)[0]:.2f}  {m(A, al)[0] - m(B, al)[0]:+.2f}+-{(m(A, i) - m(B, i)).std():.2f}   per seed {' '.join('%+.2f' % (f1(a, al)[0] - f1(b, al)[0]) for a, b in zip(A, B))}")


S = ("b10", "b11", "b13"); jury, own, none = ([g(p + s) for s in S] for p in ("wj_", "ws_", "fd_"))
diff("DECIDES  photos labelled by the jury - no photos, 3 seeds", jury, none)
diff("TEACHER  labelled by the jury - by the first reader alone", jury, own)
diff("labelled by the first reader alone - no photos", own, none)
diff("big reader too, 1 seed: photos - no photos", [g("wj_b10", "wj_bb")], [g("fd_b10", "fd_bb")])
print("WILDLOOKDONE")
