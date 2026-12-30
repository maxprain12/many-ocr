"""H77: readers that also study whole synthetic receipts folded and photographed (fold.py), against the same words cut from the flat page.   python tools/run.py fold_look OUT
Same 800 CORD receipts, same boxes. Written before looking: the line DECIDES says whether the photograph teaches; ADOPT, whether it enters a version."""
import sys

import numpy as np

from cordbig import load

R, W = load(sys.argv[1]); n = len(W); i = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n)[None]
f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); g = lambda small, big="pb_b", how="vote": R[next(c for c in R if c.startswith(f"det2,{small},{big},{how},"))]


def diff(name, A, B):
    m = lambda V, i: np.mean([f1(v, i) for v in V], 0); print(f"{name:58s} {m(A, al)[0]:.2f} vs {m(B, al)[0]:.2f}  {m(A, al)[0] - m(B, al)[0]:+.2f}+-{(m(A, i) - m(B, i)).std():.2f}   per seed {' '.join('%+.2f' % (f1(a, al)[0] - f1(b, al)[0]) for a, b in zip(A, B))}")


S = ("b10", "b11", "b13"); fold, flat, none = [g("fd_" + s) for s in S], [g("fw_" + s) for s in S], [g(s) for s in ("pb_10", "pb_11", "co_b13")]
diff("DECIDES  photographed - flat, 3 seeds, same big", fold, flat)
diff("ADOPT    photographed - no extra lines, 3 seeds, same big", fold, none)
diff("flat - no extra lines, 3 seeds, same big", flat, none)
diff("big reader too, 1 seed: photographed - flat", [g("fd_b10", "fd_bb")], [g("fw_b10", "fw_bb")])
diff("big reader too, 1 seed: photographed - no extra", [g("fd_b10", "fd_bb")], none[:1])
diff("old corrector: photographed (both) - many-ocr-09", [g("fd_b10", "fd_bb", "pb_diff_s0")], [g("pb_10", "pb_b", "pb_diff_s0")])
print("FOLDLOOKDONE")
