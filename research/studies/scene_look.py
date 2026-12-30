"""H75: readers trained with shadows, smudges, creases, bends and odd letter widths (scene.py) against the same training without them.   python tools/run.py scene_look OUT
Same 800 CORD receipts, same boxes. Written before looking: the line marked DECIDES is the only one that decides; the rest explain it."""
import sys

import numpy as np

from cordbig import load

R, W = load(sys.argv[1]); n = len(W); i = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n)[None]
f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); g = lambda small, big, how="vote": R[next(c for c in R if c.startswith(f"det2,{small},{big},{how},"))]


def diff(name, A, B):
    m = lambda V, i: np.mean([f1(v, i) for v in V], 0); print(f"{name:52s} {m(A, al)[0]:.2f} vs {m(B, al)[0]:.2f}  {m(A, al)[0] - m(B, al)[0]:+.2f}+-{(m(A, i) - m(B, i)).std():.2f}   per seed {' '.join('%+.2f' % (f1(a, al)[0] - f1(b, al)[0]) for a, b in zip(A, B))}")


old = [g(s, "pb_b") for s in ("pb_10", "pb_11", "co_b13")]; new = [g(s, "pb_b") for s in ("sc_b10", "sc_b11", "sc_b13")]
diff("DECIDES  all, small reader, 3 seeds, same big", new, old)
diff("only light, 2 seeds", [g(s, "pb_b") for s in ("sl_b10", "sl_b11")], old[:2])
diff("only shape, 2 seeds", [g(s, "pb_b") for s in ("sh_b10", "sh_b11")], old[:2])
diff("big reader too, 1 seed: new+new vs new+old", [g("sc_b10", "sc_bb")], new[:1])
diff("new+new vs old+old, 1 seed", [g("sc_b10", "sc_bb")], old[:1])
diff("with the old corrector: new+new vs many-ocr-09", [g("sc_b10", "sc_bb", "pb_diff_s0")], [g("pb_10", "pb_b", "pb_diff_s0")])
print("SCENEDONE")
