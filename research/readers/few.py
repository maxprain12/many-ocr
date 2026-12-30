"""H128, queue v48: how many real receipts does the reader need to learn a new country? Nobody has 1,000 labelled Spanish receipts; fifty photographs are possible. The Turkish receipts
(turk.py) let us measure it first: the same reader studies about 10, 50 or 200 of them.

  python tools/run.py few build     data/few{10,50,200}_{10,11}.npz and turk_val.json (names and texts of the validation pieces)
  python tools/run.py few prep      export, whole numbers and packs of the fast mode, all with the big reader gx_b
Reading and tables: turk.py read / show and turk_ref.py with TURKSET=turk_val.json.

turk.npz has no receipt numbers: a "receipt" here is a block of 14 pieces in a row (15,320 usable pieces / 1,068 receipts), so the counts are approximate.
Training blocks come from the first 9,200 rows; the validation is the last 3,000 rows, other receipts, never seen by these readers (tk of v47 HAS seen them: not comparable here).
turk_test.json is not touched. Each seed draws its own receipts, 10 inside 50 inside 200, so the error between seeds includes the luck of the draw.
Every file is repeated up to the same 12,260 lines and used four times: same training length as tc (SROIE repeated), the control, which is reused from v47.

Written before looking (29-12):
DECIDES: few50 - tc, all lines of the validation, 3 standard errors.
WORTH IT: few50 also closes at least half of the distance from tc to PP-OCRv6 small there, and does not lose more than 2 standard errors on WildReceipt or on CORD 800.
No version comes out of this queue. It says whether fifty Spanish photographs are a sensible thing to ask for, not how well Spain would be read.
"""
import json, shutil, sys
from collections import Counter

import numpy as np

from data import D
from turk import GAP, ROOT, TEST, lines

B, FIT, SIZES = 14, 9200, (10, 50, 200)


def main():
    if sys.argv[1] == "prep":
        from bench import OUT
        from bench_real import export
        from int8 import make
        from v36_prep import folder
        for s in (10, 11):
            for k in SIZES: n = f"few{k}_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
        print("FEWPREP"); return
    z = np.load(D / "turk.npz"); z = {k: z[k] for k in "XWYL"}; n = len(z["L"]); assert n - TEST >= FIT + GAP
    if sys.argv[1] == "build":
        K = [(r[0], r[3], r[2]) for r in lines(Counter())][:-TEST - GAP]; assert len(K) == n and all(len(k[1]) == l and k[2] == w for k, l, w in zip(K, z["L"], z["W"]))
        json.dump([k[:2] for k in K[-TEST:]], open(ROOT / "turk_val.json", "w", encoding="utf-8"), ensure_ascii=False); held = {k[1] for k in K[-TEST:]}
        for s in (10, 11):
            g = np.random.default_rng(s); o = g.permutation(FIT // B)
            for k in SIZES:
                i = np.concatenate([np.arange(b * B, b * B + B) for b in o[:k]]); j = g.permutation(np.resize(i, n))
                np.savez(D / f"few{k}_{s}.npz", **{q: z[q][j] for q in "XWYL"}); print(k, s, "pieces", len(i), "lines", len(j), "long texts also in the validation", sum(len(K[v][1]) > 8 and K[v][1] in held for v in i), flush=True)
        print("FEWDONE")


if __name__ == "__main__": main()