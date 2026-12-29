"""H123, queue v45: diffusion as a teacher, second and last try (train3.py --aux), now on the reader that sees the whole line (far2).
The first try (H1, 23-12) sat on a reader that only saw a few letters around each one: whatever the diffusion head asked for, it could not look for it. This one can.
The head restores hidden frame labels from the reader's features while it trains, and is thrown away: reading costs the same. The lines of CORU, whose spaces are
not reliable, are left out of its loss.

Written before looking (29-12). Two seeds each, one pass, the recipe of fr.
  dt = fr + diffusion head      dp = fr + the same head with every label hidden, so no diffusion      fr = no head
DECIDES: dt - dp, "found" on the 423 WildReceipt pictures (wildread.py), 2 standard errors. ADOPT also asks dt - fr at 2 there and not below -0.3 on CORD 800, srd, SROIE and wear2
(blend.py, fast mode). If dt does not beat dp, H1 is closed: diffusion does not help as a teacher either."""
import shutil

from bench import OUT
from bench_real import export
from int8 import make
from v36_prep import folder

if __name__ == "__main__":
    for s in (10, 11):
        for k in ("dt", "dp"):
            n = f"{k}_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
    print("V45PREP")
