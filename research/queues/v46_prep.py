"""H124, queue v46: attention only where the reader doubts. The reader that sees the whole line (far2, fr) wins words and loses digits against the same data
without attention (gx). A digit cannot be guessed from the rest of the line, so where the local reader is already sure the line should have no say.

The reader names every frame twice with the same last layer: before the attention blocks and after. Doubt = 1 - the best probability before, times two, at most 1.
  output = before + gate x (after - before)
Written before looking (29-12). Two seeds each, one pass, the recipe of fr; no new weights in any arm.
  gd = gate is the doubt of that very frame
  gl = the control: gate is the mean doubt of the line, the same for all its frames. As much attention in total, but blind to where the doubt is
  fr = no gate (v43)
DECIDES: gd - gl on amounts with thousands of CORD 800 (amounts_why.py, 5,016 of them, F1), 2.5 standard errors.
ADOPT also asks gd - fr at 2 there, and not below -0.3 in "found" of the 423 WildReceipt pictures (wildread.py) nor on CORD 800, srd, SROIE and wear2 (blend.py, fast mode).
If gd does not beat gl, gating is closed. All these pictures have been looked at many times, and no clean set is left: a win would still be only a lead, not a version."""
import shutil

from bench import OUT
from bench_real import export
from int8 import make
from v36_prep import folder

if __name__ == "__main__":
    for s in (10, 11):
        for k, a in (("gd", "fard2"), ("gl", "farl2")):
            n = f"{k}_{s}"; export(n, a); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
    print("V46PREP")
