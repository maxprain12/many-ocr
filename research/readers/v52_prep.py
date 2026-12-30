"""H133, queue v52: is the small reader simply short of training? (29-12, from the papers: PP-OCRv6 trains 100 passes, SVTRv2 20; ours is 10 passes plus ONE with the new lines.)
fit.py: fr reads without error 94 % of the SROIE lines it has studied and 93 % of its synthetic ones; the big reader the same, so it is not size.
  frL_10   fr_10 with 8 passes instead of 1 (lr 1e-3 instead of 5e-4): same lines, same seed, same birth
  fgL_10   frL_10 plus the letter-by-letter decoder that only exists while training (--guide .3). PP-OCRv6 reports +1.16 with 50 passes; H117 closed it after ONE pass
Written before looking. ONE seed: a pass here only earns a second seed, never a version.
DECIDES length: frL - fr_10 at 3 standard errors on WildReceipt (423). DECIDES guide: fgL - frL at 3 there. ADOPT later also asks for nothing under -0.3 on CORD 800 and wear2."""
import shutil

from bench import OUT
from bench_real import export
from int8 import make

if __name__ == "__main__":
    from v36_prep import folder
    for n in ("frL_10", "fgL_10"):
        export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b")); print(n)
    print("PREPDONE")