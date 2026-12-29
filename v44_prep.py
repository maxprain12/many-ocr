"""Queue v44 (textocr.py): export, whole numbers (matrix products too, as in v43) and packs of the fast mode, all with the big reader gx_b."""
import shutil
from bench import OUT
from bench_real import export
from int8 import make
from v36_prep import folder

if __name__ == "__main__":
    for s in (10, 11):
        for k in ("ft", "fc", "fw"):
            n = f"{k}_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
    print("V44PREP")
