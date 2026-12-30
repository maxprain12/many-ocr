"""H139, queue v53: export, whole numbers and packs of the long runs (long.py). DECIDES in the header of long.py.  python tools/run.py v53_prep NAME ... (NAME_vK are only exported, for the curve)"""
import re, shutil, sys

from bench import OUT
from bench_real import export
from int8 import make

if __name__ == "__main__":
    from v36_prep import folder
    for n in sys.argv[1:]:
        export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx")
        if not re.search(r"_v\d+$", n): folder(n, dict(read_a=n, big_a="gx_b"))
        print(n, flush=True)
    print("PREPDONE")
