"""Queue v43 (globalread.py): export and whole numbers. The attention readers also get their matrix products in whole numbers; NAMEf is the same reader in fp32."""
import shutil
from bench import OUT
from bench_real import export
from int8 import make

if __name__ == "__main__":
    for s in (10, 11):
        for k, arch in (("fr", "far2"), ("fg", "far2"), ("mc", "more10")):
            n = f"{k}_{s}"; export(n, arch); shutil.copy(OUT / f"{n}.onnx", OUT / f"{n}f.onnx")
            if arch == "far2": make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx")
            else: make(n, False, "minmax", "q8")
    print("V43PREP")
