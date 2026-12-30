"""Queue v36: blend, export, whole numbers, and one folder of model files per set of readers (models_x/NAME). See blend.py."""
import shutil, subprocess, sys
from pathlib import Path

from bench_real import export

PY = [sys.executable, "-W", "ignore"]; OLD = dict(read_a="pb_10", read_b="pb_11", read_c="pf_10", read_d="pf_11", big_a="pb_b", big_b="pf_b"); NEW = {k: v.replace("pb", "hz").replace("pf", "hy") for k, v in OLD.items()}


def onnx(names):
    for n in names: export(n, "big" if n.endswith("_b") else "small")
    subprocess.run(PY + ["research/readers/int8.py", "make"] + [n + (":big" if n.endswith("_b") else "") for n in names], check=True)


def folder(n, swap):
    p = Path("models_x") / n; shutil.copytree("many_ocr/models", p, dirs_exist_ok=True)
    from many_ocr.engine import FAST                                      # read_a and big_a here mean "of the fast mode", whatever file it uses today
    for k, v in swap.items(): shutil.copyfile(f"onnx/{v}_q8.onnx", p / f"{dict(read_a=FAST[0], big_a=FAST[1]).get(k, k)}.onnx")
    print("FOLDER", n, swap, flush=True)


def blend(o, a, b, t): subprocess.run(PY + ["research/readers/blend.py", "make", o, a, b, str(t)], check=True)


def main():
    if sys.argv[1] == "blends":
        folder("now", {})
        for t in (25, 50, 75):
            S = {k: f"mx{t}{v}" for k, v in OLD.items()}
            for k in OLD: blend(S[k], OLD[k], NEW[k], t / 100)
            onnx(S.values()); folder(f"mx{t}", S)
        folder("mxjury", dict(read_b=NEW["read_b"], read_d=NEW["read_d"]))
    else:
        blend("mold", "pb_10", "pb_11", .5); onnx(["mold", "kc_10", "kc_11", "kw_10", "kw_11"]); folder("mold", dict(read_a="mold"))
        for s in ("10", "11"):
            for n, v in (("old", f"pb_{s}"), ("hz", f"hz_{s}"), ("mx50s", f"mx50pb_{s}"), ("kc", f"kc_{s}"), ("kw", f"kw_{s}")): folder(f"{n}_{s}", dict(read_a=v))
    print("V36PREP", sys.argv[1])


if __name__ == "__main__": main()
