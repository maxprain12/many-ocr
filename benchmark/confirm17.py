"""The one confirmation of the new fast mode, on the 844 WildReceipt pictures (training list, numbers that are not multiples of 3) that chose none of its parts.
They were read once before, by the old fast mode, for the question of the shaken camera (realshake.py, H106); no reader was chosen with them.
  python tools/run.py confirm17 read OUT       whole page with the package (Reader.read), models_x/now, fr_10, fr_11
  python tools/run.py confirm17 show OUT

Written before looking (29-12, 2:35). Candidate by the rule of PLAN.md: fr (fw missed its bar, +0.37+-0.17 on wear2; ft lost to its control). It ships with seed 10, the first one, and
the big reader gx_b. PASSES if fr_10 - now is positive by 3 standard errors on "found" (bootstrap over pictures) and triples do not fall by more than 0.3. Seed 11 is only reported.
The pictures state no licence: measured on, never trained on, never published."""
import json, sys
from multiprocessing import Pool

import numpy as np

ARMS = ("now", "fr_10", "fr_11")


def job(lo):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    from realshake import files, picture
    R = {n: Reader("fast", models=f"models_x/{n}") for n in ARMS}; F = [(i, *x) for i, x in enumerate(files("train")) if i % 3]; out = []
    for i, f, w in F[lo:lo + 12]:
        try: im = picture(f)
        except Exception as e: out.append(dict(i=i, bad=str(e)[:80])); continue
        d = {}
        for n, r in R.items():
            o = {}
            for l in r.read(im).lines: o.setdefault(l.row, []).append("".join(l.text.split()))
            d[n] = ["".join(v) for _, v in sorted(o.items())]
        out.append(dict(i=i, words=w, read=d))
    return out


if __name__ == "__main__":
    what, f = sys.argv[1:3]
    if what == "read":
        with Pool(10) as p: R = [x for v in p.imap(job, range(0, 850, 12)) for x in v]
        json.dump(R, open(f, "w", encoding="utf-8"), ensure_ascii=False); print("CONFIRMREAD", len(R))
    else:
        from realshake import score, table
        R = json.load(open(f, encoding="utf-8")); print("unreadable", sum("bad" in r for r in R)); R = [r for r in R if "bad" not in r]
        table("844 pictures never used to choose", {n: score(R, lambda r, n=n: r["read"][n]) for n in ARMS}, [("fr_10", "now"), ("fr_11", "now")]); print("CONFIRMSHOW")
