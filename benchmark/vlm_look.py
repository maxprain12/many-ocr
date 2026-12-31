"""After v59, by eye and by page: where the VLM's loss comes from. Looked at AFTER the scores: decides nothing, shown as an extra.
  python tools/run.py vlm_look dump   the pictures once, to results_v59_rows.json, and the pages to look at
  python tools/run.py vlm_look say    only text"""
import json, re, sys
from collections import Counter
import numpy as np
import vlm
from field import f1, score

OUT = vlm.ROOT / "results_v59_rows.json"


def dump():
    import cv2; cv2.setNumThreads(1)
    O = vlm.rows(vlm.SETS) | vlm.rows(("cord800",)); json.dump(O, open(OUT, "w", encoding="utf-8"), ensure_ascii=False); print("DUMPED", {k: len(v) for k, v in O.items()})


def calm(L, most=3):
    """a brake any user could add: the text ends where the same line comes for the fourth time running, or the same block"""
    o = []
    for l in L:
        o.append(l)
        for p in range(1, 13):
            if len(o) >= p * (most + 1) and all(o[-j] == o[-j - p] for j in range(1, p * most + 1)): return o[:-p * most]
    return o


def say():
    O = json.load(open(OUT, encoding="utf-8")); far = {(r["set"], r["i"], r["arm"]) for r in vlm.kept("results_v59_vlm.jsonl") if r["runaway"]}
    tab = json.load(open(vlm.ROOT / "results_v59_table.json"))
    for j, (s, R) in enumerate(O.items()):
        up = (lambda x: [w.upper() for w in x]) if s == "sroie" else list
        W = [up(r[1]) for r in R]; bad = np.array([(s, i, "spot") in far for i in range(len(R))]); names = [vlm.OURS, vlm.SMALL] + [a for a in ("spot", "ocr") if a in R[0][2]]
        T = {n: [up(r[2][n]) for r in R] for n in names}; T["spot brake"] = [calm(t) for t in T["spot"]]
        X = {n: score(W, t) for n, t in T.items()}; b = np.random.default_rng(j).integers(0, len(R), (4000, len(R)))
        print(f"\n{s}: {len(R)} pages, spot runs away in {int(bad.sum())}: {np.flatnonzero(bad).tolist()}")
        for n, x in X.items():
            page = np.array([float(f1(x[k:k + 1])) for k in range(len(R))]); d = f1(x) - f1(X[vlm.OURS]); e = (f1(x, b) - f1(X[vlm.OURS], b)).std(); g = ~bad
            m = [100 * a for a in (0,)]; print(f"  {n:15s} F1 {float(f1(x)):.2f} ({float(d):+.2f}+-{float(e):.2f}) | without the runaway pages {float(f1(x[g])):.2f} | mean of pages {page.mean():.2f}, median {np.median(page):.2f}, pages under 50: {int((page < 50).sum())}")
    print("table keys agree", {s: round(tab["sets"][s]["vlm"]["words"], 2) for s in tab["sets"]}); print("SAYDONE")


if __name__ == "__main__": dict(dump=dump, say=say)[sys.argv[1]]()
