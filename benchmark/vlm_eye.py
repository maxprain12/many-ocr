"""the pages to look at by eye. python tools/run.py vlm_eye"""
import cv2; cv2.setNumThreads(1)
import json, sys
import numpy as np
import vlm, cordbig
from field import f1, score
O = json.load(open("results_v59_rows.json", encoding="utf-8")); V = {(r["set"], r["i"], r["arm"]): r for r in vlm.kept("results_v59_vlm.jsonl")}
print("RUNAWAY TEXTS")
for (s, i, a), r in V.items():
    if r["runaway"]: L = vlm.plain(r["raw"]); print(s, i, a, r["tokens"], "lines", len(L), "true words", len(O[s][i][1]) if s in O else "", "|", " / ".join(L[:3])[:90], "...", " / ".join(L[-4:])[-130:])
want = {}
for s, R in O.items():
    X = vlm.table([(s, w, {vlm.OURS: d[vlm.OURS], vlm.SMALL: d[vlm.SMALL], "vlm": d["spot"]}) for _, w, d in R])
    for n in X:
        for k in np.argsort(-X[n]["odd"][:, 0], kind="stable")[:4]:
            if X[n]["odd"][k, 0] > 0: want.setdefault(n, []).append((int(X[n]["odd"][k, 0]), s, int(k)))
print("\nINVENTED, worst pages")
from rapidfuzz import fuzz
pick = []
for n, v in want.items():
    v = sorted(v, reverse=True)[:10]
    for c, s, k in v:
        w, d = O[s][k][1], O[s][k][2]; D = {vlm.OURS: d[vlm.OURS], vlm.SMALL: d[vlm.SMALL], "vlm": d["spot"]}
        big = ["".join(vlm.bare(x) for x in w)] + ["".join(vlm.bare(x) for x in " ".join(q).split()) for m, q in D.items() if m != n]
        odd = [x for x in " ".join(D[n]).split() if len(b := vlm.bare(x)) >= 4 and max(fuzz.partial_ratio(b, z) if len(z) >= len(b) else 0 for z in big) < 60]
        print(n, s, k, c, odd[:12]); pick.append((n, s, k, odd[:6]))
json.dump(pick, open("v59_pick.json", "w", encoding="utf-8"), ensure_ascii=False)
A = vlm.table([("srd", w, {vlm.OURS: d[vlm.OURS], vlm.SMALL: d[vlm.SMALL], "vlm": d["spot"]}) for _, w, d in O["srd"]]); m = A["vlm"]["odd"][:, 3]; print("\nsrd amounts written, top", [(int(k), int(m[k]), int(A[vlm.OURS]["odd"][k, 3])) for k in np.argsort(-m)[:4]])
g = np.array([not V["srd", i, "spot"]["runaway"] for i in range(193)]); print("srd amounts without the runaway pages", {n: round(float(f1(q["amounts"][g])), 2) for n, q in A.items()})
r = O["cord800"]; A = vlm.table([("cord800", w, {vlm.OURS: d[vlm.OURS], vlm.SMALL: d[vlm.SMALL], "vlm": d["spot"]}) for _, w, d in r]); g = np.array([not V["cord800", i, "spot"]["runaway"] for i in range(800)]); b = np.random.default_rng(3).integers(0, g.sum(), (4000, g.sum()))
for n, q in A.items():
    x, y = q["words"][g], A[vlm.OURS]["words"][g]; p = q["odd"][g].sum(0); print("cord800 without runaway", n, round(float(f1(x)), 2), f"{float(f1(x) - f1(y)):+.2f}+-{float((f1(x, b) - f1(y, b)).std()):.2f}", "amounts", round(float(f1(q["amounts"][g])), 2), "invented %", round(100 * p[0] / p[1], 2), "repeated %", round(100 * p[4] / p[1], 2))
low = [int(k) for k in range(800) if g[k] and float(f1(A["vlm"]["words"][k:k + 1])) < 50]; print("cord800 pages under 50 not runaway", low)
print("EYEDONE")
