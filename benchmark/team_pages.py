"""many-ocr-11 on the exam pages: paired differences with the stored readings of the rivals, and its rows in results/pages.csv. Nothing is read again.   python tools/run.py team_pages"""
import csv, json

import numpy as np

from cordbig import ROOT, tally
from team import f1

J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8")); P, Q, M = [dict(p, read=p["read"] | q["read"]) for p, q in zip(J("results_team_exam.json"), J("results_team11_exam.json"), strict=True)], J("results_page_exam_ref.json"), J("results_page_exam_ms.json"); skip = set(J("results/sroie_test_in_train.json"))
rows = [r for r in csv.DictReader(open(ROOT / "results/pages.csv", encoding="utf-8")) if r["system"] != "many-ocr-11"]; new = []
for s in ("sroie", "cord"):
    I = [i for i, p in enumerate(P) if p["set"] == s and i not in skip]; u = (lambda w: w.upper()) if s == "sroie" else (lambda w: w); W = [[u(w) for w in P[i]["words"]] for i in I]
    V = {"many-ocr-11": tally(W, [[u(t) for t in P[i]["read"]["team+"]] for i in I]), "many-ocr-10": tally(W, [[u(t) for t in P[i]["read"]["team"]] for i in I]), "many-ocr-09": tally(W, [[u(t) for t in P[i]["read"]["solo"]] for i in I])} | {n: tally(W, [[u(t) for t in Q[i][n]] for i in I]) for n in Q[0]}
    b = np.random.default_rng(0).integers(0, len(I), (4000, len(I))); a = V["many-ocr-11"]
    for n, v in V.items(): print(s, n, f"F1 {f1(v, slice(None)):.2f}", "" if n == "many-ocr-11" else f"| 11 minus it {f1(a, slice(None)) - f1(v, slice(None)):+.2f}+-{(f1(a, b) - f1(v, b)).std():.2f}")
    h, t, p = a.sum(0); new.append(dict(system="many-ocr-11", set=s, recall=round(100 * h / t, 2), precision=round(100 * h / p, 2), f1=round(200 * h / (t + p), 2), ms_page_median=round(float(np.median(M["team+"])))))
out = [r for s in ("sroie", "cord") for r in [x for x in new if x["set"] == s] + [x for x in rows if x["set"] == s]]
with open(ROOT / "results/pages.csv", "w", newline="\n", encoding="utf-8") as f: w = csv.DictWriter(f, out[0], lineterminator="\n"); w.writeheader(); w.writerows(out)
print("ok")
