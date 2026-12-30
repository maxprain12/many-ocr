"""OCRia with our doubt: it reads only the boxes that many-ocr-09 dares to print. Stored readings, 800 CORD validation receipts.   python tools/run.py ocria_kept"""
import json
import numpy as np
from cordbig import ROOT, tally
from team import f1
J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8")); Q = [r for r in J("results_ocria_pages.json") if r["set"] == "cord"]; P = J("results_comp.json"); c = "det2,pb_10,pb_b,pb_diff_s0,-0.08,-0.2"
I = [i for i in range(800) if len(Q[i]["read"]["0"]) == len(P[i]["boxes"]["det2"])]; print("receipts with every box readable", len(I)); W = [P[i]["words"] for i in I]; T = [p["read"]["team+"] for p in J("results_q_big_q8.json")]
kept = [{k for t, q, k in P[i]["read"][c] if q > -.2} for i in I]
V = {"OCRia, all boxes": tally(W, [Q[i]["read"]["0"] for i in I]), "OCRia, only the boxes 09 prints": tally(W, [[t for k, t in enumerate(Q[i]["read"]["0"]) if k in K] for i, K in zip(I, kept)]), "09, all boxes": tally(W, [[t for t, q, k in P[i]["read"][c]] for i in I]), "09": tally(W, [[t for t, q, k in P[i]["read"][c] if q > -.2] for i in I]), "many-ocr-11": tally(W, [T[i] for i in I])}
r = np.random.default_rng(0).integers(0, len(I), (4000, len(I))); z = V["many-ocr-11"]
for n, v in V.items(): h, t, k = v.sum(0); print(f"{n:32s} recall {100 * h / t:.2f} precision {100 * h / k:.2f} F1 {200 * h / (t + k):.2f}   11 minus it {f1(z, slice(None)) - f1(v, slice(None)):+.2f}+-{(f1(z, r) - f1(v, r)).std():.2f}")