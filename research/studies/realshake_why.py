"""Where we lose on WildReceipt (test pictures) against PP-OCRv6: by height of the printed line and by certainty cut. Looked at after the result; it steers, it decides nothing."""
import json
import numpy as np
import realshake as W

R = [r for r in json.load(open("results_realshake.json", encoding="utf-8")) if r.get("split") == "test" and "bad" not in r]; Q = {r["i"]: r["read"] for r in json.load(open("results_realshake_ref.json", encoding="utf-8"))}
for a, b in ((0, 15), (15, 18), (18, 25), (25, 40), (40, 999)):
    P = [r for r in R if a <= r["h"] < b and r["i"] in Q]
    if len(P) < 5: print(a, b, len(P)); continue
    V = {"ours": W.score(P, lambda r: W.printed(r, r["read"]["none"])), "ours, nothing kept back": W.score(P, lambda r: W.printed(r, r["read"]["none"], -99))} | {k: W.score(P, lambda r, k=k: [W.bare(t) for t in Q[r["i"]][k]]) for k in ("PP-OCRv6 small", "PP-OCRv6 tiny")}
    W.table(f"lines {a}-{b} px", V, [("ours", "PP-OCRv6 small"), ("ours", "PP-OCRv6 tiny")])
