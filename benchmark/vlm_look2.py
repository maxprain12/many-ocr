"""After v59, looked at AFTER the scores, decides nothing: the VLM with a brake any user could add, and without the pages that never stop. Only text.  python tools/run.py vlm_look2"""
import json, re
import numpy as np
import vlm
from field import MONEY, f1, score
O = json.load(open(vlm.ROOT / "results_v59_rows.json", encoding="utf-8")); V = {(r["set"], r["i"], r["arm"]): r for r in vlm.kept("results_v59_vlm.jsonl")}
LOOP = re.compile(r"(.{1,60}?)\1{9,}", re.S)                     # a piece of up to 60 letters written ten times running: the text ends there, one copy kept
def brake(L): t = "\n".join(L); m = LOOP.search(t); return (t[:m.end(1)] if m else t).split("\n"), bool(m)
D, OUT = {}, {}
for j, (s, R) in enumerate(O.items()):
    up = (lambda x: [w.upper() for w in x]) if s == "sroie" else list; W = [up(r[1]) for r in R]; g = np.array([not V[s, i, "spot"]["runaway"] for i in range(len(R))]); b = np.random.default_rng(j).integers(0, len(R), (4000, len(R))); cut = [brake(r[2]["spot"]) for r in R]; own = sum(brake(r[2][vlm.OURS])[1] for r in R)
    T = {vlm.OURS: [up(r[2][vlm.OURS]) for r in R], vlm.SMALL: [up(r[2][vlm.SMALL]) for r in R], "spot": [up(r[2]["spot"]) for r in R], "spot+brake": [up(c[0]) for c in cut]}; only = vlm.FIG if s.startswith("cord") else MONEY; X = {n: (score(W, t), score(W, t, only)) for n, t in T.items()}; o = X[vlm.OURS]
    print(s, "brake used on", sum(c[1] for c in cut), "pages of the VLM and", own, "of ours; runaway", int((~g).sum()))
    for n, (w, a) in X.items():
        z = lambda q, h=slice(None): q[h]; e = lambda q, p: float((f1(q, b) - f1(p, b)).std()); wg, og = w * g[:, None], o[0] * g[:, None]
        print(f"  {n:15s} words {float(f1(w)):.2f} ({float(f1(w) - f1(o[0])):+.2f}+-{e(w, o[0]):.2f}) amounts {float(f1(a)):.2f} ({float(f1(a) - f1(o[1])):+.2f}+-{e(a, o[1]):.2f}) | runaway out: words {float(f1(wg)):.2f} ({float(f1(wg) - f1(og)):+.2f}+-{e(wg, og):.2f}) amounts {float(f1(a[g])):.2f}")
        D.setdefault((n, "all"), []).append((f1(w) - f1(o[0]), f1(w, b) - f1(o[0], b))); D.setdefault((n, "out"), []).append((f1(wg) - f1(og), f1(wg, b) - f1(og, b)))
    p = lambda q: 200 * q[:, 0] / (q[:, 1] + q[:, 2]).clip(1); d = p(X["spot"][0]) - p(o[0]); print("  pages where the VLM is better / same / worse than ours, %", [round(100 * float(x), 1) for x in ((d > .01).mean(), (abs(d) <= .01).mean(), (d < -.01).mean())], "median page", round(float(np.median(p(o[0]))), 2), round(float(np.median(p(X["spot"][0]))), 2), "small", round(float(np.median(p(X[vlm.SMALL][0]))), 2))
for k, v in D.items(): v = v[:3]; print("mean of the three", k, f"{float(np.mean([x[0] for x in v])):+.2f}+-{float(np.mean([x[1] for x in v], 0).std()):.2f}")
print("LOOK2DONE")
