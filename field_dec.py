"""The rule for the cents (many_ocr.engine.decimals) on readings already stored: words F1 with and without it. Written after looking at es; srd, CORD and SROIE validation are the check."""
import json, numpy as np
from field import MONEY, f1, files, load, score, truth, ROOT
from many_ocr.engine import decimals
def cmp(tag, W, T, fold=False):
    u = (lambda x: [w.upper() for w in x]) if fold else (lambda x: x); W = [u(w) for w in W]; T = [u(t) for t in T]; i = np.random.default_rng(0).integers(0, len(W), (4000, len(W))); a = score(W, T); am = score(W, T, MONEY)
    for how in ("auto", ",", "."):
        D = [decimals(t, how) for t in T]; b, bm = score(W, D), score(W, D, MONEY); print(f"{tag:22s} {how:5s} receipts changed {sum(x != y for x, y in zip(T, D)):4d}  words {f1(b) - f1(a):+.2f}+-{(f1(b, i) - f1(a, i)).std():.2f}  amounts {f1(am):.2f} -> {f1(bm):.2f}")
for s in ("es", "srd"):
    R = load(s); W = {f.name: truth(f) for f in files(s)}
    for n in ("many-ocr-12", "many-ocr-11", "PP-OCRv6 small"): cmp(f"{s} {n}", [W[r["file"]] for r in R], [r["read"][n] for r in R])
for f, n in (("results_s_big_q8.json", "solo"), ("results_q_big_q8.json", "team+"), ("results_s_val_q8.json", "solo"), ("results_q_val_q8.json", "team+")):
    P = json.loads((ROOT / f).read_text(encoding="utf-8"))
    for k in sorted({p["set"] for p in P}): Q = [p for p in P if p["set"] == k]; cmp(f"{k} {len(Q)} {n}", [p["words"] for p in Q], [p["read"][n] for p in Q], k == "sroie")
