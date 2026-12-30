"""Why words are lost on srd: only the EVEN receipts are looked at; the odd ones stay unseen, to check any fix.   python tools/run.py field_why"""
import re
from collections import Counter
import numpy as np
from rapidfuzz.distance import Levenshtein as Lv
from rapidfuzz.process import extractOne
from field import f1, files, load, score, truth

R = load("srd"); W = {f.name: truth(f) for f in files("srd")}
for part in (0, 1):
    Q = R[part::2]; print("even" if part == 0 else "odd", {n: round(float(f1(score([W[r["file"]] for r in Q], [r["read"][n] for r in Q]))), 2) for n in Q[0]["read"]})
def why(w, left):
    if not left: return "nothing near"
    m = min(left, key=lambda x: Lv.normalized_distance(w, x)); d = Lv.distance(w, m)
    if w.lower() == m.lower(): return "only case"
    s = lambda x: re.sub(r"[^\w]", "", x)
    if s(w) == s(m) and s(w): return "only punctuation"
    if any(w in x or x in w for x in left if min(len(w), len(x)) > 2): return "joined or split"
    return "1 letter" if d == 1 else "2 letters" if d == 2 and len(w) > 4 else "more or missing"
Q = R[::2]; tot = sum(len(W[r["file"]]) for r in Q); print("words", tot)
for n in ("many-ocr-12", "many-ocr-11", "PP-OCRv6 small"):
    C = Counter(); E = []; X = 0
    for r in Q:
        a, b = Counter(W[r["file"]]), Counter(" ".join(r["read"][n]).split()); miss, left = list((a - b).elements()), list((b - a).elements()); X += len(left)
        for w in miss: k = why(w, left); C[k] += 1; E.append((k, w, min(left, key=lambda x: Lv.normalized_distance(w, x)) if left else ""))
    print(n, "extra", X, {k: f"{100 * v / tot:.2f}%" for k, v in C.most_common()})
    if n == "many-ocr-11":
        for k in C: print("  ", k, [(w, m) for q, w, m in E if q == k][::max(1, C[k] // 16)][:16])
L = [(f1(score([W[r["file"]]], [r["read"]["many-ocr-11"]])) - f1(score([W[r["file"]]], [r["read"]["PP-OCRv6 small"]])), r["file"]) for r in Q]
print("worst against PP-OCRv6 small", [(f, round(float(d), 1)) for d, f in sorted(L)[:12]]); d = np.array([x for x, _ in L]); print("receipts better / same / worse", (d > 0).sum(), (d == 0).sum(), (d < 0).sum())
