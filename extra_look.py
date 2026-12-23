"""CORD validation pages: we lose as many words as PP-OCRv6 small but print about 100 more that are not in the labels. What are they?"""
import json
from collections import Counter
from data import ROOT
from pages import pages
P = [(i, p) for i, p in enumerate(pages("val")) if p[0] == "cord"]; why = json.loads((ROOT / "results_page_why.json").read_text()); pp = json.loads((ROOT / "results_page_ref_val.json").read_text(encoding="utf-8"))["PP-OCRv6 small"]["text"]
strip = lambda w: "".join(c for c in w if c.isalnum()).lower()
def kinds(txt):
    n, ex, per = Counter(), [], []
    for (i, p), T in zip(P, txt):
        a, b = Counter(p[2]["words"]), Counter(w for t in T for w in t.split()); lost, e = a - b, b - a; per.append(sum(e.values())); L = Counter(strip(w) for w in lost.elements()); page = "".join(map(strip, p[2]["words"])); lab = {strip(w) for w in a}
        for w in e.elements():
            z = strip(w)
            k = "no letter or digit" if not z else "same letters, other signs or case" if L[z] > 0 else "right word, printed once more than labelled" if w in a or z in lab else "piece or join of labelled text" if len(z) > 1 and z in page else "one or two characters" if len(z) < 3 else "other"
            if k.startswith("same"): L[z] -= 1
            n[k] += 1; ex.append((k, w, i))
    return n, ex, per
ours = {c: kinds([[t for t, k, _ in why[c][i] if k > -.2] for i, _ in P]) for c in why if c.startswith("det2") and c.endswith("-0.08")}; ref = kinds([pp[i] for i, _ in P])
print("PP-OCRv6 small", sum(ref[0].values()), dict(ref[0].most_common()))
for c, (n, ex, per) in ours.items():
    print("\n", c, sum(n.values()), dict(n.most_common())); d = sorted(((a - b, i) for a, b, (i, _) in zip(per, ref[2], P)), reverse=True); print("  pages with most extra over PP", d[:12])
    for k in n: print("  ", k, [w for q, w, _ in ex if q == k][:28])
