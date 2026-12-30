"""Where do whole CORD pages still lose points? 800 validation receipts (cordbig.py), nothing is read again.   python tools/run.py big_look CONFIG_PREFIX"""
import json, sys
from collections import Counter

import numpy as np
import page_why
from data import ROOT

P = json.loads((ROOT / "results_cordbig.json").read_text(encoding="utf-8")); c = next(k for k in P[0]["read"] if k.startswith(sys.argv[1])); d = c.split(",")[0]
A = [("cord", None, dict(words=p["words"], quads=p["quads"])) for p in P]; T = [[(t, k, p["boxes"][d][b]) for t, k, b in p["read"][c]] for p in P]
s = page_why.kinds(A, T, -.2)["cord"]; print(c); [print(f"  {k:32s}{v}") for k, v in s.most_common()]
F = lambda T, k=-.2: (lambda v: 200 * v[:, 0].sum() / (v[:, 1].sum() + v[:, 2].sum()))(np.array([(sum((Counter(p["words"]) & (b := Counter(w for t, q, *_ in o if q > k for w in t.split()))).values()), len(p["words"]), sum(b.values())) for p, o in zip(P, T)], float))
print("cut", {k: round(F(T, k), 2) for k in (-9, -.4, -.3, -.25, -.2, -.15, -.1, -.07, -.05)})
# what each kind of repair could give at most
import cv2
area = lambda q: abs(cv2.contourArea(np.float32(q))); inter = lambda p, q: cv2.intersectConvexConvex(np.float32(p), np.float32(q))[0]
one, clean = [], []
for p, o in zip(P, T): clean.append([x for x in o if any(inter(q, x[2]) > .3 * max(area(x[2]), 1) for q in p["quads"])])
print("without boxes on no true line", round(F(clean), 2))
sig = lambda w: "".join(ch for ch in w if ch.isalnum()).lower(); conf = Counter(); pair = Counter()
for p, o in zip(P, T):
    a, b = Counter(p["words"]), Counter(w for t, q, _ in o if q > -.2 for w in t.split()); L, E = list((a - b).elements()), list((b - a).elements())
    for w in L:
        z = [e for e in E if sig(e) == sig(w) and sig(w)]
        if z:
            E.remove(z[0]); x, y = w, z[0]
            k = "case" if x.lower() == y.lower() else "sign lost" if len(y) < len(x) else "sign added" if len(y) > len(x) else "sign changed"; conf[k] += 1; pair[x, y] += 1
print("same letters:", dict(conf)); print(pair.most_common(45))
