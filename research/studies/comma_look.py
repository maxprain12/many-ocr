"""How tall are the lines our reader squeezes to 32 px, and can a person tell the comma there?   -> comma_look.png (page pixels at left, what the reader sees at right)"""
import json
from collections import Counter

import cv2
import numpy as np
from bench_real import prep
from cordbig import chunk
from data import ROOT
from detect import cut
from page_eval import grey, grow

P = json.loads((ROOT / "results_cordbig.json").read_text(encoding="utf-8")); c = next(k for k in P[0]["read"] if "pb_10,pb_b,pb_diff_s0" in k); H, bad, good, rows = [], [], [], []
isn = lambda w: any(ch.isdigit() for ch in w) and "," in w
for lo in range(0, 800, 20):
    I = None
    for i in range(lo, lo + 20):
        p = P[i]; a, b = Counter(p["words"]), Counter(w for t, k, _ in p["read"][c] if k > -.2 for w in t.split()); lost = {w.replace(",", "."): w for w in (a - b) if isn(w)}; ok = {w for w in (a & b) if isn(w)}
        for t, k, j in p["read"][c]:
            q = np.array(p["boxes"]["det2"][j]); h = np.linalg.norm(q[3] - q[0]) * .84
            if k > -.2 and len(t) > 2: H.append(h)
            for w in t.split():
                if w in lost and "." in w and k > -.2: bad.append((h, i, j, w))
                elif w in ok: good.append(h)
print("line height px: median", round(np.median(H)), "quantiles 10/25/75/90", np.quantile(H, [.1, .25, .75, .9]).round())
print("commas read as dots", len(bad), "height", np.quantile([b[0] for b in bad], [.1, .25, .5, .75, .9]).round(), "| right", len(good), np.quantile(good, [.1, .25, .5, .75, .9]).round())
r = np.random.default_rng(1); S = sorted((bad[k] for k in r.permutation(len(bad))[:22]), key=lambda b: b[1])
for h, i, j, w in S:
    lo = i // 20 * 20
    im = next(x[0] for n, x in enumerate(chunk(lo), lo) if n == i); x = cut(grey(im), grow(P[i]["boxes"]["det2"][j], -.08)); y = ((prep(x)[0, 0] + 1) * 127.5).clip(0, 255).astype(np.uint8)
    f = lambda v: cv2.resize(v, (round(v.shape[1] * 64 / v.shape[0]), 64), interpolation=cv2.INTER_NEAREST)
    o = np.full((68, 1500), 255, np.uint8); A, B = f(x)[:, -740:], f(y)[:, -740:]; o[2:66, :A.shape[1]] = A; o[2:66, 750:750 + B.shape[1]] = B; rows.append(o)
cv2.imwrite("comma_look.png", np.vstack(rows)); print("OK")
