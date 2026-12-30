"""Cascade (H14): the small reader reads every line; only if it doubts, the BIG reader reads it. VALIDATION, paired.
python tools/run.py cascade SMALL1,SMALL2 BIG1,BIG2 [threshold ...]     Pairs are averaged per line; differences are against small@look."""
import sys

import numpy as np
import torch

_a, sys.argv = sys.argv, ["research/correction/reread.py"]
import reread
from reread import RT, RX, ST, SX, ROOT, load_reader, look, src
from twolook import second
sys.argv = _a
reread.view = lambda x, v: second(x)
s = np.array(src); S, B = (v.split(",") for v in _a[1:3]); THR = [float(v) for v in _a[3:]] or [-.06]; R = {}


def two(f, g, t):
    go = f[1] < t; return np.where(go & (g[1] > f[1]), g[0], f[0]), go


for xs, T, masks in ((SX, ST, {"synthetic": np.ones(len(SX), bool)}), (RX, RT, {d: s == d for d in ("sroie", "cord")})):
    V = {}
    for arch, ns in (("small", S), ("big", B)):
        for n in ns: net = load_reader(ROOT / f"ckpt/{n}.pt", arch).cuda(); V[n] = look(net, xs), look(net, xs, 1)
    for d, m in masks.items():
        ok = lambda o: np.array([(a.upper() == b.upper()) if d == "sroie" else a == b for a, b in zip(o, T)], float)[m]
        H = {n: [(ok(o), c[m]) for o, c in v] for n, v in V.items()}
        add = lambda k, v: R.setdefault(k, {}).setdefault(d, []).append(v)
        for lab, ns in (("small", S), ("big", B)):
            for n in ns: add(lab, H[n][0][0]); add(lab + "@look", two(*H[n], -.06)[0])
        for a in S:
            for b in B:
                for t in THR:
                    for lab, j in (("big, same view", 0), ("big, wider", 1)):
                        v, go = two(H[a][0], H[b][j], t); add(f"small -> {lab} {t}", v); add(f"small -> {lab} {t}|go", go)
                        add(f"small -> {lab}, always trusted {t}", np.where(go, H[b][j][0], H[a][0][0]))
for k, q in R.items():
    if k.endswith("|go"): continue
    r = []
    for d in q:
        v, b = np.mean(q[d], 0), np.mean(R["small@look"][d], 0); df = 100 * (v - b); g = R.get(k + "|go")
        r.append(f"{d} {100 * v.mean():.2f} ({df.mean():+.2f}+-{df.std() / len(df) ** .5:.2f})" + (f" on {100 * np.mean(g[d]):.0f}%" if g else ""))
    print(f"{k:42s} " + "  ".join(r))
print("CASCADEDONE")
