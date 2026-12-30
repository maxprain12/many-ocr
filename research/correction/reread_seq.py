"""Order and stopping rule of the second looks, on VALIDATION. Each doubtful line is read again view by view until one reading is
certain enough; the most certain reading wins. Averages two seeds.   python tools/run.py reread_seq NAME1 NAME2"""
import sys

import numpy as np
import torch

_a, sys.argv = sys.argv, ["research/correction/reread.py"]
import reread
from reread import RT, RX, ST, SX, ROOT, load_reader, look, src, st
import torch.nn.functional as F
sys.argv = _a


def view(x, v):                                             # (width factor, contrast stretched)
    w, c = v; x = st(x) if c else x
    return x if w == 1 else F.interpolate(x, size=(32, max(16, round(x.shape[3] * w / 8) * 8)), mode="bilinear", align_corners=False)


reread.view = view; s = np.array(src); acc = {}
A, B, C, E, G = (1.25, 0), (1, 1), (1.25, 1), (1.5, 0), (1.5, 1)
PLANS = {"1.25": [A], "1.25c": [C], "1.25 1.5": [A, E], "1.25 c": [A, B], "1.25 1.5c": [A, G], "1.25c 1.5c": [C, G], "1.25c 1.5": [C, E], "1.25 1.5c c": [A, G, B], "1.25 1.25c 1.5c": [A, C, G], "1.25 1.5 c": [A, E, B]}
for n in _a[1:]:
    net = load_reader(ROOT / f"ckpt/{n}.pt", "small").cuda()
    for xs, T, masks in ((SX, ST, {"synthetic": np.ones(len(SX), bool)}), (RX, RT, {d: s == d for d in ("sroie", "cord")})):
        V = {v: look(net, xs, v) for v in [(1, 0), A, B, C, E, G]}
        for d, m in masks.items():
            H = {v: (np.array([(a.upper() == b.upper()) if d == "sroie" else a == b for a, b in zip(o, T)], float)[m], c[m]) for v, (o, c) in V.items()}
            for p, vs in PLANS.items():
                for thr in (-.15, -.1, -.06, -.03):
                    g, c = (u.copy() for u in H[(1, 0)]); g0 = g.copy(); reads = 0
                    for v in vs:
                        go = c < thr; reads += (go * v[0]).mean(); w = go & (H[v][1] > c); g[w] = H[v][0][w]; c[w] = H[v][1][w]
                    acc.setdefault((p, thr), {}).setdefault(d, []).append((100 * (g - g0), reads))
print(f"{'plan':18s} thr    " + "   ".join(f"{d:>10s} gain   cost" for d in ("synthetic", "sroie", "cord")))
for (p, thr), q in acc.items():
    r = []
    for d in ("synthetic", "sroie", "cord"):
        df = np.mean([x[0] for x in q[d]], 0); r.append(f"{df.mean():+5.2f}+-{df.std() / len(df) ** .5:.2f}  x{1 + np.mean([x[1] for x in q[d]]):.2f}")
    print(f"{p:18s} {thr:5.2f}  " + "      ".join(r))
print("DONE")
