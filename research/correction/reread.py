"""Second look only where in doubt: the SAME reader reads a doubtful line again at other widths and the most certain reading wins.
python tools/run.py reread NAME ...     VALIDATION only, no training. Cost = extra reads per line. Controls: the first reading alone, and
averaging every view for all lines. +- is the standard error of the per-line gain over the first reading."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

_a, sys.argv = sys.argv, ["research/readers/joint_eval.py"]
from joint_eval import RT, RX, ST, SX, src, st
from bench import text
from data import ROOT
from model import load_reader
sys.argv = _a
VIEWS = {"w0.8": .8, "w1.25": 1.25, "w1.5": 1.5, "contrast": 0}


def view(x, v):
    if v == 0: return st(x)
    return F.interpolate(x, size=(32, max(16, round(x.shape[3] * v / 8) * 8)), mode="bilinear", align_corners=False)


@torch.no_grad()
def look(net, xs, v=None):
    """Reading and certainty (mean log-probability of the winning label over the frames that are not surely empty)."""
    out, conf = [None] * len(xs), np.zeros(len(xs)); g = {}
    for i, x in enumerate(xs): g.setdefault(x.shape[3], []).append(i)
    for ix in g.values():
        for b in range(0, len(ix), 128):
            k = ix[b:b + 128]; x = torch.cat([xs[i] for i in k]); x = x if v is None else view(x, v)
            p, a = net(x)[1].softmax(-1).max(-1); lp = p.clamp(min=1e-6).log(); m = ((a > 0) | (p < .98)).float()
            c = (lp * m).sum(1) / m.sum(1).clamp(min=1)
            for i, u, q in zip(k, a.cpu().numpy(), c.cpu().numpy()): out[i] = text(u).strip(); conf[i] = q
    return np.array(out, object), conf


for n in _a[1:]:
    net = load_reader(ROOT / f"ckpt/{n}.pt", "small").cuda(); s = np.array(src)
    for lab, xs, T, masks in (("synthetic", SX, ST, {"synthetic": np.ones(len(SX), bool)}), ("real", RX, RT, {d: s == d for d in ("sroie", "cord")})):
        V = {None: look(net, xs), **{k: look(net, xs, v) for k, v in VIEWS.items()}}
        for d, m in masks.items():
            good = lambda o: np.array([(a.upper() == b.upper()) if d == "sroie" else a == b for a, b in zip(o, T)], float)[m]
            G = {k: good(o) for k, (o, _) in V.items()}; C = {k: c[m] for k, (_, c) in V.items()}; g0, c0 = G[None], C[None]
            print(f"{n} {d}: first look {100 * g0.mean():.2f}   " + "  ".join(f"{k} alone {100 * G[k].mean():.2f}" for k in VIEWS), flush=True)
            for ks in (["w0.8"], ["w1.25"], ["w0.8", "w1.25"], ["w0.8", "w1.25", "w1.5", "contrast"]):
                for thr in (-.3, -.1, 0.):
                    low = c0 < thr if thr < 0 else np.ones(len(c0), bool); best, bc = g0.copy(), c0.copy()
                    for k in ks: w = low & (C[k] > bc); best[w] = G[k][w]; bc[w] = C[k][w]
                    df = 100 * (best - g0)
                    print(f"    {'+'.join(ks):28s} thr {thr:5.2f}  {100 * best.mean():.2f}  gain {df.mean():+.2f}+-{df.std() / len(df) ** .5:.2f}  extra reads/line {len(ks) * low.mean():.2f}")
print("DONE")
