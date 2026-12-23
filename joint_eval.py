"""VALIDATION accuracy of train3.py runs, contrast stretched or not, reader alone or with its training head kept as a gated refiner.
python joint_eval.py NAME[:arch] ...      Case is ignored on SROIE only. The +-  is one binomial standard error."""
import json, sys, time

import numpy as np
import torch

from bench import text
from bench_real import prep
from data import CHARS, D, ROOT
from model import MASK, READERS, Reader, Refiner, doubt
from real import load
from train import NVAL, augment

z = np.load(D / "train.npz"); X, W, Y, L = (z[k][-NVAL:] for k in "XWYL"); del z
A = augment(torch.from_numpy(X).cuda(), torch.Generator("cuda").manual_seed(1))
SX = [A[i:i + 1, :, :, :min(384, (int(W[i]) + 16 + 7) // 8 * 8)] for i in range(NVAL)]; ST = ["".join(CHARS[c - 1] for c in Y[i, :L[i]]).strip() for i in range(NVAL)]
rx, RT, src = load("real_val"); RX = [torch.from_numpy(prep(a)).cuda() for a in rx]


def st(x):
    lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True); return (x - lo) / (hi - lo).clamp(min=16 / 255) * 2 - 1


@torch.no_grad()
def read(net, head, mode, xs, tau, stretch):
    out = [None] * len(xs); g = {}; used = 0
    for i, x in enumerate(xs): g.setdefault(x.shape[3], []).append(i)
    for ix in g.values():
        for b in range(0, len(ix), 128):
            k = ix[b:b + 128]; x = torch.cat([xs[i] for i in k]); h, lg = net(st(x) if stretch else x); a = lg.argmax(-1)
            if head is not None:
                low = doubt(lg.softmax(-1))[0] > tau; m = low.clone(); m[:, 1:] |= low[:, :-1]; m[:, :-1] |= low[:, 1:]; used += int(m.any(1).sum())
                s = torch.full_like(a, MASK) if mode == "plain" else torch.where(m, MASK, a); a = torch.where(m, head(h, s).argmax(-1), a)
            for i, v in zip(k, a.cpu().numpy()): out[i] = text(v).strip()
    return out, used / len(xs)


def score(net, head, mode, tau, stretch):
    s, us = read(net, head, mode, SX, tau, stretch); r, ur = read(net, head, mode, RX, tau, stretch)
    ok = {"synthetic": [a == b for a, b in zip(s, ST)]}
    for d in ("sroie", "cord"): ok[d] = [(a.upper() == b.upper()) if d == "sroie" else a == b for a, b, c in zip(r, RT, src) if c == d]
    return {d: (100 * np.mean(v), 100 * np.std(v) / len(v) ** .5) for d, v in ok.items()}, us, ur


F = ROOT / "results_val.json"; res = json.loads(F.read_text()) if F.exists() else {}
for full in sys.argv[1:]:
    n, _, arch = full.partition(":"); net = Reader(**READERS[arch or "small"]).cuda().eval(); net.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt"))
    runs = [("reader", None, "", 0, False), ("reader, stretched", None, "", 0, True)]; f = ROOT / f"ckpt/{n}.aux.pt"
    if f.exists():
        head = Refiner(net.d).cuda().eval(); head.load_state_dict(torch.load(f)); mode = "plain" if "plain" in n else "diffusion"
        runs += [(f"+ {mode} head tau {t}, stretched", head, mode, t, True) for t in (.5, .2)]
    for lab, hd, mode, tau, s in runs:
        q, us, ur = score(net, hd, mode, tau, s); res[f"{n} | {lab}"] = {d: round(v[0], 2) for d, v in q.items()}
        print(f"{n:12s} {lab:38s} " + "  ".join(f"{d} {v:.2f}+-{e:.2f}" for d, (v, e) in q.items()) + (f"  used on {100 * ur:.0f}% of real lines" if hd else ""), flush=True)
F.write_text(json.dumps(res, indent=1)); print("DONE")
