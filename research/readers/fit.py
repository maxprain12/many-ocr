"""Does the small reader lack training/size or lack data? Lines read without error on lines it HAS studied against lines of the same source it has not.
A small gap with many errors on both sides = it has not even learnt its own lines (too little training or too small). A big gap = too few different lines.
  python tools/run.py fit NAME:arch ...      no augmentation, plain greedy reading, one look, no corrector. Nothing is chosen here."""
import sys

import numpy as np
import torch

from data import CHARS, D, STOI
from model import load_reader
from train import NVAL

dev = "cuda"; SP = STOI[" "]


def read(net, X, W):
    out = [None] * len(X); B = (np.asarray(W).astype(int) + 16 + 31) // 32 * 32; B = np.minimum(B, X.shape[2])
    for b in np.unique(B):
        i = np.flatnonzero(B == b)
        for k in range(0, len(i), 400):
            j = i[k:k + 400]; x = (torch.from_numpy(X[j][:, :, :b]).to(dev).float()[:, None] / 255 - .5) * 2
            with torch.no_grad(): a = net(x)[1].argmax(-1).cpu().numpy()
            for r, v in zip(j, a): out[r] = [c for t, c in enumerate(v) if c and (t == 0 or c != v[t - 1])]
    return out


def acc(net, X, W, Y, L, up=False, blind=False):
    f = lambda s: "".join(CHARS[c - 1] for c in s if not (blind and c == SP)).strip(); u = str.upper if up else str
    R = read(net, X, W); ok = np.array([u(f(r)) == u(f(y[:l])) for r, y, l in zip(R, Y, L)]); return 100 * ok.mean(), 100 * ok.std() / len(ok) ** .5, len(ok)


def pick(name, lo=0, hi=None, n=4000):
    z = np.load(D / f"{name}.npz"); m = len(z["W"]); q = np.arange(m)[lo:hi]; i = np.sort(np.random.default_rng(0).choice(q, min(n, len(q)), False)); return z["X"][i], z["W"][i], z["Y"][i].astype(int), z["L"][i].astype(int)


if __name__ == "__main__":
    from bench_real import prep
    from real import load
    from rapidfuzz.distance import Levenshtein  # noqa: F401  (same environment as bench_real.py)
    X, T, S = load("real_val"); S = np.array(S)
    sets = {"synthetic, studied": (pick("train", 0, -NVAL), {}), "synthetic, new": (pick("train", -NVAL), {}), "SROIE, studied": (pick("real_train32"), dict(up=True)), "CORU photos, studied": (pick("coru"), dict(blind=True))}
    for a in sys.argv[1:]:
        n, _, arch = a.partition(":"); net = load_reader(f"ckpt/{n}.pt", arch or "small").to(dev); print("==", n, flush=True)
        for k, (d, kw) in sets.items(): print(f"{k:24} {'%.1f +- %.1f   n %d' % acc(net, *d, **kw)}", flush=True)
        for s, up in (("sroie", True), ("cord", False)):
            i = np.flatnonzero(S == s); ok = []
            for j in i:
                with torch.no_grad(): v = net(torch.from_numpy(prep(X[j])).to(dev))[1].argmax(-1)[0].cpu().numpy()
                t = "".join(CHARS[c - 1] for q, c in enumerate(v) if c and (q == 0 or c != v[q - 1])).strip(); ok.append(t.upper() == T[j].upper() if up else t == T[j])
            ok = np.array(ok); print(f"{s + ', new':24} {100 * ok.mean():.1f} +- {100 * ok.std() / len(ok) ** .5:.1f}   n {len(ok)}", flush=True)
    print("FITDONE")
