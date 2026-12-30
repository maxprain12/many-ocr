"""Quick accuracy (no latency) of readers at their real inference width.   python tools/run.py evalgpu NAME[:arch] ...
synthetic validation (train.py's 8,000 lines and noise, but padded as in inference) and real_val (SROIE train receipts held out + CORD validation)."""
import sys

import numpy as np
import torch

from bench import text
from bench_real import prep
from data import CHARS, D, ROOT
from model import READERS, Reader
from real import load
from train import NVAL, augment

z = np.load(D / "train.npz"); X, W, Y, L = (z[k][-NVAL:] for k in "XWYL"); del z
A = augment(torch.from_numpy(X).cuda(), torch.Generator("cuda").manual_seed(1))
S = [A[i:i + 1, :, :, :min(384, (int(W[i]) + 16 + 7) // 8 * 8)] for i in range(NVAL)]; ST = ["".join(CHARS[c - 1] for c in Y[i, :L[i]]) for i in range(NVAL)]
rx, RT, src = load("real_val"); R = [torch.from_numpy(prep(a)).cuda() for a in rx]


def read(net, xs):
    out = [None] * len(xs); g = {}
    for i, x in enumerate(xs): g.setdefault(x.shape[3], []).append(i)
    with torch.no_grad():
        for ix in g.values():
            for b in range(0, len(ix), 128):
                k = ix[b:b + 128]
                for i, a in zip(k, net(torch.cat([xs[i] for i in k]))[1].argmax(-1).cpu().numpy()): out[i] = text(a).strip()
    return out


for full in sys.argv[1:]:
    n, _, arch = full.partition(":"); net = Reader(**READERS[arch or "small"]).cuda().eval(); net.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt"))
    s = np.mean([a == b.strip() for a, b in zip(read(net, S), ST)]); r = read(net, R)
    q = [100 * np.mean([(a.upper() == b.upper()) if d == "sroie" else a == b for a, b, c in zip(r, RT, src) if c == d]) for d in ("sroie", "cord")]
    print(f"{full:24s} synthetic {100 * s:.2f}  sroie {q[0]:.2f}  cord {q[1]:.2f}", flush=True)
print("DONE")
