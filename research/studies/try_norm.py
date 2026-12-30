"""Free lunch check: does stretching the contrast of a line before reading help?  VALIDATION only.  python tools/run.py try_norm NAME ..."""
import sys

import numpy as np
import torch

from bench import text
from bench_real import prep
from data import ROOT
from model import Reader
from real import load

X, T, S = load("real_val")


def stretch(a, lo, hi, dark):
    p, q = np.percentile(a, [lo, hi]); b = np.clip((a.astype(np.float32) - p) / max(q - p, 8), 0, 1)
    if dark and np.median(b) < .5: b = 1 - b
    return (b * 255).astype(np.uint8)


V = {"as is": lambda a: a, "stretch 0-100": lambda a: stretch(a, 0, 100, False), "stretch 1-99": lambda a: stretch(a, 1, 99, False), "stretch 1-90": lambda a: stretch(a, 1, 90, False), "1-90 + polarity": lambda a: stretch(a, 1, 90, True)}
for n in sys.argv[1:]:
    net = Reader().cuda().eval(); net.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt"))
    for v, f in V.items():
        with torch.no_grad(): r = [text(net(torch.from_numpy(prep(f(a))).cuda())[1][0].argmax(-1).cpu().numpy()).strip() for a in X]
        q = [100 * np.mean([(a.upper() == b.upper()) if d == "sroie" else a == b for a, b, c in zip(r, T, S) if c == d]) for d in ("sroie", "cord")]
        print(f"{n} {v:16s} sroie {q[0]:.2f} cord {q[1]:.2f}", flush=True)
