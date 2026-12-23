"""What a reader gets wrong on VALIDATION receipts (never the test split):  python errs_val.py NAME[:arch]"""
import collections, sys

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from bench import text
from bench_real import prep
from data import ROOT
from model import READERS, Reader
from real import load

n, _, arch = sys.argv[1].partition(":")
net = Reader(**READERS[arch or "small"]).cuda().eval(); net.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt"))
X, T, S = load("real_val"); sys.stdout.reconfigure(encoding="utf-8")
C = collections.Counter(); kinds = collections.Counter(); bad = []; N = 0; ns = 0
with torch.no_grad():
    for a, t, s in zip(X, T, S):
        if s != "cord": continue
        N += 1; r = text(net(torch.from_numpy(prep(a)).cuda())[1][0].argmax(-1).cpu().numpy()).strip()
        if r == t: continue
        bad.append((t, r, a.shape))
        ns += r.replace(" ", "") == t.replace(" ", "")
        for o in Levenshtein.editops(t, r):
            C[(o.tag, t[o.src_pos] if o.tag != "insert" else "", r[o.dest_pos] if o.tag != "delete" else "")] += 1
print("cord val", N, "wrong", len(bad), "only spaces", ns, "only case", sum(a.lower() == b.lower() for a, b, _ in bad),
      "numeric lines wrong", sum(not any(c.isalpha() for c in a) for a, _, _ in bad))
print(C.most_common(45))
rng = np.random.default_rng(0)
for i in rng.permutation(len(bad))[:45]: print(repr(bad[i][0]), "->", repr(bad[i][1]), bad[i][2])
print("aspect/char ok-vs-bad", np.median([a.shape[1] / a.shape[0] / max(1, len(t)) for a, t, s in zip(X, T, S) if s == "cord"]),
      np.median([w / h / max(1, len(t)) for t, _, (h, w) in bad]))
