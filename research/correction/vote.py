"""Voting letter by letter (H20), on VALIDATION, paired, nothing trained.   python tools/run.py vote OLD1,OLD2 NEW1,NEW2 BIG1,BIG2
The cascade keeps the whole line of the surer reader. Here both readings are aligned and each clash is settled on its own: the reader that
is surer over the frames of that clash wins. Control: the cascade as it is, same threshold, same calls. It also compares the cascade built
on the NEW small readers with the one built on the OLD ones, line by line."""
import sys

import numpy as np
import torch

_a, sys.argv = sys.argv, ["research/correction/reread.py"]
from reread import RT, RX, ST, SX, ROOT, load_reader, src
from bench import text
from rapidfuzz.distance import Levenshtein
from twolook import second
sys.argv = _a
s = np.array(src); XS, TT = list(SX) + list(RX), list(ST) + list(RT)
dom = np.concatenate([np.zeros(len(SX), int), np.where(s == "sroie", 1, 2)]); THR = -.06


@torch.no_grad()
def look(net, wide):
    out = [None] * len(XS); g = {}
    for i, x in enumerate(XS): g.setdefault(x.shape[3], []).append(i)
    for ix in g.values():
        for b in range(0, len(ix), 128):
            k = ix[b:b + 128]; x = torch.cat([XS[i] for i in k]); x = second(x) if wide else x
            p, a = net(x)[1].float().softmax(-1).max(-1); lp = p.clamp(min=1e-6).log(); m = ((a > 0) | (p < .98)).float()
            c = (lp * m).sum(1) / m.sum(1).clamp(min=1)
            for i, u, v, w in zip(k, a.cpu().numpy(), lp.cpu().numpy(), c.cpu().numpy()): out[i] = (u, v, float(w))
    return out


def runs(a):
    """[label, first frame, end frame) of every character read."""
    e = np.flatnonzero(np.diff(a)) + 1; b = np.concatenate([[0], e]); e = np.concatenate([e, [len(a)]])
    return [(int(a[i]), i, j) for i, j in zip(b, e) if a[i] > 0]


def vote(f, g, how):
    """Labels of the merged reading; f and g = (frame labels, frame log-probabilities, certainty of the line)."""
    A, B = runs(f[0]), runs(g[0]); out = []
    def sure(r, R, i, j):
        lo = R[i - 1][2] if i else 0; hi = R[j][1] if j < len(R) else len(r[1])      # from the last agreed character to the next one
        v = r[1][lo:hi]
        if not len(v): return 0.
        if how == "min": return float(v.min())
        k = (r[0][lo:hi] > 0) | (v < np.log(.98)); return float(v[k].mean()) if k.any() else 0.
    for o in Levenshtein.opcodes([x[0] for x in A], [x[0] for x in B]):
        if o.tag == "equal": out += [x[0] for x in A[o.src_start:o.src_end]]; continue
        a, b = sure(f, A, o.src_start, o.src_end), sure(g, B, o.dest_start, o.dest_end)
        if how == "line-tilt": a, b = a + f[2], b + g[2]                              # the certainty of the whole line also counts
        out += [x[0] for x in (B[o.dest_start:o.dest_end] if b > a else A[o.src_start:o.src_end])]
    z = np.zeros(2 * len(out), int); z[::2] = out; return text(z).strip()


def right(o): return np.array([(a.upper() == t.upper()) if d == 1 else a == t for a, t, d in zip(o, TT, dom)], float)


def show(lab, v, base):
    d = 100 * (np.mean(v, 0) - np.mean(base, 0)); r = []
    for k, n in enumerate(("synthetic", "sroie", "cord")):
        m = dom == k; r.append(f"{n} {100 * np.mean(v, 0)[m].mean():.2f} ({d[m].mean():+.2f}+-{d[m].std() / m.sum() ** .5:.2f})")
    print(f"{lab:34s} " + "  ".join(r), flush=True)


if __name__ == "__main__":
    O, N, BG = (v.split(",") for v in _a[1:4]); big = [look(load_reader(ROOT / f"ckpt/{n}.pt", "big").cuda(), True) for n in BG]; R = {}
    for lab, ns in (("old", O), ("new", N)):
        for n in ns:
            f = look(load_reader(ROOT / f"ckpt/{n}.pt", "small").cuda(), False); go = [x[2] < THR for x in f]; one = [text(x[0]).strip() for x in f]
            for g in big:
                R.setdefault(lab, []).append(right([text((y if q and y[2] > x[2] else x)[0]).strip() for x, y, q in zip(f, g, go)]))
                for how in ("min", "mean", "line-tilt"): R.setdefault(f"{lab} vote {how}", []).append(right([vote(x, y, how) if q else o for x, y, q, o in zip(f, g, go, one)]))
    print("each row: accuracy (difference)"); show("cascade, new small vs old small", R["new"], R["old"])
    for lab in ("old", "new"):
        for how in ("min", "mean", "line-tilt"): show(f"{lab}: vote {how} vs cascade", R[f"{lab} vote {how}"], R[lab])
    print("VOTEDONE")
