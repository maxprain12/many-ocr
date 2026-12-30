"""Diffusion between two readers, done right (H24), and the diffusion as a judge (H25).
H18 compared both readings frame by frame, and two different readers never put a letter on the same frame: it hid about 80 % of the line, so
the diffusion had almost no context to use. Here both readings are aligned letter by letter and only the frames of each clash are hidden.
  python tools/run.py clashfix train NAME diffusion|plain [--seed S] [--epochs E] [--limit N] [--pre textpre]     (same network and loop as twolook.py)
  python tools/run.py clashfix audit                 how much is hidden now, on validation
  python tools/run.py clashfix eval NAME ...         VALIDATION, paired: against the same network without diffusion (plain) and against many-ocr-07 (vote)
     write   the refiner writes whatever it wants on the hidden frames
     judge   H25: it cannot invent; it only says which of the two readings of each clash is more likely, in context (CTC likelihood)"""
import argparse, sys

import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein

import twolook
from data import ROOT
from model import MASK, Refiner

dev = "cuda"


def runs(a):
    e = np.flatnonzero(np.diff(a)) + 1; b = np.concatenate([[0], e]); e = np.concatenate([e, [len(a)]])
    return [(int(a[i]), int(i), int(j)) for i, j in zip(b, e) if a[i] > 0]


def windows(c, o):
    """Canvas c and other reading o (frame labels) -> letters of both, opcodes, and one [lo, hi) of canvas frames per clash."""
    C, O = runs(c), runs(o); x, y = [r[0] for r in C], [r[0] for r in O]; ops = [(q.tag, q.src_start, q.src_end, q.dest_start, q.dest_end) for q in Levenshtein.opcodes(x, y)]; W = []
    for t, i, j, k, l in ops:
        if t == "equal": continue
        lo = C[i - 1][2] if i else 0; hi = C[j][1] if j < len(C) else len(c); need = 2 * max(j - i, l - k) + 1
        while hi - lo < need and (lo > 0 or hi < len(c)): lo, hi = max(0, lo - 1), min(len(c), hi + 1)      # room for what the canvas did not see
        W.append((lo, hi))
    return x, y, ops, W


def clash(u1, a2, best):
    """Drop-in for twolook.clash: frames of the canvas (best) inside a clash."""
    c = best.cpu().numpy(); u, v = u1.cpu().numpy(), a2.cpu().numpy(); m = np.zeros(c.shape, bool)
    for i in range(len(c)):
        o = v[i] if np.array_equal(c[i], u[i]) else u[i]
        for lo, hi in windows(c[i], o)[3]: m[i, lo:hi] = True
    return torch.from_numpy(m).to(best.device)


def logp(r, h, lb, state, m):
    """The refiner speaks only on hidden frames; elsewhere the canvas reader keeps its own probabilities."""
    base = lb.log_softmax(-1); return torch.where(m[..., None], (r(h, state) + base).log_softmax(-1), base)


def ctc(lp, k, seqs):
    """Log-likelihood of every seqs[j] under line k[j]."""
    if not seqs: return np.zeros(0)
    L = torch.tensor([len(s) for s in seqs]); Y = torch.tensor([c for s in seqs for c in s], dtype=torch.long)
    x = lp[torch.tensor(k, device=lp.device)].transpose(0, 1).float().cpu()
    return -F.ctc_loss(x, Y, torch.full((len(seqs),), x.shape[0]), L, reduction="none").numpy()


@torch.no_grad()
def evaluate(names, a, audit=False):
    from bench import text
    from vote import TT, THR, XS, dom, look, right, show, vote
    net, net2, denc = twolook.readers(a); R = {}; N = len(XS); st = lambda z: text(np.array([q for c in z for q in (c, 0)] or [0])).strip()
    for n in names: R[n] = Refiner(denc).to(dev).eval(); R[n].load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt"))
    f, g2 = look(net, False), look(net2, True); go = np.array([x[2] < THR for x in f]); one = [text(x[0]).strip() for x in f]
    ref = [vote(x, y, "line-tilt") if q else o for x, y, q, o in zip(f, g2, go, one)]; out = {}; hid = np.full((N, 2), np.nan); g = {}
    for i in np.flatnonzero(go): g.setdefault(XS[i].shape[3], []).append(i)
    for ix in g.values():
        for b in range(0, len(ix), 128):
            k = ix[b:b + 128]; h, l1, l2, lb, u1, a2, c1, c2, best = twolook.looks(net, torch.cat([XS[i] for i in k]), net2)
            m = clash(u1, a2, best); u, v, q = u1.cpu().numpy(), a2.cpu().numpy(), best.cpu().numpy(); M = m.cpu().numpy(); jobs = []
            for r, i in enumerate(k):
                x, y, ops, W = windows(q[r], v[r] if np.array_equal(q[r], u[r]) else u[r])
                if W:
                    C = runs(q[r]); hid[i] = np.mean([M[r, s:e].any() for _, s, e in C] or [0]), min(1, sum(max(o[2] - o[1], o[4] - o[3]) for o in ops if o[0] != "equal") / max(1, len(C)))
                    if len(W) <= 12: jobs.append((r, i, x, y, ops))
            if audit: continue
            for n, net_ in R.items():
                plain = "plain" in n; full = torch.full_like(best, MASK)
                for steps in ((1,) if plain else (1, 4)):       # write: the surest hidden frames first, then the rest seeing them
                    s = torch.where(m, MASK, best); left = m.clone()
                    for t in range(steps):
                        p, w = logp(net_, h, lb, full if plain else s, m).exp().max(-1); p = p.masked_fill(~left, -1)
                        kth = torch.ceil(left.sum(1, keepdim=True) / (steps - t)).long().clamp(min=1); pick = left & (p >= p.sort(1, descending=True)[0].gather(1, kth - 1)) if t < steps - 1 else left
                        s = torch.where(pick, w, s); left = left & ~pick
                    o = out.setdefault(f"{n} write {steps}", list(ref))
                    for i, w, any_ in zip(k, s.cpu().numpy(), M.any(1)):
                        if any_: o[i] = text(w).strip()
                lp = logp(net_, h, lb, full if plain else torch.where(m, MASK, best), m); K, S, idx = [], [], []
                for r, i, x, y, ops in jobs:                    # judge: start from the canvas letters and flip one clash at a time
                    for z in [None] + [o for o in ops if o[0] != "equal"]:
                        K.append(r); idx.append((i, z)); S.append([c for o in ops for c in (y[o[3]:o[4]] if o == z else x[o[1]:o[2]])])
                sc = ctc(lp, K, S); base = {i: v_ for (i, z), v_ in zip(idx, sc) if z is None}; d = {(i, z): v_ - base[i] for (i, z), v_ in zip(idx, sc) if z is not None}
                o = out.setdefault(f"{n} judge", list(ref))
                for r, i, x, y, ops in jobs: o[i] = st([c for w in ops for c in (y[w[3]:w[4]] if d.get((i, w), 0) > 0 else x[w[1]:w[2]])])
    for d, lab in enumerate(("synthetic", "sroie", "cord")):
        w = hid[(dom == d) & ~np.isnan(hid[:, 0])]; print(f"{lab:10s} lines with a clash {len(w)} of {(dom == d).sum()}; letters hidden {100 * w[:, 0].mean():.0f}% (median {100 * np.median(w[:, 0]):.0f}%), letters that differ {100 * w[:, 1].mean():.0f}%")
    if audit: return
    ref = [right(ref)]; G = {}
    for n in out: G.setdefault(n.replace("_s0", "").replace("_s1", ""), []).append(right(out[n]))
    for n in G: show(f"{n} [{len(G[n])}] vs vote", G[n], ref)
    for n in G:
        fam, how = n.split(" ", 1)
        if "plain" in fam: continue
        pl = [q for q in G if "plain" in q and q.split(" ", 1)[1][:5] == how[:5]]
        if pl: show(f"{n} vs plain", G[n], G[pl[0]])
        un = [q for q in G if "diff" in q and q.split(" ", 1)[1] == how]
        if "text" in fam and un: show(f"{n} vs untaught", G[n], G[un[0]])
    print("EVALDONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["train", "eval", "audit"]); p.add_argument("names", nargs="*")
    p.add_argument("--reader", default="v8_long"); p.add_argument("--second", default="v6_big"); p.add_argument("--pre", default="")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--epochs", type=int, default=2); p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(); a.align = True
    if a.cmd == "train": a.name, a.mode = a.names; assert a.mode in ("diffusion", "plain"); twolook.train(a)
    else: evaluate(a.names, a, a.cmd == "audit")
