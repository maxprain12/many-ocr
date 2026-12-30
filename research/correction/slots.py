"""From lines to a receipt made of letters (H28).   python tools/run.py slots synth|sroie|val [--limit RECEIPTS]   ->  data/slots_*.pt
Both readers of many-ocr-07 read every line exactly as in the released cascade. A receipt becomes one row of slots, line after line:
one slot per letter (the two readings aligned), and an empty slot on each side of a doubtful one, so that a missing letter can come back.
Only the doubtful slots carry image features. The target of each slot comes from aligning the row with the true text."""
import argparse, os, time

import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein

from data import CHARS, D, NCLS, ROOT, STOI
from model import load_reader
from train3 import photo
from twolook import second

TAU, THR, dev = .9, -.06, "cuda"
SMALL, BIG, TAG = (os.environ.get(k, v) for k, v in (("SLOT_SMALL", "v8_long"), ("SLOT_BIG", "v6_big"), ("SLOT_TAG", "")))      # which readers, and a mark for their files
NL = NCLS + 1                  # state symbols: 0 empty, 1.. letters, NCLS = MASK, NCLS + 1 = end of line


def runs(a):
    e = np.flatnonzero(np.diff(a)) + 1; b = np.concatenate([[0], e]); e = np.concatenate([e, [len(a)]])
    return [(int(a[i]), int(i), int(j)) for i, j in zip(b, e) if a[i] > 0]


def line(f, g):
    """f, g = (frame labels, log-probability of the winner, certainty) of each reader; g is None if the big one was not called.
    -> [a, b, winner, doubtful, frames of f, frames of g]"""
    A = runs(f[0]); T = len(f[0]); lp = f[1]; pa = [lp[s:e].max() for _, s, e in A]; S = []
    gap = lambda R, i, T: (min(max(0, (R[i - 1][2] if i else 0) - 1), T - 1), min(T, (R[i][1] if i < len(R) else T) + 1))      # frames between two letters
    if g is None: S = [[c, c, c, pa[k] < LT, (s, e), None] for k, (c, s, e) in enumerate(A)]
    else:
        B = runs(g[0]); U = len(g[0]); pb = [g[1][s:e].max() for _, s, e in B]
        def sure(r, R, i, j):
            lo = R[i - 1][2] if i else 0; hi = R[j][1] if j < len(R) else len(r[1]); v = r[1][lo:hi]
            if not len(v): return 0.
            k = (r[0][lo:hi] > 0) | (v < np.log(.98)); return float(v[k].mean()) if k.any() else 0.
        for o in Levenshtein.opcodes([x[0] for x in A], [x[0] for x in B]):
            i, j, k, l = o.src_start, o.src_end, o.dest_start, o.dest_end; eq = o.tag == "equal"
            win = eq or not sure(g, B, k, l) + g[2] > sure(f, A, i, j) + f[2]                                                # the vote of many-ocr-07
            for q in range(max(j - i, l - k)):
                x, y = i + q < j, k + q < l; a = A[i + q][0] if x else 0; b = B[k + q][0] if y else 0
                S.append([a, b, a if win else b, not eq or min(pa[i + q], pb[k + q]) < LT, A[i + q][1:] if x else gap(A, j, T), B[k + q][1:] if y else gap(B, l, U)])
    out = []
    for q, s in enumerate(S):                                                                                               # empty slots around doubts
        if s[3] or (q and S[q - 1][3]):
            p = S[q - 1] if q else None; mid = lambda z, T: (max(0, (p[z][1] if p else 0) - 1), max(1, min(T, s[z][0] + 1)))
            fr = [mid(4, T), mid(5, len(g[0])) if g else None]; fr = [(min(v), max(max(v), min(v) + 1)) if v else None for v in fr]; out.append([0, 0, 0, True] + fr)
        out.append(s)
    if S and S[-1][3]: s = S[-1]; out.append([0, 0, 0, True, (min(s[4][1], T - 1), min(s[4][1] + 3, T)), (min(s[5][1], len(g[0]) - 1), min(s[5][1] + 3, len(g[0]))) if g else None])
    return out


LT = np.log(TAU)


def target(S, t, fold):
    """Letter of every slot in the true text t (labels), or None if the line was read too badly to teach anything."""
    up = lambda c: STOI[CHARS[c - 1].upper()] if fold and c and CHARS[c - 1].upper() in STOI else c
    w = [s[2] for s in S if s[2]]
    if [up(c) for c in w] == t: return [s[2] for s in S]
    if not S or Levenshtein.distance([up(c) for c in w], t) > max(2, .5 * len(t)): return None
    n, m = len(S), len(t); INF = 1e9; C = [[INF] * (m + 1) for _ in range(n + 1)]; P = [[0] * (m + 1) for _ in range(n + 1)]; C[0] = [2. * j for j in range(m + 1)]
    for i, (a, b, v, d, *_) in enumerate(S, 1):
        a, b, v = up(a), up(b), up(v); e = 0 if not v else .2 if not (a and b) else 1 if d else 3; far = 1. if d else 3.; c0, c1 = C[i - 1], C[i]
        for j in range(m + 1):
            x, k = c0[j] + e, 0
            if j:
                y = c0[j - 1] + (0 if v == t[j - 1] else .2 if t[j - 1] in (a, b) else far)
                if y <= x: x, k = y, 1
                if c1[j - 1] + 2 < x: x, k = c1[j - 1] + 2, 2
            c1[j], P[i][j] = x, k
    y, i, j = [0] * n, n, m; low = fold and sum(CHARS[c - 1].islower() for c in w) > sum(CHARS[c - 1].isupper() for c in w)
    while i:
        k = P[i][j]
        if k == 2: j -= 1; continue
        if k == 1:
            c = t[j - 1]; own = [q for q in (S[i - 1][2], S[i - 1][0], S[i - 1][1]) if q and up(q) == c]; y[i - 1] = own[0] if own else STOI.get(CHARS[c - 1].lower(), c) if low else c; j -= 1
        i -= 1
    return y


@torch.no_grad()
def build(lines, name, fold, aug):
    """lines: list of (receipt, uint8 or float tensor 1,1,32,W, true text or None, evaluated)."""
    t0 = time.time(); small, big = load_reader(ROOT / f"ckpt/{SMALL}.pt").to(dev), load_reader(ROOT / f"ckpt/{BIG}.pt", "big").to(dev); n = len(lines); keep = [None] * n; g = {}
    for i, l in enumerate(lines): g.setdefault(l[1].shape[-1], []).append(i)
    F_, V_, meta = [], [], [None] * n; base = 0
    for ix in g.values():
        for b in range(0, len(ix), 128):
            k = ix[b:b + 128]; x = torch.cat([lines[i][1] for i in k]).to(dev); x = photo(x[:, 0]) if aug else x
            h1, l1 = small(x); q1 = l1.float().softmax(-1); p, a = q1.max(-1); lp = p.clamp(min=1e-6).log(); m = ((a > 0) | (p < .98)).float(); c = (lp * m).sum(1) / m.sum(1).clamp(min=1)
            go = (c < THR).nonzero()[:, 0]; pos = {int(v): j for j, v in enumerate(go)}; a, lp, c = a.cpu().numpy(), lp.cpu().numpy(), c.cpu().numpy()
            if len(go):
                h2, l2 = big(second(x[go])); q2 = l2.float().softmax(-1); p2, a2 = q2.max(-1); lp2 = p2.clamp(min=1e-6).log(); m = ((a2 > 0) | (p2 < .98)).float()
                c2 = ((lp2 * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy(); a2, lp2 = a2.cpu().numpy(), lp2.cpu().numpy()
            else: h2 = q2 = None
            J = []
            for r, i in enumerate(k):
                j = pos.get(r); S = line((a[r], lp[r], float(c[r])), None if j is None else (a2[j], lp2[j], float(c2[j]))); fi = []
                for s in S:
                    if s[3]: fi.append(base + len(J)); J.append((r, *s[4], *((j, *s[5]) if j is not None else (-1, 0, 1))))
                    else: fi.append(-1)
                meta[i] = (S, fi)
            if not J: continue
            J = torch.tensor(J, device=dev); base += len(J)
            def pool(h, q, r, s, e):                          # mean of the features and best evidence of each letter over the frames of the slot
                T = h.shape[1]; fr = torch.arange(T, device=dev); out, pr = [], []
                for z in range(0, len(r), 2048):
                    M = (fr >= s[z:z + 2048, None]) & (fr < e[z:z + 2048, None]); hh = h[r[z:z + 2048]].float(); qq = q[r[z:z + 2048]]
                    out.append((hh * M[..., None]).sum(1) / M.sum(1, keepdim=True).clamp(min=1)); v = qq.masked_fill(~M[..., None], 0).amax(1); v[:, 0] = qq[..., 0].masked_fill(~M, 1).amin(1); pr.append(v / v.sum(1, keepdim=True).clamp(min=1e-6))
                return torch.cat(out), torch.cat(pr)
            f1, v1 = pool(h1, q1, J[:, 0], J[:, 1], J[:, 2]); two = J[:, 3] >= 0; f2 = torch.zeros(len(J), big.d, device=dev); v = v1.clone()
            if two.any(): o, w = pool(h2, q2, J[two, 3], J[two, 4], J[two, 5]); f2[two] = o; v[two] = (v1[two] + w) / 2
            F_.append(torch.cat([f1, f2], 1).half().cpu()); V_.append(v.half().cpu())
    A = {q: [] for q in ("a", "b", "w", "d", "f", "y", "ln", "col", "doc")}; bad = 0; last = None; ln = 0
    for i in range(n):
        S, fi = meta[i]; t = lines[i][2]; y = target(S, [STOI[c] for c in t], fold) if t is not None else None; bad += y is None; ln = 0 if lines[i][0] != last else ln + 1; last = lines[i][0]
        for q, s in enumerate(S):
            for key, v in zip(A, (s[0], s[1], s[2], int(s[3]), fi[q], -1 if y is None else y[q], ln, q, lines[i][0])): A[key].append(v)
            A.setdefault("line", []).append(i)
        for key, v in zip(("a", "b", "w", "d", "f", "y", "ln", "col", "doc", "line"), (NL, NL, NL, 0, -1, -1, ln, len(S), lines[i][0], i)): A.setdefault(key, []).append(v)
    out = {k: torch.tensor(v) for k, v in A.items()}; out.update(feat=torch.cat(F_), prob=torch.cat(V_), text=[l[2] for l in lines], ev=[l[3] for l in lines])
    d, y = out["d"] > 0, out["y"]; u = d & (y >= 0); torch.save(out, D / f"slots{TAG}_{name}.pt")
    print(f"{name}: {len(set(l[0] for l in lines))} receipts, {n} lines ({bad} without target), {len(y)} slots, doubtful {100 * d.float().mean():.1f}%, the vote is wrong on {100 * (out['w'][u] != y[u]).float().mean():.1f}% of them, "
          f"wrong where sure {100 * (out['w'][~d & (y >= 0)] != y[~d & (y >= 0)]).float().mean():.2f}%, features {out['feat'].numel() * 2 / 1e9:.1f} GB, {time.time() - t0:.0f}s", flush=True)


def real(split, lo, hi):
    """Every line of the receipts, top to bottom, including those the scored set left out: they are context."""
    import pyarrow.parquet as pq
    from bench_real import prep
    from data import clean
    from real import R, cord, sroie
    N = pq.ParquetFile(R / "sroie/train.parquet").metadata.num_rows
    it = cord("cord/validation.parquet") if split == "cord" else sroie("sroie/train.parquet", lo % N, N if hi is None else hi % N)
    return [(i, torch.from_numpy(prep(a)), t.strip() if clean(t) == t.strip() and t.strip() else None, a) for i, a, t in it if a is not None and t.strip()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what"); p.add_argument("--limit", type=int, default=0); a = p.parse_args(); torch.manual_seed(5)
    if a.what == "synth":
        z = np.load(D / "rdocs.npz"); X, W, Y, L, doc = (z[k] for k in ("X", "W", "Y", "L", "doc")); ids = np.unique(doc); hold = set(ids[-600:].tolist()); lim = set(ids[:a.limit].tolist()) if a.limit else None
        mk = lambda i: (int(doc[i]), torch.from_numpy(X[i:i + 1, None, :, :min(384, (int(W[i]) + 23) // 8 * 8)]), "".join(CHARS[c - 1] for c in Y[i, :L[i]]), True)
        for nm, sel in (("synth_val", lambda q: q in hold), ("synth", lambda q: q not in hold and (lim is None or q in lim))): build([mk(i) for i in range(len(L)) if sel(int(doc[i]))], nm, False, True)
    elif a.what == "sroie":
        R = [(i, x, t, False) for i, x, t, _ in real("sroie", 0, -60)]
        if a.limit: R = [r for r in R if r[0] < a.limit]
        build(R, "sroie", True, False)
        build([(i, ((x + 1) * 127.5).clamp(0, 255).to(torch.uint8), t, e) for i, x, t, e in R], "sroie_photo", True, True)
    else:
        z = np.load(D / "real_val.npz"); sh = z["shape"].astype(np.int64)
        for s in ("sroie", "cord"):
            left = {}
            for d, h, t, q in zip(z["doc"], map(tuple, sh), z["text"], z["src"]):
                if q == s: left[(int(d), h, str(t))] = left.get((int(d), h, str(t)), 0) + 1
            out = []
            for i, x, t, im in real(s, -60, None):
                k = (i, tuple(im.shape), t); e = left.get(k, 0) > 0; left[k] = left.get(k, 0) - 1; out.append((i, x, t, e))
            print(s, "scored lines found again", sum(o[3] for o in out), "of", int((z["src"] == s).sum())); build(out, f"val_{s}", s == "sroie", False)
    print("SLOTSDONE", a.what)
