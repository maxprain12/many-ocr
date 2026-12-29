"""Tiny OCR: conv CTC reader + masked-diffusion refiner over the CTC frame lattice.

The diffusion state is one label per 4-px frame (blank, character or MASK). Working on frames instead of
characters means no length prediction, and the refiner can insert and delete characters.
Related ideas: Imputer / Mask-CTC (speech), MDiff4STR, DODO, MinerU-Diffusion.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NCLS

MASK = NCLS                     # extra state symbol


def cbn(i, o, k, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, tuple(x // 2 for x in k), groups=g, bias=False), nn.BatchNorm2d(o))


class DS(nn.Module):
    """Depthwise-separable inverted block."""
    def __init__(s, i, o, stride=(1, 1), k=(3, 3), e=2):
        super().__init__()
        s.f = nn.Sequential(cbn(i, i * e, (1, 1)), nn.ReLU(), cbn(i * e, i * e, k, stride, i * e), nn.ReLU(),
                            cbn(i * e, o, (1, 1)))
        s.res = i == o and stride == (1, 1)

    def forward(s, x):
        return x + s.f(x) if s.res else s.f(x)


class Reader(nn.Module):
    """1x32xW image -> W/4 frames."""
    def __init__(s, w=(24, 48, 96, 160), n=(1, 2, 3, 4), ncls=NCLS, more=0, far=0, gate=""):
        super().__init__()
        a, b, c, d = w
        L = [cbn(1, a, (3, 3), (2, 2)), nn.ReLU()]
        L += [DS(a, a) for _ in range(n[0])] + [DS(a, b, (2, 2))]
        L += [DS(b, b) for _ in range(n[1])] + [DS(b, c, (2, 1))]
        L += [DS(c, c, k=(3, 5)) for _ in range(n[2])] + [DS(c, d, (2, 1))]
        s.cnn = nn.Sequential(*L)
        s.squeeze = nn.Sequential(nn.Conv2d(d, d, (2, 1), bias=False), nn.BatchNorm2d(d), nn.ReLU())
        s.ctx = nn.Sequential(*[DS(d, d, k=(1, 9)) for _ in range(n[3])])
        if more: s.more = nn.Sequential(*[DS(d, d, k=(1, 9)) for _ in range(more)]); [nn.init.zeros_(m.f[-1][1].weight) for m in s.more]     # start as "no change"
        if far: s.far = nn.Sequential(*[Block(d) for _ in range(far)]); [nn.init.zeros_(p) for m in s.far for l in (m.conv, m.o, m.ff[-1]) for p in l.parameters()]
        s.nm, s.nf, s.gate = more, far, gate                              # globalread.py: extra local blocks, or blocks where every frame sees the whole line
        s.head = nn.Linear(d, ncls)
        s.d = d + 4 * c                                     # size of the features handed to the refiner

    def forward(s, x):
        m = s.cnn[:-1](x)                                   # 4 rows per frame: accents and dots are still visible
        h = s.ctx(s.squeeze(s.cnn[-1](m)))
        if s.nm: h = s.more(h)
        h = h.squeeze(2).transpose(1, 2)
        if s.nf:
            f = s.far(h)
            if s.gate:                                      # v46_prep.py: the whole line only has a say where the local reading doubts
                g = ((1 - s.head(h).softmax(-1).amax(-1, keepdim=True)) * 2).clamp(max=1).detach()
                if s.gate == "line": g = g.mean(1, keepdim=True)
                f = h + g * (f - h)
            h = f
        return torch.cat([h, m.flatten(1, 2).transpose(1, 2)], 2), s.head(h)


class Block(nn.Module):
    def __init__(s, d, h=4):
        super().__init__()
        s.h = h
        s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.conv = nn.Conv1d(d, d, 9, padding=4, groups=d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(s, x):
        x = x + s.conv(s.n1(x).transpose(1, 2)).transpose(1, 2)
        B, T, D = x.shape
        q, k, v = s.qkv(s.n2(x)).reshape(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4).unbind(0)
        a = (q @ k.transpose(-1, -2) * (D // s.h) ** -0.5).softmax(-1)
        x = x + s.o((a @ v).transpose(1, 2).reshape(B, T, D))
        return x + s.ff(s.n3(x))


class Refiner(nn.Module):
    """Denoiser p(all frames | image features, partially masked frame labels)."""
    def __init__(s, denc, d=160, n=2):
        super().__init__()
        s.i, s.emb = nn.Linear(denc, d), nn.Embedding(NCLS + 1, d)
        s.b = nn.Sequential(*[Block(d) for _ in range(n)])
        s.n, s.head = nn.LayerNorm(d), nn.Linear(d, NCLS)

    def forward(s, feat, state):
        return s.head(s.n(s.b(s.i(feat) + s.emb(state))))


def doubt(P):
    """Real reading doubt per frame, P = B,T,C probabilities. Hesitating between a character and its own
    neighbours or blank is only a boundary, so that mass counts as certain; a character must also peak somewhere."""
    B, T, C = P.shape
    p, a = P.max(-1)
    t = torch.arange(T, device=P.device).expand(B, T)
    last = torch.where(a > 0, t, -1).cummax(1)[0]
    nxt = (T - 1) - torch.where(a.flip(1) > 0, t, -1).cummax(1)[0].flip(1)
    prev = F.pad(last, (1, 0), value=-1)[:, :T]
    foll = F.pad(nxt, (0, 1), value=T)[:, 1:]
    pc = torch.where(prev >= 0, a.gather(1, prev.clamp(min=0)), 0)
    nc = torch.where(foll < T, a.gather(1, foll.clamp(max=T - 1)), 0)
    ok = torch.zeros_like(P).scatter_(2, torch.stack([a, pc, nc, torch.zeros_like(a)], 2), 1.0)
    amb = 1 - (P * ok).sum(-1)
    pad = F.pad(P, (0, 0, 2, 2))
    peak = torch.stack([pad[:, i:i + T].gather(2, a[..., None])[..., 0] for i in range(5)]).max(0)[0]
    return torch.where(a > 0, torch.maximum(amb, 1 - peak), amb), a


READERS = {"small": dict(), "small_long": dict(), "big": dict(w=(32, 64, 128, 208), n=(1, 2, 4, 6)), "far1": dict(far=1), "far2": dict(far=2), "fard2": dict(far=2, gate="own"), "farl2": dict(far=2, gate="line"), **{f"more{k}": dict(more=k) for k in range(1, 17)}}


def load_reader(path, arch="small"):
    """The number of classes comes from the checkpoint: plain characters, or characters and groups (symbols.py)."""
    w = torch.load(path, map_location="cpu"); m = Reader(**READERS[arch], ncls=len(w["head.weight"])); m.load_state_dict(w)
    return m.eval()


def nparams(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def viterbi(logp, Y, L):
    """Best CTC frame alignment. logp B,T,C ; Y B,S ; L B  ->  B,T labels."""
    B, T, _ = logp.shape
    S = Y.shape[1]
    ext = torch.zeros(B, 2 * S + 1, dtype=torch.long, device=Y.device)
    ext[:, 1::2] = Y
    N = ext.shape[1]
    em = logp.gather(2, ext[:, None].expand(B, T, N))
    skip = torch.zeros(B, N, dtype=torch.bool, device=Y.device)
    skip[:, 3::2] = Y[:, 1:] != Y[:, :-1]
    inf = -1e9
    a = torch.full((B, N), inf, device=Y.device)
    a[:, :2] = em[:, 0, :2]
    bp = []
    for t in range(1, T):
        c = torch.stack([a, F.pad(a, (1, 0), value=inf)[:, :N],
                         F.pad(a, (2, 0), value=inf)[:, :N].masked_fill(~skip, inf)])
        m, j = c.max(0)
        a = m + em[:, t]
        bp.append(j)
    e = 2 * L
    fin = torch.stack([a.gather(1, e[:, None])[:, 0], a.gather(1, (e - 1).clamp(min=0)[:, None])[:, 0]])
    pos = e - fin.argmax(0)
    out = [pos]
    for j in reversed(bp):
        pos = pos - j.gather(1, pos[:, None])[:, 0]
        out.append(pos)
    return ext.gather(1, torch.stack(out[::-1], 1))
