"""H147, queue v56: does the small reader learn better if it first studies photographs WITHOUT labels, JEPA style (LeCun's idea: predict the hidden part in feature space, not in pixels)?
  python tools/run.py jepa pre NAME --seconds 1500 --seed S    ckpt/NAME.pt: a reader whose encoder has studied and whose head knows nothing
  python tools/run.py jepa none NAME --seed S                  ckpt/NAME.pt: the same reader just born, the control

How: the line is seen by a slow copy of the encoder (moving average). The encoder sees another wear of the same line with narrow bands (4 to 16 pixels, at most 40 % of the line) painted with paper; a small predictor, thrown away
afterwards, must say what the slow copy sees in the hidden frames. A variance term (VICReg) keeps the features from becoming all the same.
Set before any reader was trained, looking only at the study itself: with wide bands (12 to 48 pixels) and the covariance term it hardly beat saying the mean (0.402 against 0.407);
with narrow bands and no covariance term, 0.104 against 0.364 after 157 seconds, features of rank 78 of 160.
Lines: the photographs we may train on (SROIE CC BY 4.0, CORU, Portuguese receipts CC BY 4.0), labels never opened. Nothing of WildReceipt, nothing of CORD, nothing CC BY-SA.

Written before looking (30-12, 5:30). Two births (seeds 20 and 21), each with its control, SAME card time for both arms:
  jp_20, jp_21   25 minutes without labels, then long.py for 6 million lines from there
  jc_20, jc_21   no such study, long.py for 6 million lines + what fits in 25 minutes at 2,100 lines/s (3.15 million) = 9.15 million
Sources of lfo_11 in both. No arm starts from v8_long: born here, so that births are independent.
DECIDES: mean jp - mean jc on WildReceipt (423 pictures). PASSES if it is above 3 standard errors AND both births are positive. If it is below that, H147 is closed for this reader size.
Shown, not deciding: SROIE, CORD 800, srd, wear2. The clocks of the logs are compared: if one arm had over 5 % more card time, it is said.
What it cannot answer: whether it helps with very few labels (H141 says it might), or with many more photographs than ours."""
import argparse, copy, math, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import D
from model import READERS, Block, Reader
from nearby import around
from train import augment
from train2 import CK, dev

SRC = ("real_train32f", "pboxf", "wild", "coru", "wbig", "wpt")


def born(seed): torch.manual_seed(seed); return Reader(**READERS["far2"]).to(dev)


def frames(net, x): h = net.ctx(net.squeeze(net.cnn(x))).squeeze(2).transpose(1, 2); return net.far(h)


def hide(B, T, lo=1, hi=4, most=.4):
    """True where the frame is hidden: bands of lo to hi frames (4 pixels each), at most this share of the line."""
    m = torch.zeros(B, T, dtype=torch.bool, device=dev); t = torch.arange(T, device=dev)[None]
    for k in range(max(5, round(1.2 * most * T / ((lo + hi) / 2)))):
        on = torch.rand(B, 1, device=dev) < (1. if k < 2 else .8); n = torch.randint(lo, hi + 1, (B, 1), device=dev); a = (torch.rand(B, 1, device=dev) * T).long()
        new = m | (on & (t >= a) & (t < a + n)); m = torch.where(new.float().mean(1, keepdim=True) <= most, new, m)
    m[:, 0] |= ~m.any(1); return m


class Predictor(nn.Module):
    def __init__(s, d):
        super().__init__(); s.i = nn.Linear(d, d); s.mask = nn.Parameter(torch.randn(d) * .02); s.pos = nn.Embedding(256, d); s.b = nn.Sequential(Block(d), Block(d)); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    def forward(s, h, m): h = torch.where(m[..., None], s.mask.to(h.dtype), s.i(h)); return s.o(s.b(h + s.pos(torch.arange(h.shape[1], device=h.device))))


def spread(z):
    """VICReg on a sample of frames: every feature must vary, and no two say the same."""
    z = z.float(); z = z - z.mean(0); v = F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean(); c = z.T @ z / (len(z) - 1); return v, (c - torch.diag(c.diagonal())).pow(2).sum() / len(c)


def pre(a):
    net = born(a.seed); slow = copy.deepcopy(net).requires_grad_(False); d = net.head.in_features; P = Predictor(d).to(dev); ps = [p for k, p in net.named_parameters() if not k.startswith("head")] + list(P.parameters())
    opt = torch.optim.AdamW(ps, 1e-3, weight_decay=.02, fused=True); sc = torch.amp.GradScaler(); maps = []
    for s in SRC:
        z = np.load(D / "packs" / s / "meta.npz")["B"]                                      # only the widths: the labels stay shut
        maps += [np.fromfile(D / "packs" / s / f"{b}.bin", np.uint8).reshape(-1, 32, int(b)) for b in np.unique(z)]
    at = {}
    for q, m in enumerate(maps): at.setdefault(m.shape[2], []).extend((q, i) for i in range(len(m)))
    at = {b: np.array(v) for b, v in at.items() if len(v) >= a.bs}; bs = list(at); pb = np.array([len(at[b]) for b in bs], float); pb /= pb.sum(); print("lines", sum(map(len, maps)), "widths", len(bs), flush=True)

    def deal(s):
        g = np.random.default_rng([a.seed, s]); b = bs[g.choice(len(bs), p=pb)]; r = at[b][g.integers(0, len(at[b]), a.bs)]; o = np.empty((a.bs, 32, b), np.uint8)
        for q in np.unique(r[:, 0]): k = np.flatnonzero(r[:, 0] == q); o[k] = maps[q][r[k, 1]]
        return torch.from_numpy(o).pin_memory()

    pool = ThreadPoolExecutor(3); Q = [pool.submit(deal, s) for s in range(6)]; t0 = time.time(); step = 0; tot = np.zeros(4)
    while (el := time.time() - t0) < a.seconds:
        g = el / a.seconds
        for o in opt.param_groups: o["lr"] = 1e-3 * min(1, (step + 1) / 500) * (.5 + .5 * math.cos(math.pi * g)) + 1e-6
        x = Q.pop(0).result().to(dev, non_blocking=True); Q.append(pool.submit(deal, step + 6)); b = x.shape[2]
        x = around(x, True); u = augment(x); v = augment(x); T = b // 4; m = hide(a.bs, T, a.lo, a.hi, a.most); paper = u.flatten(1).median(1).values[:, None, None, None]; u = torch.where(m.repeat_interleave(4, 1)[:, None, None], paper, u)
        with torch.autocast("cuda", torch.float16):
            with torch.no_grad(): y = frames(slow, v)
            h = frames(net, u); p = P(h, m)
        y = F.layer_norm(y.float(), (d,)); l = F.smooth_l1_loss(p.float()[m], y[m]); z = h[~m]; va, co = spread(z[torch.randperm(len(z), device=dev)[:4096]]); loss = l + a.var * va + a.cov * co
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 2.); sc.step(opt); sc.update(); step += 1
        e = .99 + .009 * g
        with torch.no_grad():
            for (k, s), n in zip(slow.state_dict().items(), net.state_dict().values()):
                if s.is_floating_point(): s.lerp_(n, 1 - e)
        if step % 50 == 0: tot += [float(l), float(va), float(co), 1]
        if step % 500 == 0:
            with torch.no_grad(): f = y.flatten(0, 1); f = f[torch.randperm(len(f), device=dev)[:4096]]; base = float(F.smooth_l1_loss(f.mean(0).expand_as(f), f)); w = torch.linalg.svdvals(f - f.mean(0)); w = w / w.sum(); rank = float(torch.exp(-(w * (w + 1e-9).log()).sum()))
            print(f"step {step} {el:.0f}s {step * a.bs / el:.0f} lines/s hidden {tot[0] / tot[3]:.4f} (saying the mean: {base:.4f}) var {tot[1] / tot[3]:.3f} cov {tot[2] / tot[3]:.3f} rank {rank:.0f} of {d}", flush=True); tot[:] = 0
    torch.save(net.state_dict(), CK / f"{a.name}.pt"); print(f"PREDONE {time.time() - t0:.0f}s, {step * a.bs / 1e6:.2f} M lines", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("pre", "none")); p.add_argument("name"); p.add_argument("--seconds", type=float, default=1500); p.add_argument("--seed", type=int, default=20); p.add_argument("--bs", type=int, default=256); p.add_argument("--var", type=float, default=1.); p.add_argument("--cov", type=float, default=0.); p.add_argument("--lo", type=int, default=1); p.add_argument("--hi", type=int, default=4); p.add_argument("--most", type=float, default=.4); a = p.parse_args()
    if a.what == "pre": pre(a)
    else: torch.save(born(a.seed).state_dict(), CK / f"{a.name}.pt"); print("BORN", flush=True)
