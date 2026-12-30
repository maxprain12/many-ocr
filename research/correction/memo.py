"""A second look that remembers the first one (H19 and H21).   python tools/run.py memo train NAME none|feat|diffusion [--seed S] [--epochs E]
                                                             python tools/run.py memo eval NONE1,NONE2 FEAT1,FEAT2 DIFF1,DIFF2     VALIDATION, paired
Today the second look goes to a big reader that starts from zero. Here it goes to a copy of the small reader (same weights at the start,
three more context blocks) that sees the wider line plus what the first look, frozen, left behind:
  none        the control: same network, the memory is empty (every frame is MASK)
  feat        H19: the 544 numbers per frame the first look already computed
  diffusion   H21: the labels the first look read, noised in ORDER OF DOUBT: frames less certain than a random level are masked, the rest
              may be wrong. The network denoises them looking at the image; its own reading can go back in as the state of a second step"""
import sys

import torch
import torch.nn as nn

from data import ROOT
from model import DS, MASK, Reader, load_reader

FIRST, EXTRA, LEVEL = "v8_long", 3, .9


def wide(x):
    from twolook import second
    return second(x)


class Memo(nn.Module):
    def __init__(s, mode, first=FIRST):
        super().__init__(); s.mode = mode; s.first = load_reader(ROOT / f"ckpt/{first}.pt").requires_grad_(False); s.net = load_reader(ROOT / f"ckpt/{first}.pt"); d = s.net.head.in_features
        s.more = nn.Sequential(*[DS(d, d, k=(1, 9)) for _ in range(EXTRA)])
        for b in s.more: nn.init.zeros_(b.f[-1][1].weight)                                      # the new blocks start as the identity
        s.mem = nn.Linear(s.net.d, d) if mode == "feat" else nn.Embedding(MASK + 1, d)
        nn.init.zeros_(s.mem.weight)
        if mode == "feat": nn.init.zeros_(s.mem.bias)
        s.d = s.net.d; s.steps = 1

    def train(s, on=True):
        super().train(on); s.first.eval(); return s

    def state(s, lg, T, level):
        p, a = lg.float().softmax(-1).max(-1); ix = (torch.arange(T, device=lg.device) * lg.shape[1] / T).long()
        return torch.where(p < level, MASK, a)[:, ix]

    def forward(s, x):
        n = s.net
        with torch.no_grad(): h1, l1 = s.first(x)
        q = n.squeeze(n.cnn(wide(x))); T = q.shape[-1]; ix = (torch.arange(T, device=x.device) * h1.shape[1] / T).long()
        if s.mode == "diffusion":
            if s.training: r = torch.rand(len(x), 1, device=x.device); level = torch.where(r < .2, 2., torch.rand_like(r))      # one line in five starts from pure noise
            else: level = LEVEL
            st = s.state(l1, T, level)
        else: st = torch.full((len(x), T), MASK, device=x.device)
        for k in range(1 if s.training else s.steps):
            m = s.mem(nn.functional.layer_norm(h1[:, ix].float(), (h1.shape[2],)) if s.mode == "feat" else st)
            h = s.more(n.ctx(q + m.transpose(1, 2)[:, :, None])).squeeze(2).transpose(1, 2); lg = n.head(h)
            if s.mode == "diffusion": st = s.state(lg, T, LEVEL)
        return h, lg


def train(name, mode, seed, epochs):
    import argparse, train3
    train3.READERS["memo"] = dict(mode=mode); train3.Reader = Memo
    train3.main(argparse.Namespace(name=name, arch="memo", rcptfile="rcpt", epochs=epochs, bs=256, lr=1e-3, prune=.5, real=3, rcpt=True, photo=False, sym=False, aux="",
                                   auxw=.3, auxfrom=600, auxevery=2, teacher="", kdw=.5, init="", seed=seed, half=True))


def evaluate(groups):
    import numpy as np
    from vote import THR, look, right, show, text, vote
    f = look(load_reader(ROOT / f"ckpt/{FIRST}.pt").cuda(), False); go = [x[2] < THR for x in f]; one = [text(x[0]).strip() for x in f]; R = {}

    def add(k, g):
        R.setdefault(k + " alone", []).append(right([text(y[0]).strip() for y in g]))
        R.setdefault(k + " surer", []).append(right([text((y if q and y[2] > x[2] else x)[0]).strip() for x, y, q in zip(f, g, go)]))
        R.setdefault(k + " vote", []).append(right([vote(x, y, "line-tilt") if q else o for x, y, q, o in zip(f, g, go, one)]))
    for n in ("v6_big", "v6_big_s1"): add("big", look(load_reader(ROOT / f"ckpt/{n}.pt", "big").cuda(), True))
    for mode, ns in zip(("none", "feat", "diffusion"), groups):
        for n in ns.split(","):
            net = Memo(mode); net.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt")); net = net.cuda().eval()
            for k in (1, 2) if mode == "diffusion" else (1,): net.steps = k; add(mode + (" 2 steps" if k == 2 else ""), look(net, False))
    for how in ("alone", "surer", "vote"):
        for k in ("none", "feat", "diffusion", "diffusion 2 steps"):
            for base in ("big",) + (("none",) if k != "none" else ()): show(f"{k} vs {base}, {how}", R[f"{k} {how}"], R[f"{base} {how}"])
    print("MEMODONE")


if __name__ == "__main__":
    a = sys.argv
    opt = lambda k, d: int(a[a.index(k) + 1]) if k in a else d
    train(a[2], a[3], opt("--seed", 0), opt("--epochs", 4)) if a[1] == "train" else evaluate(a[2:5])
