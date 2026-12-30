"""Second trainer: same reader, less wasted compute.   python tools/run.py train2 NAME --epochs 4 [--prune 0.5] [--real 3] [--init CKPT]

What changed against train.py, each one switchable so its effect can be measured:
  1. width buckets   lines are grouped by width and padded to the next 32 px, instead of always to 384 px
  2. lean transfers   only the pixels of the bucket travel, from pinned memory and without waiting for them
  3. fused AdamW; cudnn autotuning off and full batches only: every new (width, batch size) cost seconds of tuning
                     and the steady step was no faster
  4. --prune r       InfoBatch-style: every epoch skip a share r of the lines whose last loss was below the mean, and
                     weight the kept ones by 1/(1-r) so the gradient stays unbiased; the last epoch sees everything
  5. EMA weights     the averaged model is the one validated and saved
Validation is the one of train.py (same 8,000 lines, same noise, 384 px), but real inference pads far less: compare with evalgpu.py."""
import argparse, json, math, time

import numpy as np
import torch
import torch.nn.functional as F

from data import D, LMAX, ROOT, WMAX
from model import READERS, Reader, nparams
from train import NVAL, augment

dev, CK = "cuda", ROOT / "ckpt"


def pack(X, W):
    """One tensor per bucket width in host memory: a batch is about 2 MB, cheap to send."""
    B = np.minimum(WMAX, (W.astype(np.int64) + 16 + 31) // 32 * 32); row = np.zeros(len(B), np.int64); T = {}
    for b in np.unique(B):
        i = np.flatnonzero(B == b); row[i] = np.arange(len(i)); T[int(b)] = torch.from_numpy(X[i, :, :b])
    return T, row, B


def validate(net, X, Y, L):
    net.eval(); g = torch.Generator(dev).manual_seed(1); hit = 0
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for b in range(0, len(X), 500):
            a = net(augment(X[b:b + 500].to(dev), g))[1].argmax(-1)
            k = a > 0; k[:, 1:] &= a[:, 1:] != a[:, :-1]
            n = k.sum(1); o = torch.zeros(len(a), a.shape[1], dtype=torch.long, device=dev)
            r, c = k.nonzero(as_tuple=True); o[r, (k.cumsum(1) - 1)[r, c]] = a[r, c]
            y, l = Y[b:b + 500].to(dev), L[b:b + 500].to(dev)
            hit += ((n == l) & (o[:, :y.shape[1]] == y).all(1)).sum()
    net.train(); return hit.item() / len(X)


def main(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.backends.cudnn.benchmark = False
    z = np.load(D / "train.npz"); X, W, Y, L = (z[k] for k in "XWYL")
    n = len(X) - NVAL
    vX, vY, vL = (torch.from_numpy(v[n:].astype(t)) for v, t in ((X, np.uint8), (Y, np.int64), (L, np.int64)))
    X, W, Y, L = X[:n], W[:n], Y[:n], L[:n]
    if a.real:                                              # real lines, repeated so they are seen more often than once per epoch
        r = np.load(D / "real_train32.npz"); k = np.tile(np.arange(len(r["W"])), a.real)
        X, W, Y, L = (np.concatenate([u, r[q][k]]) for u, q in ((X, "X"), (W, "W"), (Y, "Y"), (L, "L"))); n = len(W)
    pix, row, B = pack(X, W); del X, z
    Y, L = torch.from_numpy(Y.astype(np.int64)).to(dev), torch.from_numpy(L.astype(np.int64)).to(dev)
    net = Reader(**READERS[a.arch]).to(dev)
    if a.init: net.load_state_dict(torch.load(CK / a.init))
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02, fused=True); sc = torch.amp.GradScaler()
    print(json.dumps(dict(vars(a), params=nparams(net), lines=n, data_gb=round(sum(t.numel() for t in pix.values()) / 1e9, 2))), flush=True)
    last = torch.full((n,), 1e9, device=dev); t0, step, seen = time.time(), 0, 0
    done = 0.                                               # schedule follows the share of training done, so pruning shortens it too
    for ep in range(a.epochs):
        ls = last.cpu().numpy(); wt = np.ones(n, np.float32); keep = np.arange(n)
        if a.prune and 0 < ep < a.epochs - 1:
            easy = ls < ls.mean(); drop = easy & (rng.random(n) < a.prune); wt[easy] = 1 / (1 - a.prune); keep = np.flatnonzero(~drop)
        wt = torch.from_numpy(wt).to(dev); bat = []
        for b in np.unique(B):
            i = rng.permutation(keep[B[keep] == b]); bat += [(int(b), i[j:j + a.bs]) for j in range(0, len(i) - a.bs + 1, a.bs)]
        tot = torch.zeros((), device=dev)
        for q, j in enumerate(rng.permutation(len(bat))):
            b, idx = bat[j]; i = torch.from_numpy(idx).to(dev, non_blocking=True)
            f = done + (q / len(bat)) / a.epochs; warm = min(1, (step + 1) / 500)
            for g in opt.param_groups: g["lr"] = a.lr * warm * (0.5 + 0.5 * math.cos(math.pi * f)) + 1e-6
            x = augment(pix[b][torch.from_numpy(row[idx])].pin_memory().to(dev, non_blocking=True))
            with torch.autocast("cuda", torch.float16): lg = net(x)[1]
            lp = lg.float().log_softmax(-1).transpose(0, 1); l = L[i]
            per = F.ctc_loss(lp, Y[i], torch.full_like(l, lp.shape[0]), l, reduction="none", zero_infinity=True) / l
            loss = (per * wt[i]).mean(); last[i] = per.detach()
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); sc.step(opt); sc.update()
            if a.time and step % 50 == 0: torch.cuda.synchronize(); print(step, f"{seen / (time.time() - t0):.0f} lines/s, reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB", flush=True)
            step += 1; seen += len(idx); tot += per.detach().mean()
            if step % 4 == 0:
                m = min(0.99, step / (step + 40)); s = net.state_dict()
                kf = [k for k in ema if s[k].is_floating_point()]
                torch._foreach_lerp_([ema[k] for k in kf], [s[k].float() for k in kf], 1 - m)
        done = (ep + 1) / a.epochs; tr = time.time() - t0
        raw = {k: v.clone() for k, v in net.state_dict().items()}; vr = validate(net, vX, vY, vL)
        net.load_state_dict({k: (v if raw[k].is_floating_point() else raw[k]) for k, v in ema.items()}); ve = validate(net, vX, vY, vL)
        torch.save(net.state_dict(), CK / f"{a.name}.pt"); net.load_state_dict(raw)
        t = time.time() - t0
        print(f"EPOCH {ep + 1} loss {tot.item() / len(bat):.4f} val {vr:.4f} val_ema {ve:.4f} seen {seen} steps {step} {t:.0f}s {seen / tr:.0f} lines/s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("name"); p.add_argument("--arch", default="small"); p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--prune", type=float, default=0.)
    p.add_argument("--real", type=int, default=0); p.add_argument("--init", default=""); p.add_argument("--time", action="store_true"); p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
