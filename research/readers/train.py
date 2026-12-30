"""python tools/run.py train reader small|big EPOCHS   |   python tools/run.py train refiner diffusion|plain EPOCHS"""
import math, sys, time

import numpy as np
import torch
import torch.nn.functional as F

from data import D, ROOT
from model import MASK, READERS, Reader, Refiner, doubt, nparams, viterbi

dev = "cuda"
CK = ROOT / "ckpt"
NVAL = 8000                     # last rows of train.npz; test.npz is never read here


def augment(x, g=None):
    """x uint8 B,H,W -> float B,1,H,W with contrast, blur, noise and polarity changes."""
    B = x.shape[0]
    u = lambda *s: torch.rand(*s, device=x.device, generator=g)
    x = x.float()[:, None] / 255
    blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = torch.where(u(B, 1, 1, 1) < 0.25, blur, x)
    ink, paper = u(B, 1, 1, 1) * 0.45, 0.65 + u(B, 1, 1, 1) * 0.35
    x = ink + x * (paper - ink)
    x = x + torch.randn(x.shape, device=x.device, generator=g) * u(B, 1, 1, 1) * 0.12
    x = torch.where(u(B, 1, 1, 1) < 0.1, 1 - x, x)
    return (x.clamp(0, 1) - 0.5) * 2


def ctc(logits, Y, L):
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    T = torch.full((Y.shape[0],), lp.shape[0], dtype=torch.long, device=Y.device)
    return F.ctc_loss(lp, Y, T, L, zero_infinity=True)


def make_state(lg, Y, L):
    """Diffusion training states: noised ground truth, or the reader's own output with doubts masked."""
    B, T, C = lg.shape
    q, am = doubt(lg.float().softmax(-1))
    gt = viterbi(lg.float().log_softmax(-1), Y, L)
    r = torch.rand(B, 1, device=lg.device)
    t = torch.rand(B, 1, device=lg.device)
    noise = torch.rand(B, T, device=lg.device)
    s_gt = torch.where(noise < t, MASK, gt)
    tau = 10 ** (-3 * torch.rand(B, 1, device=lg.device))               # 1 .. 0.001
    near = F.max_pool1d((q > tau).float()[:, None], 3, 1, 1)[:, 0] > 0
    s_own = torch.where(near, MASK, am)
    s = torch.where(r < 0.4, s_gt, torch.where(r < 0.85, s_own, torch.full_like(gt, MASK)))
    bad = torch.rand(B, T, device=lg.device) < 0.03                     # token replacement
    s = torch.where(bad & (s != MASK), torch.randint(0, C, (B, T), device=lg.device), s)
    return s, gt


def main(kind, name, epochs):
    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    CK.mkdir(exist_ok=True)
    z = np.load(D / "train.npz")
    X, W, Y, L = (torch.from_numpy(z[k].astype(t)) for k, t in zip("XWYL", (np.uint8, np.int64, np.int64, np.int64)))
    n = len(X) - NVAL
    if kind == "reader":
        enc, net = None, Reader(**READERS[name]).to(dev)
    else:
        enc = Reader(**READERS["small"]).to(dev).eval()
        enc.load_state_dict(torch.load(CK / ("small_long.pt" if name.endswith("L") else "small.pt")))
        net = Refiner(enc.d).to(dev)
    print(kind, name, "params", nparams(net), flush=True)
    bs, lr = 256, 2e-3 if kind == "reader" else 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    total = epochs * (n // bs)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 500) * (0.5 + 0.5 * math.cos(math.pi * min(1, i / total))) + 1e-3)
    sc = torch.amp.GradScaler()
    t0, step = time.time(), 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n); tot = 0.
        for b in range(n // bs):
            i = perm[b * bs:(b + 1) * bs]
            x, y, l = augment(X[i].to(dev)), Y[i].to(dev), L[i].to(dev)
            with torch.autocast("cuda", torch.float16):
                if kind == "reader":
                    lg = net(x)[1]
                else:
                    with torch.no_grad():
                        h, lg0 = enc(x)
                    s, gt = make_state(lg0, y, l)
                    if name.startswith("plain"):
                        s = torch.full_like(s, MASK)
                    lg = net(h, s)
            loss = ctc(lg, y, l)
            if kind == "refiner":
                loss = loss + 0.5 * F.cross_entropy(lg.float().transpose(1, 2), gt)
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            sc.step(opt); sc.update(); sch.step()
            tot += loss.detach(); step += 1
            if step % 200 == 0:
                print(f"step {step}/{total} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        net.eval(); hit = 0
        g = torch.Generator(dev).manual_seed(1)
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for b in range(n, len(X), 500):
                x = augment(X[b:b + 500].to(dev), g)
                h, lg = (net if kind == "reader" else enc)(x)
                if kind == "refiner":
                    lg = net(h, torch.full(lg.shape[:2], MASK, device=dev))
                for a, y, l in zip(lg.argmax(-1).cpu(), Y[b:b + 500], L[b:b + 500]):
                    o = torch.unique_consecutive(a); o = o[o > 0]
                    hit += len(o) == l and bool((o == y[:l]).all())
        print(f"EPOCH {ep + 1} loss {tot.item() / (n // bs):.4f} val_line_acc(full-mask) {hit / NVAL:.4f} {time.time() - t0:.0f}s", flush=True)
        torch.save(net.state_dict(), CK / f"{name}.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
