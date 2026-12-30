"""Text-only pretraining of the diffusion refiner (H18, H5): no image is ever shown.   python tools/run.py textpre NAME [--minutes 4] [--seed S]
Text is laid out as a reader would see it (each character lasts 1-2 frames, with 1-4 empty frames between characters), some frames are
masked, and the refiner restores them. Texts: labels of the training lines, and stretches of the training documents (never the test ones)."""
import argparse, json, math, random, time

import numpy as np
import torch
import torch.nn.functional as F

from data import D, LMAX, ROOT, STOI, corpus
from model import MASK, Refiner, nparams
from train import NVAL

dev = "cuda"


def texts():
    Y, L = [], []
    for f, cut in (("train", NVAL), ("rcpt", 0), ("real_train32", 0)):
        z = np.load(D / f"{f}.npz"); y, l = z["Y"], z["L"]; n = len(l) - cut; k = 3 if f == "real_train32" else 1
        Y += [y[:n].astype(np.int64)] * k; L += [l[:n].astype(np.int64)] * k
    docs = corpus(); random.Random(7).shuffle(docs); docs = docs[len(docs) // 10:]; r = random.Random(1); n = 400_000      # same split as data.py
    y = np.zeros((n, LMAX), np.int64); l = np.zeros(n, np.int64)
    for i in range(n):
        d = r.choice(docs); m = r.randint(4, LMAX - 4); j = r.randrange(max(1, len(d) - m)); t = d[j:j + m].strip() or "x"
        t = t.upper() if r.random() < .3 else t; y[i, :len(t)] = [STOI.get(c, STOI[" "]) for c in t]; l[i] = len(t)
    return torch.from_numpy(np.concatenate(Y + [y])).to(dev), torch.from_numpy(np.concatenate(L + [l])).to(dev)


def layout(Y, L, T):
    """B,S characters -> B,T frame labels. Lines that do not fit are cut."""
    B, S = Y.shape; u = lambda: torch.rand(B, S, device=dev); pace = .6 + 1.2 * torch.rand(B, 1, device=dev)
    on = 1 + (u() < .35).long(); gap = (1 + pace * (.5 + 1.5 * u())).round().long(); st = (on + gap).cumsum(1) - on
    st = st + torch.randint(0, 3, (B, 1), device=dev); ok = (torch.arange(S, device=dev) < L[:, None]) & (st + 1 < T)
    f = torch.zeros(B, T + 1, dtype=torch.long, device=dev)
    for d in (1, 0):
        w = ok & (on > d); f.scatter_(1, torch.where(w, st + d, T), torch.where(w, Y, 0))
    return f[:, :T]


def main(a):
    torch.manual_seed(a.seed); Y, L = texts(); ref = Refiner(1).to(dev); opt = torch.optim.AdamW(ref.parameters(), 1e-3, weight_decay=.02, fused=True)
    sc = torch.amp.GradScaler(); print(json.dumps(dict(vars(a), params=nparams(ref), texts=len(L))), flush=True); t0 = time.time(); step = 0
    while (f := (time.time() - t0) / (60 * a.minutes)) < 1:
        for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (step + 1) / 300) * (.5 + .5 * math.cos(math.pi * f)) + 1e-6
        i = torch.randint(0, len(L), (256,), device=dev); T = random.choice((48, 72, 96, 128)); gt = layout(Y[i], L[i], T); B = len(i)
        c = torch.rand(B, 1, device=dev) * T; w = 1 + torch.rand(B, 1, device=dev) * 14                                   # a hole, as when two readings clash
        hole = (torch.arange(T, device=dev) - c).abs() < w; m = torch.where(torch.rand(B, 1, device=dev) < .6, hole, torch.rand(B, T, device=dev) < torch.rand(B, 1, device=dev))
        s = torch.where(m, MASK, gt); bad = (torch.rand(B, T, device=dev) < .03) & ~m; s = torch.where(bad, torch.randint(0, MASK, s.shape, device=dev), s)
        with torch.autocast("cuda", torch.float16): lg = ref(torch.zeros(B, T, 1, device=dev), s)
        ce = F.cross_entropy(lg.float().transpose(1, 2), gt, reduction="none"); k = m.float(); loss = (ce * k).sum() / k.sum().clamp(min=1)
        opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.); sc.step(opt); sc.update(); step += 1
        if step % 2000 == 0 or step == 100:
            ch = m & (gt > 0); hit = (lg[..., 1:].argmax(-1) + 1 == gt) & ch                                               # right character, given that there is one
            print(f"step {step} {time.time() - t0:.0f}s loss {loss.item():.3f} hidden characters guessed {100 * hit.sum().item() / max(1, ch.sum().item()):.1f}%", flush=True)
    torch.save(ref.state_dict(), ROOT / f"ckpt/{a.name}.pt"); print("DONE", step, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("name"); p.add_argument("--minutes", type=float, default=4); p.add_argument("--seed", type=int, default=0); main(p.parse_args())
