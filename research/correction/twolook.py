"""Diffusion BETWEEN TWO LOOKS (H10). The frozen reader sees the line twice (as it is, and 25 % wider with its contrast stretched).
Where both readings agree they are kept; where they do not, those frames are masked and a small refiner that sees the features of
both looks corrects the surer look (untrained, it changes nothing).   python tools/run.py twolook train NAME diffusion|plain [--seed S] [--epochs E] [--limit N]
                      python tools/run.py twolook eval NAME ...      VALIDATION, paired against relook.py (the more certain reading wins)
  diffusion   the refiner also sees the labels both looks agree on (masked-diffusion state)
  plain       the control: same network, same lines, same loss frames, but the state is always fully masked
H18: --reader R --second BIG gives the wider look to another, bigger reader (cascade.py); --pre F starts the refiner from textpre.py,
a masked-diffusion model of text that has never seen an image. eval takes --reader and --second too."""
import argparse, json, math, sys, time

import numpy as np
import torch
import torch.nn.functional as F

from data import D, ROOT
from model import MASK, Refiner, load_reader, nparams, viterbi
from relook import SURE, WIDER

dev = "cuda"; READER = "v4_nophoto"


def second(x):
    lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True); x = (x - lo) / (hi - lo).clamp(min=16 / 255) * 2 - 1
    return F.interpolate(x, size=(32, max(16, round(x.shape[3] * WIDER / 8) * 8)), mode="bilinear", align_corners=False)


def sure(lg):
    p, a = lg.float().softmax(-1).max(-1); m = ((a > 0) | (p < .98)).float()
    return a, (p.clamp(min=1e-6).log() * m).sum(1) / m.sum(1).clamp(min=1)


def clash(a, b):
    """Frames where one look has a character that the other lacks within one frame; one frame wider on each side."""
    def lone(u, v):
        p = F.pad(v, (1, 1), value=-1); return (u > 0) & (u != p[:, :-2]) & (u != p[:, 1:-1]) & (u != p[:, 2:])
    return F.max_pool1d((lone(a, b) | lone(b, a)).float()[:, None], 3, 1, 1)[:, 0] > 0


@torch.no_grad()
def looks(net, x, net2=None):
    """Both looks on the frame grid of the wider one: stretching the first look loses no character, shrinking the second could."""
    h1, l1 = net(x); h2, l2 = (net2 or net)(second(x)); a1, c1 = sure(l1); a2, c2 = sure(l2); T = h2.shape[1]
    ix = (torch.arange(T, device=x.device) * h1.shape[1] / T).long()
    h1 = F.interpolate(h1.float().transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2); h2 = h2.float()
    u1 = a1[:, ix]; w = (c2 > c1)[:, None]; best = torch.where(w, a2, u1); w = w[..., None]; l1, l2 = l1[:, ix].float(), l2.float()
    if net2 is None: h = torch.where(w, torch.cat([h2, h1], 2), torch.cat([h1, h2], 2))      # the surer look always comes first, and sets the alignment
    else: h = torch.cat([h1, h2, w.float().expand(-1, T, 1)], 2)                             # two readers: fixed places, plus which one is surer
    return h, l1, l2, torch.where(w, l2, l1), u1, a2, c1, c2, best


def readers(a):
    net = load_reader(ROOT / f"ckpt/{a.reader}.pt").to(dev); net2 = load_reader(ROOT / f"ckpt/{a.second}.pt", "big").to(dev) if a.second else None
    return net, net2, net.d + net2.d + 1 if net2 else 2 * net.d


def train(a):
    from train import NVAL, augment
    from train2 import pack
    from train3 import photo
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.backends.cudnn.benchmark = False
    net, net2, denc = readers(a)
    z = np.load(D / "train.npz"); P = [tuple(z[k][:-NVAL] for k in "XWYL")]
    for f in ("rcpt", "real_train32"): z = np.load(D / f"{f}.npz"); P.append(tuple(z[k] for k in "XWYL"))
    pix, rows, Bs, off = {}, [], [], {}
    for p in P:
        T, row, B = pack(p[0], p[1])
        for b, t in T.items(): row[B == b] += off.get(b, 0); off[b] = off.get(b, 0) + len(t); pix.setdefault(b, []).append(t)
        rows.append(row); Bs.append(B)
    Y, L = (torch.from_numpy(np.concatenate([p[j] for p in P]).astype(np.int64)).to(dev) for j in (2, 3)); del P, z, T
    for b in list(pix): pix[b] = torch.cat(pix[b])
    row, B = np.concatenate(rows), np.concatenate(Bs); n = len(L)
    ref = Refiner(denc).to(dev)
    if a.pre:                                               # starts as pure language, whispered: the image has to earn its way in
        w = torch.load(ROOT / f"ckpt/{a.pre}.pt"); w = {k: v for k, v in w.items() if not k.startswith("i.")}; print(ref.load_state_dict(w, strict=False))
        torch.nn.init.zeros_(ref.i.weight); torch.nn.init.zeros_(ref.i.bias); ref.head.weight.data.mul_(.1); ref.head.bias.data.mul_(.1)
    else: torch.nn.init.zeros_(ref.head.weight); torch.nn.init.zeros_(ref.head.bias)
    opt = torch.optim.AdamW(ref.parameters(), 1e-3, weight_decay=.02, fused=True); sc = torch.amp.GradScaler()
    print(json.dumps(dict(vars(a), params=nparams(ref), lines=n)), flush=True); t0 = time.time(); step = seen = 0
    for ep in range(a.epochs):
        bat = []
        for b in np.unique(B):
            i = rng.permutation(np.flatnonzero(B == b)); bat += [(int(b), i[j:j + 256]) for j in range(0, len(i) - 255, 256)]
        bat = [bat[j] for j in rng.permutation(len(bat))]
        if a.limit: bat = bat[:a.limit // 256]
        tot = torch.zeros((), device=dev); cl = torch.zeros((), device=dev)
        for q, (b, idx) in enumerate(bat):
            for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (step + 1) / 300) * (.5 + .5 * math.cos(math.pi * (ep + q / len(bat)) / a.epochs)) + 1e-6
            i = torch.from_numpy(idx).to(dev); x = pix[b][torch.from_numpy(row[idx])].to(dev); x = (photo if q % 2 else augment)(x)
            with torch.autocast("cuda", torch.float16): h, l1, l2, lb, u1, a2, c1, c2, best = looks(net, x, net2)
            c = torch.minimum(c1, c2); al = getattr(a, "align", False)      # align: letters aligned, see clashfix.py (H24)
            if al: from clashfix import clash as aligned; full = aligned(u1, a2, best); c = c - 100 * full.any(1).float()
            k = c.argsort()[:128]                               # the reader is frozen: learn from the half it doubts most
            h, best, u1, a2 = h[k], best[k], u1[k], a2[k]; gt = viterbi(lb[k].log_softmax(-1), Y[i[k]], L[i[k]])
            m = full[k] if al else clash(u1, a2); r = torch.rand(len(k), 1, device=dev); r = torch.where(m.any(1, keepdim=True) | (r >= .6), r, .7) if al else r; hide = torch.rand(gt.shape, device=dev) < torch.rand(len(k), 1, device=dev)
            s = torch.where(r < .6, torch.where(m, MASK, best), torch.where((r < .9) & ~hide, gt, MASK))
            lm = (s == MASK).float(); bad = (torch.rand(gt.shape, device=dev) < .03) & (s != MASK)
            s = torch.where(bad, torch.randint(0, MASK, gt.shape, device=dev), s)
            if a.mode == "plain": s = torch.full_like(s, MASK)
            with torch.autocast("cuda", torch.float16): lr = ref(h, s)
            ce = F.cross_entropy((lr.float() + lb[k].log_softmax(-1)).transpose(1, 2), gt, reduction="none"); w = lm * (1 + 4 * m.float())
            loss = (ce * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ref.parameters(), 2.); sc.step(opt); sc.update()
            step += 1; seen += len(idx); tot += loss.detach(); cl += m.float().mean()
            if step == 100: print(f"step 100: {seen / (time.time() - t0):.0f} lines/s", flush=True)
        torch.save(ref.state_dict(), ROOT / f"ckpt/{a.name}.pt")
        print(f"EPOCH {ep + 1} loss {tot.item() / len(bat):.4f} clashing frames {100 * cl.item() / len(bat):.1f}% {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


@torch.no_grad()
def evaluate(names, a):
    sys.argv = ["research/readers/joint_eval.py"]
    from joint_eval import RT, RX, ST, SX, src
    from bench import text
    net, net2, denc = readers(a); src = np.array(src); acc = {}; use = {}; R = {}
    for n in names: R[n] = Refiner(denc).to(dev).eval(); R[n].load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt"))

    def fill(r, h, lb, s, m, steps, plain):
        s = torch.where(m, MASK, s); left = m.clone(); lp = torch.zeros(m.shape, device=dev)
        for t in range(steps):                                  # the surest frames are written first and seen by the next step
            p, v = r(h, torch.full_like(s, MASK) if plain else s).add(lb.log_softmax(-1)).softmax(-1).max(-1); p = p.masked_fill(~left, -1)
            if t == steps - 1: go = left
            else:
                kth = torch.ceil(left.sum(1, keepdim=True) / (steps - t)).long().clamp(min=1); go = left & (p >= p.sort(1, descending=True)[0].gather(1, kth - 1))
            s = torch.where(go, v, s); lp = torch.where(go, p.clamp(min=1e-6).log(), lp); left = left & ~go
        return s, lp.sum(1)

    for xs, T, masks in ((SX, ST, {"synthetic": np.ones(len(SX), bool)}), (RX, RT, {d: src == d for d in ("sroie", "cord")})):
        g, out, used = {}, {}, np.zeros(len(xs), bool)
        for i, x in enumerate(xs): g.setdefault(x.shape[3], []).append(i)
        for ix in g.values():
            for b in range(0, len(ix), 128):
                k = ix[b:b + 128]; h, l1, l2, lb, u1, a2, c1, c2, best = looks(net, torch.cat([xs[i] for i in k]), net2)
                go = (c1 < SURE)[:, None]; m = clash(u1, a2) & go; base = torch.where(go, best, u1)
                cb = (lb.softmax(-1).max(-1)[0].clamp(min=1e-6).log() * m).sum(1)      # how sure the kept look was on the same frames
                res = {"first look": u1, "relook": base, "mean of both looks": torch.where(m, (l1.softmax(-1) + l2.softmax(-1)).argmax(-1), base)}
                for n, r in R.items():
                    p = "plain" in n
                    for st in ((1,) if p else (1, 4)):
                        v, c = fill(r, h, lb, base, m, st, p); res[f"{n} {st} step"] = v; res[f"{n} {st} step, if surer"] = torch.where((c > cb)[:, None], v, base)
                for kk, v in res.items():
                    o = out.setdefault(kk, [None] * len(xs))
                    for i, w in zip(k, v.cpu().numpy()): o[i] = text(w).strip()
                for i, w in zip(k, m.any(1).cpu().numpy()): used[i] = w
        for d, mk in masks.items():
            use[d] = used[mk].mean()
            for kk, o in out.items(): acc.setdefault(kk, {})[d] = np.array([(p.upper() == t.upper()) if d == "sroie" else p == t for p, t in zip(o, T)], float)[mk]
    G = {}
    for kk in acc: G.setdefault(kk.replace("_s1", ""), []).append(kk)
    M = {k: {d: np.mean([acc[q][d] for q in v], 0) for d in use} for k, v in G.items()}
    print("lines with a clash, %:", {d: round(100 * float(v), 1) for d, v in use.items()})

    def show(lab, A, B): print(f"{lab:44s} " + "  ".join(f"{d} {100 * B[d].mean():.2f} ({100 * (B[d] - A[d]).mean():+.2f}+-{100 * (B[d] - A[d]).std() / len(A[d]) ** .5:.2f})" for d in use), flush=True)
    for k in M: show(f"{k} [{len(G[k])}] vs relook", M["relook"], M[k])
    q = [k for k in M if "step" in k]; pl = {k.endswith("surer"): k for k in q if "plain" in k}
    for k in q:
        if pl and "plain" not in k: show(f"{k} vs plain", M[pl[k.endswith("surer")]], M[k])
    for k in q:
        if "text" in k and k.replace("text", "diffusion") in M: show(f"{k} vs untaught", M[k.replace("text", "diffusion")], M[k])
    print("EVALDONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["train", "eval"]); p.add_argument("names", nargs="+")
    p.add_argument("--reader", default=READER); p.add_argument("--second", default=""); p.add_argument("--pre", default="")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--epochs", type=int, default=2); p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "eval": evaluate(a.names, a)
    else: a.name, a.mode = a.names; assert a.mode in ("diffusion", "plain"); train(a)
