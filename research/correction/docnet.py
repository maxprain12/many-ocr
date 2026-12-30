"""Correcting the doubtful letters of a receipt while seeing ALL its lines (H28).
  python tools/run.py docnet train NAME diffusion|plain|ar [--scope doc|line] [--seed S] [--steps N]      then scores VALIDATION and keeps the hits per line
  python tools/run.py docnet compare NAME ...                                                          paired, +- clustered by receipt
Same network, data, steps and inputs for all; only what it may know about the OTHER doubtful letters changes:
  plain      nothing: every doubtful letter is decided at once, in one pass          (control 1: no diffusion)
  ar         those before it, already written: one pass per doubtful letter          (control 2: letter by letter, like an LLM)
  diffusion  any subset: the surest are uncovered first, in a few passes
  --scope line gives the same network one line at a time                            (control 3: is it the receipt, or only the network?)"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import CHARS, D, NCLS, ROOT
from model import MASK, nparams

dev = "cuda"; RES = ROOT / "results/docnet"; VAL = ("synth_val", "val_sroie", "val_cord")


class Block(nn.Module):
    def __init__(s, d, h=4):
        super().__init__(); s.h = h; s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.conv = nn.Conv1d(d, d, 9, padding=4, groups=d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d); s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def dw(s, x):
        """Same as s.conv(x); cuDNN spends 50 ms planning every new shape of a grouped convolution."""
        return (F.pad(x, (4, 4)).unfold(2, 9, 1) * s.conv.weight[:, 0][:, None]).sum(-1) + s.conv.bias[:, None]

    def forward(s, x, pad):
        x = x + s.dw((s.n1(x) * pad[..., None]).transpose(1, 2)).transpose(1, 2); B, T, C = x.shape
        q, k, v = s.qkv(s.n2(x)).reshape(B, T, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=pad[:, None, None]).transpose(1, 2).reshape(B, T, C)); return x + s.ff(s.n3(x))


class DocNet(nn.Module):
    def __init__(s, df, d=160, n=3):
        super().__init__(); s.st = nn.Embedding(NCLS + 2, d); s.ca, s.cb, s.cw = (nn.Embedding(NCLS + 2, d) for _ in range(3)); s.ln, s.col, s.kind = nn.Embedding(256, d), nn.Embedding(128, d), nn.Embedding(3, d)
        s.f = nn.Sequential(nn.LayerNorm(df), nn.Linear(df, d)); s.p = nn.Linear(NCLS, d); s.b = nn.ModuleList([Block(d) for _ in range(n)]); s.n, s.head = nn.LayerNorm(d), nn.Linear(d, NCLS)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
        for m in (s.st, s.ca, s.cb, s.cw, s.ln, s.col, s.kind): nn.init.normal_(m.weight, std=.3)

    def forward(s, b, state, blind):
        """state: letter, or MASK. blind: hidden letters with no evidence at all (language practice while training)."""
        ev = b["d"] & ~blind; x = s.st(state) + s.ln(b["ln"].clamp(max=255)) + s.col(b["col"].clamp(max=127)) + s.kind(torch.where(blind, 2, b["d"].long()))
        x = x + (s.ca(b["a"]) + s.cb(b["b"]) + s.cw(b["w"])) * ev[..., None]
        i = ev.nonzero(as_tuple=True); e = s.f(b["feat"][b["f"][i]].float()) + s.p(b["prob"][b["f"][i]].float()); x = x.index_put(i, e.to(x.dtype), accumulate=True)
        for m in s.b: x = m(x, b["pad"])
        y = s.head(s.n(x)).float(); lp = b["prob"][b["f"][i]].float().clamp(min=1e-4).log(); lp.scatter_(1, b["w"][i][:, None], lp.amax(1, keepdim=True) + .5); return y.index_put(i, lp, accumulate=True)


class Set:
    """Slots of one or more files; a unit is a receipt or a single line."""
    def __init__(s, names, scope):
        Z = [torch.load(D / f"slots{os.environ.get('SLOT_TAG', '')}_{n}.pt", weights_only=False) for n in names]; s.v = {}; off = ol = 0; U = []; s.text, s.ev, s.rec = [], [], []; so = 0
        for q, z in enumerate(Z):
            z["f"] = torch.where(z["f"] >= 0, z["f"] + off, 0); off += len(z["feat"]); z["line"] = z["line"] + ol; ol += len(z["text"]); s.text += z["text"]; s.ev += z["ev"]
            key = z["doc"] if scope == "doc" else z["line"]; e = (key[1:] != key[:-1]).nonzero()[:, 0] + 1; e = torch.cat([torch.tensor([0]), e, torch.tensor([len(key)])]).numpy(); U.append(np.stack([e[:-1], e[1:], np.full(len(e) - 1, q)], 1) + [so, so, 0]); so += len(key)
            r = np.zeros(len(z["text"]), int); r[(z["line"] - ol + len(z["text"])).numpy()] = z["doc"].numpy(); s.rec.append(r)
        s.rec = np.concatenate(s.rec)
        for k in ("a", "b", "w", "d", "f", "y", "ln", "col", "line"): s.v[k] = torch.cat([z[k] for z in Z]).to(dev)
        s.v["d"] = s.v["d"] > 0; s.feat = torch.cat([z["feat"] for z in Z]); s.prob = torch.cat([z["prob"] for z in Z]); s.u = np.concatenate(U)
        if scope == "line": s.v["ln"] = s.v["ln"] * 0

    def batches(s, rng=None, budget=26000, cap=1400):
        u = s.u.copy()
        if rng is not None:
            L = u[:, 1] - u[:, 0]; k = L > cap; u[k, 0] += (rng.random(k.sum()) * (L[k] - cap)).astype(int); u[k, 1] = u[k, 0] + cap
        L = u[:, 1] - u[:, 0]; o = np.argsort(L * (1 + .1 * rng.random(len(L))) if rng is not None else L); out, i = [], 0
        while i < len(o):
            j = i + 1
            while j < len(o) and (j - i + 1) * L[o[i:j + 1]].max() <= budget and j - i < 1024: j += 1
            out.append(u[o[i:j]]); i = j
        return [out[i] for i in rng.permutation(len(out))] if rng is not None else out

    def get(s, u):
        a, L = torch.from_numpy(u[:, 0]).to(dev), torch.from_numpy(u[:, 1] - u[:, 0]).to(dev); t = torch.arange(int(L.max()), device=dev); pad = t < L[:, None]; ix = torch.where(pad, a[:, None] + t, 0)
        b = {k: v[ix] for k, v in s.v.items()}; b["pad"] = pad; b["d"] = b["d"] & pad; b["y"] = torch.where(pad, b["y"], -1); i = b["f"][b["d"]].cpu(); b["f"] = (b["d"].flatten().cumsum(0) - 1).view_as(b["d"]).clamp(min=0)
        b["feat"], b["prob"] = (v[i].pin_memory().to(dev, non_blocking=True) for v in (s.feat, s.prob)); return b


def hide(b, mode):
    """Training state: which doubtful letters are still covered, and what the uncovered ones say."""
    B, T = b["d"].shape; r = lambda *q: torch.rand(*q, device=dev); known = b["y"] >= 0
    if mode == "plain": show = torch.zeros_like(b["d"])
    elif mode == "ar": n = b["d"].cumsum(1); show = n <= (r(B, 1) * n[:, -1:]).floor()
    else: show = r(B, T) < torch.where(r(B, 1) < .3, 0., r(B, 1))
    show = show & b["d"] & known; blind = ~b["d"] & b["pad"] & known & (r(B, T) < .06) & (b["w"] < NCLS); told = torch.where(r(B, T) < .05, b["w"], b["y"])
    return torch.where(show, told, torch.where(b["d"] | blind, MASK, b["w"])), b["d"] & ~show & known, blind


@torch.no_grad()
def decode(net, S, mode, K):
    """Letters of every slot. K passes; the ar control uses as many as there are doubtful letters. -> letters, mean passes per unit"""
    out = S.v["w"].clone(); np_ = []
    for u in S.batches(budget=40000):
        b = S.get(u); left = b["d"].clone(); s = torch.where(left, MASK, b["w"]); no = torch.zeros_like(left); n = left.sum(1); steps = int(n.max()) if mode == "ar" else K
        for t in range(steps):
            with torch.autocast("cuda", torch.float16): lg = net(b, s, no)
            p, w = lg.softmax(-1).max(-1)
            if mode == "ar": pick = left & (left.cumsum(1) == 1)
            elif t < steps - 1: q = p.masked_fill(~left, -1); k = (left.sum(1, keepdim=True) / (steps - t)).ceil().long().clamp(min=1); pick = left & (q >= q.sort(1, descending=True)[0].gather(1, k - 1))
            else: pick = left
            s = torch.where(pick, w, s); left = left & ~pick
        np_.append(n.cpu() if mode == "ar" else torch.where(n > 0, K, 0).cpu()); t = torch.arange(s.shape[1], device=dev); ix = torch.from_numpy(u[:, 0]).to(dev)[:, None] + t; out[ix[b["pad"]]] = s[b["pad"]]
    return out, torch.cat(np_).float().mean().item()


def hits(S, letters, fold):
    T = [[] for _ in S.text]
    for i, c in zip(S.v["line"].tolist(), letters.tolist()):
        if 0 < c < NCLS: T[i].append(CHARS[c - 1])
    z = (lambda x: x.strip().upper()) if fold else (lambda x: x.strip()); T = ["".join(x).strip() for x in T]; k = np.flatnonzero([e and t is not None for e, t in zip(S.ev, S.text)])
    return k, np.array([z(T[i]) == z(S.text[i]) for i in k], float), T


def score(net, name, mode, scope, save=True):
    net.eval(); r = {}
    for v in VAL:
        S = Set([v], scope); base = hits(S, S.v["w"], v == "val_sroie"); k = base[0]; r[f"{v}/vote"] = base[1]; r[f"{v}/rec"] = S.rec[k]; msg = f"  {v:10s} vote {100 * base[1].mean():.2f}"
        for K in ((1, 4, 8) if mode == "diffusion" else (1,)):
            l, n = decode(net, S, mode, K); h = hits(S, l, v == "val_sroie")[1]; r[f"{v}/{K}"] = h; d = S.v["d"] & (S.v["y"] >= 0); msg += f" | {mode} {K}: {100 * h.mean():.2f} (+{int((h > base[1]).sum())} -{int((h < base[1]).sum())}; doubtful slots right {100 * (l[d] == S.v['y'][d]).float().mean():.2f}, vote {100 * (S.v['w'][d] == S.v['y'][d]).float().mean():.2f}; {n:.1f} passes)"
        print(msg, flush=True)
    if save: RES.mkdir(parents=True, exist_ok=True); np.savez(RES / f"{name}.npz", **r)
    net.train()


def train(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); S = Set(["synth", "sroie", "sroie_photo"], a.scope); net = DocNet(S.feat.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02, fused=True); sc = torch.amp.GradScaler()
    print(json.dumps(dict(vars(a), params=nparams(net), units=len(S.u), slots=len(S.v["y"]), feat_gb=round(S.feat.numel() * 2 / 1e9, 2))), flush=True); t0 = time.time(); step = ep = 0; tot = torch.zeros(3, device=dev)
    while step < a.steps:
        ep += 1
        for u in S.batches(rng, a.budget):
            for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (step + 1) / 200) * (.5 + .5 * math.cos(math.pi * step / a.steps)) + 1e-6
            b = S.get(u); s, m, bl = hide(b, a.mode)
            if a.scope == "doc": b["ln"] = b["ln"] + torch.randint(0, 40, (len(u), 1), device=dev) * (torch.rand(len(u), 1, device=dev) < .5)
            with torch.autocast("cuda", torch.float16): lg = net(b, s, bl)
            ce = F.cross_entropy(lg.transpose(1, 2), b["y"].clamp(0, NCLS - 1), reduction="none"); l1 = (ce * m).sum() / m.sum().clamp(min=1); l2 = (ce * bl).sum() / bl.sum().clamp(min=1)
            opt.zero_grad(); sc.scale(l1 + .1 * l2).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); step += 1; tot += torch.stack([l1.detach(), l2.detach(), torch.ones((), device=dev)])
            if step % 500 == 0 or step == 50: q = (tot / tot[2]).tolist(); tot *= 0; print(f"step {step} epoch {ep} {time.time() - t0:.0f}s doubtful {q[0]:.4f} hidden {q[1]:.3f}", flush=True)
            if step >= a.steps: break
    torch.save(net.state_dict(), ROOT / f"ckpt/{a.name}.pt"); del S; torch.cuda.empty_cache(); score(net, a.name, a.mode, a.scope); print("DONE", flush=True)


def compare(names):
    R = {}
    for n in names:
        z = np.load(RES / f"{n}.npz"); z = {k: z[k] for k in z.files}; fam = n.rsplit("_s", 1)[0]
        for k in {k.split("/")[1] for k in z} - {"rec", "vote"}: R.setdefault(f"{fam} {k}", []).append(z)
    def row(lab, f, g):
        o = []
        for v in VAL:
            x, y = f(v), g(v); d = 100 * (x - y); rec = next(iter(R.values()))[0][f"{v}/rec"]; c = np.unique(rec, return_inverse=True)[1]; se = np.sqrt((np.bincount(c, d - d.mean()) ** 2).sum()) / len(d); o.append(f"{v} {100 * x.mean():.2f} ({d.mean():+.2f}+-{se:.2f})")
        print(f"{lab:34s} " + "  ".join(o))
    get = lambda q: (lambda v: np.mean([z[f"{v}/{q.split(' ')[1]}"] for z in R[q]], 0)); vote = lambda v: next(iter(R.values()))[0][f"{v}/vote"]; S = sorted(R)
    for q in S: row(f"{q} [{len(R[q])}] vs vote", get(q), vote)
    for q in S:
        for p in S:
            if p.split(" ")[0] != q.split(" ")[0] and (("diff" in q and "diff" not in p) or ("line" not in q and "line" in p and ("diff" in q) == ("diff" in p) and p[-1] == q[-1])): row(f"{q} vs {p}", get(q), get(p))
    print("COMPAREDONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("names", nargs="*"); p.add_argument("--scope", default="doc"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=5000); p.add_argument("--budget", type=int, default=26000); a = p.parse_args()
    if a.cmd == "compare": compare(a.names)
    else: a.name, a.mode = a.names; assert a.mode in ("diffusion", "plain", "ar"); train(a)
