"""Third trainer: diffusion as a TEACHER.   python tools/run.py train3 NAME --epochs 6 [--rcpt] [--aux diffusion|plain] [--photo]

Until now the diffusion refiner sat on top of a frozen reader and was paid for at every line read. Here it sits on the reader
only while training: a masked-diffusion head must restore hidden frame labels from the reader's features plus the labels left
visible, and its gradient shapes those features. It is thrown away afterwards, so reading costs exactly the same as before.
  --aux plain      the control: same head, same loss, but the state is always fully masked, so there is no diffusion
  --rcpt           adds the synthetic receipt lines of receipts.py
  --rcptfile F     which receipt lines: rcpt, or rcpt_morph (morph.py: same texts, invented typefaces)
  --sym            composite symbols (symbols.py): ",000", "00", "ll"... are one class each. Not with --aux
  --teacher T      distillation (H15): the frozen big reader ckpt/T.pt reads the same augmented line, and the student must also match its
                   probabilities frame by frame. Only at training time
  --blind          space-blind loss (H44) on the --extra lines: their labels do not say reliably where the spaces are, so a space counts as
                   "no letter" there. Those lines teach letters; where spaces go is learnt from the other sources
  --boost T        complementary reader (H26): every line weighs 1 + G x (1 - P), P = probability that the frozen small reader ckpt/T.pt gives to the
                   right text of that same augmented line. "self" = the control: P is its own, so it studies hard lines, not the partner's failures
  --foil sep       erratum against label (H52): in amounts the right text must also beat the same text with one separator swapped (, for .), as a coin
                   toss: + W x softplus(nll(right) - nll(erratum)). "digit" = the control: same lines, same term, the erratum is a wrong digit.
                   Lines labelled by our own readers (wild*) are left out: their labels carry the very mistake we want to unlearn
  --photo          stronger photometric noise on training lines: faint print, uneven light, contrast stretched as in inference
Everything else (buckets, pruning, EMA, schedule, validation) is train2.py. NAME.aux.pt keeps the head for joint_eval.py."""
import argparse, json, math, time

import numpy as np
import torch
import torch.nn.functional as F

from data import D, NCLS, STOI
from model import MASK, READERS, Reader, Refiner, load_reader, nparams
from symbols import NSYM, recode
from train import NVAL, augment, make_state
from train2 import CK, dev, pack, validate

SP = STOI[" "]


def stretch(x):
    lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True)
    return (x - lo) / (hi - lo).clamp(min=8 / 255) * 2 - 1


def photo(x):
    """uint8 B,H,W -> float B,1,H,W. Fainter and less even than train.augment; half of the lines are contrast stretched."""
    B, h, w = x.shape; u = lambda *s: torch.rand(*s, device=x.device)
    x = x.float()[:, None] / 255
    b = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1); bb = F.avg_pool2d(F.pad(b, (1, 1, 1, 1), mode="replicate"), 3, 1)
    r = u(B, 1, 1, 1); x = torch.where(r < .2, bb, torch.where(r < .45, b, x))
    paper = .45 + .55 * u(B, 1, 1, 1); ink = paper * (1 - (.15 + .85 * u(B, 1, 1, 1)))
    gx, gy = torch.linspace(-1, 1, w, device=x.device), torch.linspace(-1, 1, h, device=x.device)[:, None]
    light = 1 + (u(B, 1, 1, 1) - .5) * .6 * gx + (u(B, 1, 1, 1) - .5) * .4 * gy
    x = (ink + x * (paper - ink)) * light
    x = x + torch.randn_like(x) * u(B, 1, 1, 1) ** 2 * .12
    x = torch.where(u(B, 1, 1, 1) < .1, 1 - x, x).clamp(0, 1)
    return torch.where(u(B, 1, 1, 1) < .5, stretch(x), (x - .5) * 2)


def merge_spaces(lp, m):
    """Lines in m (1,B): a space counts as no letter."""
    v = lp.clone(); v[..., 0] = torch.where(m, torch.logaddexp(lp[..., 0], lp[..., SP]), lp[..., 0]); v[..., SP] = torch.where(m, torch.full_like(lp[..., SP], -30.), lp[..., SP]); return v


DIG = [STOI[c] for c in "0123456789"]; DOT, COM = STOI["."], STOI[","]


def foil(Y, how):
    """Y (B,LMAX) -> (rows that hold an amount with a separator, their labels with ONE character changed)."""
    dg = torch.isin(Y, torch.tensor(DIG, device=Y.device)); sep = torch.zeros_like(dg); sep[:, 1:-1] = ((Y == DOT) | (Y == COM))[:, 1:-1] & dg[:, :-2] & dg[:, 2:]
    r = sep.any(1).nonzero()[:, 0]
    if not len(r): return r, None
    Z = Y[r].clone(); at = torch.multinomial((sep if how == "sep" else dg)[r].float(), 1); c = Z.gather(1, at)
    if how == "sep": new = torch.where(c == DOT, COM, DOT)
    else: D_ = torch.tensor(DIG, device=Y.device); k = (c == D_[None]).float().argmax(1, keepdim=True); new = D_[(k + torch.randint(1, 10, k.shape, device=Y.device)) % 10]
    return r, Z.scatter(1, at, new)


class Guide(torch.nn.Module):
    """Attention decoder: next letter from the letters before and all the frames. Label 0 ends the line and also starts it."""
    def __init__(s, d, lmax=130):
        super().__init__(); s.d = d; s.e, s.p, s.fp = torch.nn.Embedding(NCLS, d), torch.nn.Embedding(lmax, d), torch.nn.Embedding(128, d)
        s.l = torch.nn.TransformerDecoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True); s.n, s.o = torch.nn.LayerNorm(d), torch.nn.Linear(d, NCLS)

    def forward(s, f, Y):
        y = F.pad(Y, (1, 0)); n = y.shape[1]; r = torch.arange(max(n, f.shape[1]), device=y.device)
        return s.o(s.n(s.l(s.e(y) + s.p(r[:n]), f + s.fp(r[:f.shape[1]]), tgt_mask=torch.ones(n, n, dtype=torch.bool, device=y.device).triu(1))))


def main(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.backends.cudnn.benchmark = False
    z = np.load(D / "train.npz"); P = [tuple(z[k] for k in "XWYL")]; n0 = len(P[0][1]) - NVAL
    vX, vY, vL = (torch.from_numpy(P[0][j][n0:].astype(t)) for j, t in ((0, np.uint8), (2, np.int64), (3, np.int64)))
    P[0] = tuple(v[:n0] for v in P[0]); own = []
    if a.rcpt: r = np.load(D / f"{a.rcptfile}.npz"); P.append(tuple(r[k] for k in "XWYL"))
    if a.real: r = np.load(D / "real_train32.npz"); P += [tuple(r[k] for k in "XWYL")] * a.real
    for q in filter(None, getattr(a, "also", "").split(",")): r = np.load(D / f"{q}.npz"); own += [(sum(len(p[1]) for p in P), len(r["L"]))] if q.startswith("wild") else []; P.append(tuple(r[k] for k in "XWYL"))      # thermal.py, pboxes.py: read normally, spaces included
    if getattr(a, "extra", ""):                                             # NAMExTIMES: one more source of lines (coru.py)
        q, t = a.extra.rsplit("x", 1); r = np.load(D / f"{q}.npz"); P += [tuple(r[k] for k in "XWYL")] * int(t); nx = len(r["L"]) * int(t)
    pix, rows, Bs, off = {}, [], [], {}
    for p in P:                                             # bucket every source on its own: never two full copies in memory
        T, row, B = pack(p[0], p[1])
        for b, t in T.items():
            row[B == b] += off.get(b, 0); off[b] = off.get(b, 0) + len(t); pix.setdefault(b, []).append(t)
        rows.append(row); Bs.append(B)
    Y, L = (np.concatenate([p[j] for p in P]).astype(np.int64) for j in (2, 3)); del P, z, T
    if getattr(a, "blind", False):
        assert a.extra and not a.sym
        for i in range(len(L) - nx, len(L)): k = Y[i, :L[i]]; k = k[k != SP]; Y[i] = 0; Y[i, :len(k)] = k; L[i] = len(k)
        assert L.min() > 0
    if a.sym:                                               # val_ema is then strict: right text cut into other groups counts as wrong
        assert not a.aux; Y, L = recode(Y, L); vY, vL = (torch.from_numpy(v) for v in recode(vY.numpy(), vL.numpy()))
    for b in list(pix): pix[b] = torch.cat(pix[b])
    row, B = np.concatenate(rows), np.concatenate(Bs); n = len(L); Y, L = torch.from_numpy(Y).to(dev), torch.from_numpy(L).to(dev)
    net = Reader(**READERS[a.arch], **(dict(ncls=NSYM) if a.sym else {})).to(dev)
    if a.init:
        miss, extra = net.load_state_dict(torch.load(CK / a.init), strict=False); assert not extra and all(k.startswith(("more.", "far.")) for k in miss), (miss, extra)
    gd = Guide(net.head.in_features).to(dev) if getattr(a, "guide", 0) else None
    tea = load_reader(CK / f"{a.teacher}.pt", "big").to(dev) if a.teacher else None
    par = load_reader(CK / f"{a.boost}.pt", "small").to(dev) if getattr(a, "boost", "") not in ("", "self") else None
    head = Refiner(net.d).to(dev) if a.aux else None
    ps = list(net.parameters()) + (list(head.parameters()) if head else [])
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    new = [p for k, p in net.named_parameters() if k.startswith(("more.", "far."))] + (list(gd.parameters()) if gd else []); ids = {id(p) for p in new}
    gr = [dict(params=[p for p in ps if id(p) not in ids], mul=1.)] + ([dict(params=new, mul=4.)] if new else []); ps += list(gd.parameters()) if gd else []      # blocks born today learn faster
    opt = torch.optim.AdamW(gr, a.lr, weight_decay=0.02, fused=True); sc = torch.amp.GradScaler()
    print(json.dumps(dict(vars(a), params=nparams(net), lines=n)), flush=True); aug = photo if a.photo else augment
    last = torch.full((n,), 1e9, device=dev); t0, step, seen, done = time.time(), 0, 0, 0.
    for ep in range(a.epochs):
        ls = last.cpu().numpy(); wt = np.ones(n, np.float32); keep = np.arange(n)
        if a.prune and 0 < ep < a.epochs - 1:
            easy = ls < ls.mean(); drop = easy & (rng.random(n) < a.prune); wt[easy] = 1 / (1 - a.prune); keep = np.flatnonzero(~drop)
        elif ep == 0 and getattr(a, "half", False): keep = np.flatnonzero(rng.random(n) < .5)      # memo.py: a shorter first epoch
        wt = torch.from_numpy(wt).to(dev); bat = []
        for b in np.unique(B):
            i = rng.permutation(keep[B[keep] == b]); bat += [(int(b), i[j:j + a.bs]) for j in range(0, len(i) - a.bs + 1, a.bs)]
        tot = torch.zeros((), device=dev); ta = torch.zeros((), device=dev)
        for q, j in enumerate(rng.permutation(len(bat))):
            b, idx = bat[j]; i = torch.from_numpy(idx).to(dev, non_blocking=True)
            f = done + (q / len(bat)) / a.epochs; warm = min(1, (step + 1) / 500)
            for g in opt.param_groups: g["lr"] = g["mul"] * a.lr * warm * (0.5 + 0.5 * math.cos(math.pi * f)) + 1e-6
            x = aug(pix[b][torch.from_numpy(row[idx])].pin_memory().to(dev, non_blocking=True)); l = L[i]
            with torch.autocast("cuda", torch.float16): h, lg = net(x)
            lp = lg.float().log_softmax(-1).transpose(0, 1)
            if getattr(a, "blind", False):
                lp = merge_spaces(lp, (i >= n - nx)[None])
            per = F.ctc_loss(lp, Y[i], torch.full_like(l, lp.shape[0]), l, reduction="none", zero_infinity=True) / l
            if getattr(a, "boost", ""):
                with torch.no_grad():
                    pp = per
                    if par is not None:
                        with torch.autocast("cuda", torch.float16): q_ = par(x)[1]
                        q_ = q_.float().log_softmax(-1).transpose(0, 1); q_ = merge_spaces(q_, (i >= n - nx)[None]) if a.blind else q_
                        pp = F.ctc_loss(q_, Y[i], torch.full_like(l, len(q_)), l, reduction="none", zero_infinity=True) / l
                    w_ = 1 + a.boostg * (1 - torch.exp(-pp * l)); ta += (w_.mean() - 1) / a.boostg; w_ = w_ / w_.mean()
                loss = (per * wt[i] * w_).mean()
            else: loss = (per * wt[i]).mean()
            last[i] = per.detach()
            if getattr(a, "foil", ""):
                r, Z = foil(Y[i], a.foil); ok = torch.ones(len(r), dtype=torch.bool, device=dev)
                for s0, m0 in own: ok &= ~((i[r] >= s0) & (i[r] < s0 + m0))
                r, Z = r[ok], Z[ok] if Z is not None else None
                if len(r):
                    bad = F.ctc_loss(lp[:, r], Z, torch.full_like(l[r], lp.shape[0]), l[r], reduction="none", zero_infinity=True); good = per[r] * l[r]; fin = (bad > 0) & (good > 0)
                    fl = (F.softplus(good - bad) * fin).sum() / len(i); loss = loss + a.foilw * fl; ta += fl.detach()
            if tea is not None:
                with torch.no_grad(), torch.autocast("cuda", torch.float16): tl = tea(x)[1]
                q_ = tl.float().log_softmax(-1); q_ = merge_spaces(q_.transpose(0, 1), (i >= n - nx)[None]).transpose(0, 1) if getattr(a, "blind", False) else q_; kd = (q_.exp() * (q_ - lp.transpose(0, 1))).sum(-1).sum(1) / l     # per character, like the CTC loss
                kd = (1 - a.kdw) * loss + a.kdw * (kd * wt[i]).mean(); ta += (kd - loss).detach(); loss = kd
            if gd is not None:                                              # a letter-by-letter reader on the same features, thrown away afterwards
                with torch.autocast("cuda", torch.float16): lw = gd(h[..., :gd.d], Y[i])
                T_ = Y.shape[1] + 1; tg = F.pad(Y[i], (0, 1)); at = torch.arange(T_, device=dev)[None]; m = (at <= l[:, None]) & (i < n - (nx if getattr(a, "blind", False) else 0))[:, None]
                ce = F.cross_entropy(lw.float().transpose(1, 2), tg, reduction="none"); la = (ce * m).sum() / m.sum().clamp(min=1); loss = loss + a.guide * la; ta += la.detach()
            if head is not None and step >= a.auxfrom and step % a.auxevery == 0:      # alignments mean nothing before the reader can read
                with torch.no_grad(): s, gt = make_state(lg.detach(), Y[i], l)
                if a.aux == "plain": s = torch.full_like(s, MASK)
                with torch.autocast("cuda", torch.float16): lr = head(h, s)
                ce = F.cross_entropy(lr.float().transpose(1, 2), gt, reduction="none"); m = (s == MASK).float() * (i < n - (nx if getattr(a, "blind", False) else 0))[:, None]      # CORU: its spaces are not reliable
                la = (ce * m).sum() / m.sum().clamp(min=1); loss = loss + a.auxw * la; ta += la.detach()
            opt.zero_grad(set_to_none=False); sc.scale(loss).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ps, 2.0); sc.step(opt); sc.update()
            step += 1; seen += len(idx); tot += per.detach().mean()
            if step % 4 == 0:
                m = min(0.99, step / (step + 40)); s = net.state_dict()
                kf = [k for k in ema if s[k].is_floating_point()]
                torch._foreach_lerp_([ema[k] for k in kf], [s[k].float() for k in kf], 1 - m)
            if step == 300: print(f"step 300: {seen / (time.time() - t0):.0f} lines/s", flush=True)
        done = (ep + 1) / a.epochs; tr = time.time() - t0
        raw = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: (v if raw[k].is_floating_point() else raw[k]) for k, v in ema.items()}); ve = validate(net, vX, vY, vL)
        torch.save(net.state_dict(), CK / f"{a.name}.pt"); net.load_state_dict(raw)
        if head is not None: torch.save(head.state_dict(), CK / f"{a.name}.aux.pt")
        print(f"EPOCH {ep + 1} loss {tot.item() / len(bat):.4f} aux {ta.item() * a.auxevery / len(bat):.4f} val_ema {ve:.4f} seen {seen} steps {step} {time.time() - t0:.0f}s {seen / tr:.0f} lines/s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("name"); p.add_argument("--arch", default="small"); p.add_argument("--rcptfile", default="rcpt"); p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--prune", type=float, default=0.5)
    p.add_argument("--real", type=int, default=3); p.add_argument("--rcpt", action="store_true"); p.add_argument("--photo", action="store_true"); p.add_argument("--sym", action="store_true")
    p.add_argument("--guide", type=float, default=0.)
    p.add_argument("--aux", choices=["", "diffusion", "plain"], default=""); p.add_argument("--auxw", type=float, default=0.3)
    p.add_argument("--auxfrom", type=int, default=600); p.add_argument("--auxevery", type=int, default=2)
    p.add_argument("--boost", default=""); p.add_argument("--boostg", type=float, default=4.)
    p.add_argument("--foil", choices=["", "sep", "digit"], default=""); p.add_argument("--foilw", type=float, default=1.)
    p.add_argument("--teacher", default=""); p.add_argument("--kdw", type=float, default=0.5)
    p.add_argument("--extra", default=""); p.add_argument("--also", default=""); p.add_argument("--init", default=""); p.add_argument("--blind", action="store_true"); p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
