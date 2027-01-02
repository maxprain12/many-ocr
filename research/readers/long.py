"""H139: long training. Same reader, loss, wear and schedule as train3.py + nearby.py; what is new is only what a run of hours needs.

  python tools/run.py long pack SOURCE ...                    data/packs/SOURCE: pixels by width on disk; training loads each width once (reading them line by line from disk was four times too slow)
  python tools/run.py long train NAME --src a,b*3,... --views 28e6 [--blindsrc coru] [--init v8_long.pt] [--arch far2] [--seed 10]
       --views   how long: lines studied, counting repeats. Two sets of different size get the SAME training
       NAME.state.pt every ten minutes: started again after a cut, it goes on from there
       --twin W  (H137, CR-CTC, https://arxiv.org/abs/2410.05101) every line goes in twice, with different wear and different hidden bands, and both readings must agree
                 (W x KL both ways, frame by frame). A batch holds half the lines, so steps and card time are those of the plain run; --views counts both looks
                 Written before launching (30-12, queue v56): cr_11 (W 0.2) against lfo_11, same lines, seed and steps. PASSES with 3 standard errors on WildReceipt; then a control with the bands alone
       --choose which lines are easy, and so half of them dropped (H155, choose.py). late = under the mean loss, but lines never studied count 1e9, so everything is easy until none is left over
                 (what every reader up to v58 did); seen = under the mean of the lines already studied; blind = half of all of them, always
       --job     (H167, second.py) for the big reader: d = of twice the lines, first those that the small reader --first doubts; w = each line as the package hands it over, wider and stretched
       a copy NAME_vK.pt every 4 million views, to see how much each hour gives (WildReceipt, CORD), not to choose the last one by hand
Sources with *T are drawn T times per pass without taking T times the room.

Written before looking (29-12), queue v53. Same start (v8_long), same 28 million views, one seed:
  lo_10   the sources of frL_10 (694,579 lines per pass)
  lb_10   the same + wbig (6,024 new photographs) + gbig (new drawn lines)
DECIDES time: lo - frL_10 (3.5 million views) on the 423 WildReceipt pictures, 3 standard errors.   DECIDES data: lb - lo there, 3 standard errors.
ADOPT later also asks for nothing under -0.3 on CORD 800, srd, SROIE and wear2, and a second seed."""
import argparse, json, math, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import D, STOI, WMAX
from model import READERS, Reader, nparams
from train import NVAL, augment
from train2 import CK, dev, validate

PK = D / "packs"; SP = STOI[" "]


def packs(names):
    for s in names:
        z = np.load(D / f"{s}.npz"); X, W, Y, L = (z[k] for k in "XWYL"); d = PK / s; d.mkdir(parents=True, exist_ok=True)
        if s == "train": X, W, Y, L = (v[:-NVAL] for v in (X, W, Y, L))                          # the validation lines stay out
        B = np.minimum(WMAX, (W.astype(np.int64) + 16 + 31) // 32 * 32); row = np.zeros(len(B), np.int64)
        for b in np.unique(B): i = np.flatnonzero(B == b); row[i] = np.arange(len(i)); X[i, :, :b].tofile(d / f"{b}.bin")
        np.savez(d / "meta.npz", B=B.astype(np.int16), row=row, Y=Y, L=L); print(s, len(L), flush=True)
    print("PACKDONE")


class Store:
    def __init__(s, spec, blind):
        s.maps, src, at, Y, L, B, row, bl = [], [], [], [], [], [], [], []; base = 0
        for q in spec.split(","):
            n, _, t = q.partition("*"); z = np.load(PK / n / "meta.npz"); m = len(z["L"]); y, l = z["Y"].astype(np.int64), z["L"].astype(np.int64)
            if n in blind:
                for i in range(m): k = y[i, :l[i]]; k = k[k != SP]; y[i] = 0; y[i, :len(k)] = k; l[i] = len(k)
                assert l.min() > 0
            s.maps.append({int(b): np.fromfile(PK / n / f"{b}.bin", np.uint8).reshape(-1, 32, int(b)) for b in np.unique(z["B"])})
            src.append(np.full(m, len(s.maps) - 1)); Y.append(y); L.append(l); B.append(z["B"].astype(np.int64)); row.append(z["row"]); bl.append(np.full(m, n in blind)); at += [np.arange(m) + base] * int(t or 1); base += m
        s.src, s.B, s.row, s.at = (np.concatenate(v) for v in (src, B, row, at)); s.Y, s.L, s.bl = (torch.from_numpy(np.concatenate(v)).to(dev) for v in (Y, L, bl))

    def batch(s, b, i):
        """i = lines, all of width b -> pinned uint8"""
        o = np.empty((len(i), 32, b), np.uint8)
        for q in np.unique(s.src[i]): k = np.flatnonzero(s.src[i] == q); r = s.row[i[k]]; u = np.argsort(r); o[k[u]] = s.maps[q][b][r[u]]
        return torch.from_numpy(o).pin_memory()


def merge(lp, m):
    v = lp.clone(); v[..., 0] = torch.where(m, torch.logaddexp(lp[..., 0], lp[..., SP]), lp[..., 0]); v[..., SP] = torch.where(m, torch.full_like(lp[..., SP], -30.), lp[..., SP]); return v


def bands(x):
    """Up to two bands of 4 to 24 pixels painted with paper."""
    B, _, _, w = x.shape; m = torch.zeros(B, w, dtype=torch.bool, device=x.device); t = torch.arange(w, device=x.device)[None]
    for _ in range(2): a, n = torch.rand(B, 1, device=x.device) * w, torch.rand(B, 1, device=x.device) * 20 + 4; m |= (torch.rand(B, 1, device=x.device) < .5) & (t >= a) & (t < a + n)
    return torch.where(m[:, None, None], x.flatten(1).median(1).values[:, None, None, None], x)


class Job:
    """What the big reader meets in the package: lines under the gate of the small one, 25 % wider and with the contrast stretched (many_ocr/engine.py: SURE, soft, wider)."""
    def __init__(s, a):
        w = torch.load(CK / a.first, map_location="cpu"); s.ncls = len(w["head.weight"]); s.net = Reader(**READERS["far2"], ncls=s.ncls).to(dev); s.net.load_state_dict(w); s.net.eval(); s.n, s.d, s.w = a.bs, "d" in a.job, "w" in a.job; s.met = torch.zeros(3, device=dev)

    @torch.no_grad()
    def sure(s, x):
        with torch.autocast("cuda", torch.float16): l = s.net(x)[1]
        q, c = l.float().softmax(-1).max(-1); k = ((c > 0) | (q < .98)).float(); return (q.clamp(min=1e-6).log() * k).sum(1) / k.sum(1).clamp(min=1)

    def doubt(s, x): return s.sure(x) < -.06

    def pick(s, x):
        """which lines of the batch are studied: doubted ones first, up to three quarters; sure ones fill the rest"""
        d = s.doubt(x); r = torch.randperm(len(x), device=dev); D, S = r[d[r]], r[~d[r]]; k = min(len(D), s.n * 3 // 4); k = max(k, s.n - len(S)); s.met += torch.stack([d.sum(), torch.tensor(k, device=dev), torch.tensor(len(x), device=dev)]); return torch.cat([D[:k], S[:s.n - k]])

    def view(s, x):
        y = F.interpolate(x, size=(32, max(16, round(x.shape[3] * 1.25 / 8) * 8)), mode="bilinear", align_corners=False); lo, hi = x.amin((1, 2, 3), keepdim=True), x.amax((1, 2, 3), keepdim=True); return (y - lo) / (hi - lo).clamp(min=16 / 255) * 2 - 1


def main(a):
    from nearby import around
    torch.backends.cudnn.benchmark = False; views = int(float(a.views)); S = Store(a.src, set(filter(None, a.blindsrc.split(",")))); n = len(S.at); B = S.B[S.at]
    z = np.load(D / "train.npz"); vX, vY, vL = (torch.from_numpy(z[k][-NVAL:].astype(t)) for k, t in (("X", np.uint8), ("Y", np.int64), ("L", np.int64))); del z
    torch.manual_seed(a.seed); w0 = torch.load(CK / a.init); net = Reader(**READERS[a.arch], ncls=len(w0["head.weight"])).to(dev); miss, extra = net.load_state_dict(w0, strict=False); assert not extra and all(k.startswith(("more.", "far.")) for k in miss)
    new = [p for k, p in net.named_parameters() if k in miss]; ids = {id(p) for p in new}; ps = list(net.parameters())
    job = Job(a) if getattr(a, "job", "") else None
    opt = torch.optim.AdamW([dict(params=[p for p in ps if id(p) not in ids], mul=1.)] + ([dict(params=new, mul=4.)] if new else []), a.lr, weight_decay=.02, fused=True); sc = torch.amp.GradScaler()
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}; last = torch.full((n,), 1e9, device=dev); ep = q0 = step = seen = 0; used = 0.; f = CK / f"{a.name}.state.pt"; old = last
    print(json.dumps(dict(vars(a), params=nparams(net), lines=n, different=len(S.L))), flush=True)
    if f.exists():
        c = torch.load(f, map_location=dev); net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sc.load_state_dict(c["sc"]); ema, last, old, ep, q0, step, seen, used = (c[k] for k in ("ema", "last", "old", "ep", "q", "step", "seen", "used")); print("AGAIN from", seen, flush=True)
    t0, s0, saved, pool = time.time(), seen, time.time(), ThreadPoolExecutor(3); mark = seen // int(4e6)

    def save(q):
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), ema=ema, last=last, old=old, ep=ep, q=q, step=step, seen=seen, used=used), f.with_suffix(".tmp")); f.with_suffix(".tmp").replace(f)

    def keep(name):
        raw = {k: v.clone() for k, v in net.state_dict().items()}; net.load_state_dict({k: (v if raw[k].is_floating_point() else raw[k]) for k, v in ema.items()}); ve = validate(net, vX, vY, vL); torch.save(net.state_dict(), CK / f"{name}.pt"); net.load_state_dict(raw); return ve

    while seen < views:
        if q0 == 0: old = last.clone()                                                       # the pass is dealt from the losses it started with, so that a cut run can deal it again
        rng = np.random.default_rng([a.seed, ep]); ls = old.cpu().numpy(); wt = np.ones(n, np.float32); on = np.arange(n)
        if a.prune and ep: easy = ls < dict(late=ls.mean, seen=lambda: ls[ls < 1e8].mean(), blind=lambda: 1e8)[a.choose](); drop = easy & (rng.random(n) < a.prune); wt[easy] = 1 / (1 - a.prune); on = np.flatnonzero(~drop)
        wt = torch.from_numpy(wt).to(dev); bat = []; bs = a.bs // 2 if a.twin else a.bs * 2 if job and job.d else a.bs
        for b in np.unique(B): i = rng.permutation(on[B[on] == b]); bat += [(int(b), i[j:j + bs]) for j in range(0, len(i) - bs + 1, bs)]
        order = rng.permutation(len(bat)); get = lambda q: S.batch(bat[order[q]][0], S.at[bat[order[q]][1]]); Q = {}; tot, m_ = torch.zeros((), device=dev), 0
        for q in range(q0, len(bat)):
            for u in range(q, min(q + 6, len(bat))):
                if u not in Q: Q[u] = pool.submit(get, u)
            idx = bat[order[q]][1]; j = torch.from_numpy(idx).to(dev); i = torch.from_numpy(S.at[idx]).to(dev); x = around(Q.pop(q).result().to(dev, non_blocking=True), True)
            if a.twin: x = torch.cat([bands(augment(x)), bands(augment(x))]); i, j = i.repeat(2), j.repeat(2)
            else: x = augment(x)
            if job and job.d: k = job.pick(x); x, i, j = x[k], i[k], j[k]
            if job and job.w: x = job.view(x)
            l = S.L[i]
            for g in opt.param_groups: g["lr"] = g["mul"] * a.lr * min(1, (step + 1) / 500) * (.5 + .5 * math.cos(math.pi * min(1, seen / views))) + 1e-6
            with torch.autocast("cuda", torch.float16): lg = net(x)[1]
            lp = merge(lg.float().log_softmax(-1).transpose(0, 1), S.bl[i][None]); per = F.ctc_loss(lp, S.Y[i], torch.full_like(l, lp.shape[0]), l, reduction="none", zero_infinity=True) / l
            loss = (per * wt[j]).mean()
            if a.twin: lq = torch.cat([lp[:, bs:], lp[:, :bs]], 1).detach(); kl = (lq.exp() * (lq - lp)).sum(-1).sum(0) / l; loss = loss + a.twin * (kl * wt[j]).mean()
            last[j] = per.detach(); opt.zero_grad(set_to_none=False); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 2.); sc.step(opt); sc.update()
            step += 1; seen += len(x); tot += per.detach().mean(); m_ += 1
            if step % 4 == 0:
                m = min(.99, step / (step + 40)); s = net.state_dict(); kf = [k for k in ema if s[k].is_floating_point()]; torch._foreach_lerp_([ema[k] for k in kf], [s[k].float() for k in kf], 1 - m)
            if step % 2000 == 0: print(f"step {step} pass {ep + 1} seen {seen / 1e6:.2f} M loss {tot.item() / m_:.4f} {time.time() - t0:.0f}s {(seen - s0) / (time.time() - t0):.0f} lines/s" + (f" doubted {job.met[0] / job.met[2]:.3f} studied {job.met[1] / job.met[2] * 2:.3f}" if job and job.d else ""), flush=True)
            if seen // int(4e6) > mark: mark = seen // int(4e6); print(f"MARK {seen / 1e6:.1f} M val_ema {keep(f'{a.name}_v{mark * 4}'):.4f}", flush=True)
            if time.time() - saved > 600: save(q + 1); saved = time.time()
            if seen >= views: break
        ep += 1; q0 = 0
        if m_: print(f"PASS {ep} loss {tot.item() / m_:.4f} val_ema {keep(a.name):.4f} seen {seen / 1e6:.2f} M {time.time() - t0:.0f}s", flush=True)
        if seen < views: save(0); saved = time.time()
    keep(a.name); f.unlink(missing_ok=True); print("DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "pack": packs(sys.argv[2:])
    else:
        p = argparse.ArgumentParser(); p.add_argument("what"); p.add_argument("name"); p.add_argument("--src", required=True); p.add_argument("--blindsrc", default="coru"); p.add_argument("--views", default="28e6"); p.add_argument("--init", default="v8_long.pt")
        p.add_argument("--arch", default="far2"); p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--prune", type=float, default=.5); p.add_argument("--seed", type=int, default=10); p.add_argument("--twin", type=float, default=0.); p.add_argument("--choose", choices=("late", "seen", "blind"), default="late"); main(p.parse_args())
