"""H129, queue v49: a reader of your own in a minute. Queue v48 (few.py) showed that some fifty real receipts teach a country, but each of those readers went once more through
740,000 lines (six minutes of GPU and gigabytes of data). Here we start from the finished reader (fr) and study almost nothing but the fifty receipts.

  python tools/run.py quick pool                    data/rehearse.npz: 4,000 lines of each old source, the only old data that is needed
  python tools/run.py quick train SEED              the arms below, for one draw of fifty receipts
  python tools/run.py quick prep                    half (weights), export, whole numbers and packs of the fast mode, all with the big reader gx_b
  python tools/run.py quick leak                    v48 and v49 again, only on validation pieces whose text is not among the fifty receipts studied
Reading and tables: turk.py read / show with TURKSET=turk_val.json, wildread.py, blend.py.

Arms, same number of steps, 64 lines of the new source (and 64 old ones, where there is rehearsal) per step:
  qr = fifty receipts + rehearsal of old lines        qc = THE CONTROL: as many SROIE lines (already known) + the same rehearsal
  qo = fifty receipts and nothing else                qh = the weights half way between fr and qo: no old data needed at all, no extra training
  qa, qz = qr with 100 and 1,600 steps instead of 400: only the shape of the curve, never chosen from here
Four draws of fifty receipts (seeds 10 to 13; 10 and 11 are the ones of few50). Seeds 10 and 12 start from fr_10, 11 and 13 from fr_11.

Written before looking (29-12):
DECIDES: qr - qc, all lines of the Turkish validation, 3 standard errors.
WORTH IT: qr - fr there reaches 80 % of what the long way won (few50 - fr = +10.15, so +8.1), and qr is not more than 2 standard errors below fr on WildReceipt nor on CORD 800.
qo and qh say what forgetting costs. No version comes out of this queue. The validation was already read once, in v48; nothing here was tuned on it.

H131, queue v50 (written 29-12 after reading v49, before looking at v50). v49: qr learns the country (+11.3 over fr) but loses 0.68+-0.20 on WildReceipt, and the control loses the same:
the short study itself forgets, not the receipts. Two remedies, both with the rehearsal and 400 steps, same draws:
  ql = qr with a third of the learning rate        qk = qr, and on the old lines the student must also agree, frame by frame, with the reader it was before (half of that loss)
DECIDES, for each: arm - qr on WildReceipt ("found"), 3 standard errors (two arms, one look).
WORTH IT: not more than 2 standard errors below fr on WildReceipt and CORD 800, and still +8.1 over fr on the Turkish validation. No version comes out of this queue either.

H132, queue v51 (written 29-12 after reading v50, before looking at v51). v50: ql passes everything (WildReceipt +0.46+-0.11 over qr, -0.22+-0.21 against fr; +10.75 in Turkish). But it was
the better of two arms on draws already used. So: four NEW draws of fifty receipts (seeds 14 to 17), and two new questions. Can a country be a PATCH of 36,000 numbers out of 1,133,000, and can it be learnt
WITHOUT a graphics card? All arms: rehearsal, 400 steps, same draws.
  ql = as in v50, all the weights
  qp = the patch: only the scales and shifts of the normalisations, the biases and the last layer move; every filter stays. Learning rate 2e-3, fixed here, not tuned
  qe = THE CONTROL of the patch: only the last layer moves, same learning rate. Is it just the letters being weighed again?
  qs = ql on ONE processor core instead of the graphics card, whole precision; the first draw is timed alone in the machine
CONFIRMS ql: +8.1 over fr on the Turkish validation, and not more than 2 standard errors below fr on WildReceipt nor on CORD 800, on the new draws alone.
DECIDES the patch: qp - qe on the Turkish validation, 3 standard errors. WORTH IT: the same three conditions as ql.
DECIDES one core: qs - ql not below -1.0 on the Turkish validation, counting 2 standard errors. The minutes are reported whatever they say. No version comes out of this queue.
The Turkish validation, WildReceipt and CORD 800 are the same pictures as in v48 to v50: new draws of receipts to study, not new receipts to read.
"""
import json, math, sys, time

import numpy as np

from data import D
from few import B, FIT

SEEDS, OLD = (10, 11, 12, 13), ("train", "rcpt", "real_train32", "comma", "pbox", "gface", "wild")
ARMS = {"qr": ("turk", True, 400), "qc": ("sroie", True, 400), "qo": ("turk", False, 400), "qa": ("turk", True, 100), "qz": ("turk", True, 1600)}
CURE = {"ql": dict(lr=5e-4 / 3), "qk": dict(keep=.5)}
NEW, PATCH = (14, 15, 16, 17), {"ql": dict(lr=5e-4 / 3), "qp": dict(lr=2e-3, only="patch"), "qe": dict(lr=2e-3, only="head")}                # H132


def draw(s, n=50): return np.concatenate([np.arange(b * B, b * B + B) for b in np.random.default_rng(s).permutation(FIT // B)[:n]])      # the same receipts as few.py


def take(name, i): z = np.load(D / f"{name}.npz"); return [z[q][i] for q in "XWYL"]


class Source:
    """Batches of one width bucket, buckets drawn by how many lines they hold."""
    def __init__(s, v, rng, dev="cuda"):
        import torch
        from train2 import pack
        s.X, s.r, s.dev = v[0], rng, dev; s.B = pack(v[0], v[1])[2]; s.Y, s.L = (torch.from_numpy(q.astype(np.int64)).to(dev) for q in v[2:]); s.by = {b: np.flatnonzero(s.B == b) for b in np.unique(s.B)}

    def __call__(s, k=64):
        import torch
        b = s.B[s.r.integers(len(s.B))]; i = s.r.choice(s.by[b], k); j = torch.from_numpy(i).to(s.dev); return torch.from_numpy(s.X[i, :, :b]).to(s.dev), s.Y[j], s.L[j]


def fit(name, init, new, old, steps, seed, lr=5e-4, keep=0., only="", dev="cuda"):
    import torch, torch.nn.functional as F
    from model import load_reader
    from nearby import around
    from train import augment
    from train2 import CK
    torch.manual_seed(seed); torch.backends.cudnn.benchmark = False; net = load_reader(CK / f"{init}.pt", "far2").to(dev); cuda = dev == "cuda"                          # eval mode on purpose: the running statistics stay as they were
    was = load_reader(CK / f"{init}.pt", "far2").cuda() if keep else None
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}; kf = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    if only:                                                                                                                                   # H132: what may move
        for k, p in net.named_parameters(): p.requires_grad_(k.startswith("head.") or (only == "patch" and p.dim() == 1))
    P = [p for p in net.parameters() if p.requires_grad]; size = sum(p.numel() for p in P)
    opt = torch.optim.AdamW(P, lr, weight_decay=0. if only else 0.02, fused=cuda); sc = torch.amp.GradScaler(init_scale=1024., enabled=cuda); t0 = time.time(); tot = []
    for q in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (q + 1) / (steps * .1)) * (.5 + .5 * math.cos(math.pi * q / steps)) + 1e-6
        opt.zero_grad(set_to_none=True); src = [new] + ([old] if old else [])
        for f in src:
            x, y, l = f()
            v = augment(around(x, True))
            with torch.autocast("cuda", torch.float16, enabled=cuda): lg = net(v)[1]
            lp = lg.float().log_softmax(-1).transpose(0, 1); loss = (F.ctc_loss(lp, y, torch.full_like(l, len(lp)), l, reduction="none", zero_infinity=True) / l).mean()
            if keep and f is old:
                with torch.no_grad(), torch.autocast("cuda", torch.float16): t = was(v)[1]
                t = t.float().log_softmax(-1); loss = (1 - keep) * loss + keep * ((t.exp() * (t - lp.transpose(0, 1))).sum(-1).sum(1) / l).mean()
            sc.scale(loss / len(src)).backward()
            if f is new: tot.append(loss.detach())
        sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P, 2.); sc.step(opt); sc.update()
        if q % 4 == 3: m = min(.99, q / (q + 40)); w = net.state_dict(); torch._foreach_lerp_([ema[k] for k in kf], [w[k].float() for k in kf], 1 - m)
    w = net.state_dict(); torch.save({k: ema[k].to(v.dtype) if k in kf else v for k, v in w.items()}, CK / f"{name}.pt"); e = torch.stack(tot); k = max(1, steps // 10)
    print(name, "from", init, "steps", steps, f"loss on the new lines {e[:k].mean():.4f} -> {e[-k:].mean():.4f}, {time.time() - t0:.0f} s, {size} numbers may move", flush=True)


def leak():
    from pathlib import Path
    from data import CHARS
    R = Path(__file__).resolve().parents[2]; T = [t for _, t in json.load(open(R / "turk_val.json", encoding="utf-8"))]; n = len(T); g = np.arange(n) // 20; k = g.max() + 1; b = np.random.default_rng(0).integers(0, k, (4000, k))
    Q = {}; [Q.update(json.load(open(R / f, encoding="utf-8"))) for f in ("results_turk_val.json", "results_quick_val.json", "results_turk_ref_val.json") if (R / f).exists()]; Y, L = (np.load(D / "turk.npz")[q] for q in "YL"); X = {}
    for s in SEEDS: S = {"".join(CHARS[c - 1] for c in Y[i, :L[i]]) for i in draw(s)}; X[s] = np.array([t not in S for t in T])
    print("pieces whose text is not among the fifty receipts:", {s: int(v.sum()) for s, v in X.items()}, "of", n)
    base = lambda s: f"fr_{10 + s % 2}"
    for a in ("few50", "qr", "qo", "qh", "qc", "PP-OCRv6-small"):
        s_ = [s for s in SEEDS if f"{a}_{s}" in Q or a in Q]; num = np.zeros((2, k)); den = np.zeros(k)
        for s in s_:
            for j, m in enumerate((Q.get(f"{a}_{s}", Q.get(a)), Q[base(s)])): num[j] += np.bincount(g, np.array([x.strip() == t for x, t in zip(m, T)]) * X[s], k)
            den += np.bincount(g, X[s], k)
        if s_: d = num[0] - num[1]; print(f"{a:16s} {100 * num[0].sum() / den.sum():.2f}   fr {100 * num[1].sum() / den.sum():.2f}   {100 * d.sum() / den.sum():+.2f}+-{(100 * d[b].sum(1) / den[b].sum(1)).std():.2f}   draws {len(s_)}")
    print("LEAKSHOW")


def main():
    what = sys.argv[1]
    if what == "pool":
        P = []
        for j, q in enumerate(OLD):
            n = len(np.load(D / f"{q}.npz")["L"]) - (8000 if q == "train" else 0); P.append(take(q, np.sort(np.random.default_rng(j).choice(n, 4000, replace=False)))); print(q, n, flush=True)
        np.savez(D / "rehearse.npz", **{q: np.concatenate([p[i] for p in P]) for i, q in enumerate("XWYL")}); print("POOLDONE")
    elif what == "train":
        s = int(sys.argv[2]); N = {"turk": take("turk", draw(s)), "sroie": take("real_train32", np.random.default_rng(s).choice(len(np.load(D / "real_train32.npz")["L"]), 50 * B, replace=False))}; O = take("rehearse", slice(None))
        for a, (src, old, steps) in ARMS.items(): fit(f"{a}_{s}", f"fr_{10 + s % 2}", Source(N[src], np.random.default_rng(s)), Source(O, np.random.default_rng(s + 100)) if old else None, steps, s)
        print("QUICKDONE")
    elif what == "cure":
        for s in SEEDS:
            for a, k in CURE.items(): fit(f"{a}_{s}", f"fr_{10 + s % 2}", Source(take("turk", draw(s)), np.random.default_rng(s)), Source(take("rehearse", slice(None)), np.random.default_rng(s + 100)), 400, s, **k)
        print("CUREDONE")
    elif what == "patch":
        for s in NEW:
            for a, k in PATCH.items(): fit(f"{a}_{s}", f"fr_{10 + s % 2}", Source(take("turk", draw(s)), np.random.default_rng(s)), Source(take("rehearse", slice(None)), np.random.default_rng(s + 100)), 400, s, **k)
        print("PATCHDONE")
    elif what == "core":
        import torch
        torch.set_num_threads(1); s = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
        fit(f"qs_{s}" if n == 400 else "qs_smoke", f"fr_{10 + s % 2}", Source(take("turk", draw(s)), np.random.default_rng(s), "cpu"), Source(take("rehearse", slice(None)), np.random.default_rng(s + 100), "cpu"), n, s, lr=5e-4 / 3, dev="cpu"); print("COREDONE")
    elif what == "rest":                                                                                                                       # the other three on one core each, and the patch on the card
        import subprocess
        J = [subprocess.Popen([sys.executable, "-W", "ignore", "-u", "research/readers/quick.py", *a], stdout=open(f"v51_{a[0]}{a[-1] if len(a) > 1 else ''}.log", "w")) for a in [("patch",)] + [("core", str(s)) for s in NEW[1:]]]
        print("RESTDONE", [j.wait() for j in J])
    elif what == "leak": leak()
    elif what == "show": import turk; turk.show([f for f in ("results_quick_val.json", "results_cure_val.json", "results_patch_val.json") if (turk.ROOT / f).exists()] + ["results_turk_val.json", "results_turk_ref_val.json"], sys.argv[2:])      # with TURKSET=turk_val.json
    else:
        import shutil, subprocess
        from bench import OUT
        from bench_real import export
        from int8 import make
        from v36_prep import folder
        import torch
        from train2 import CK
        new = what != "prep"; arms = {"prep": (*ARMS, "qh"), "prepcure": tuple(CURE), "preppatch": (*PATCH, "qs")}[what]
        for s in (NEW if what == "preppatch" else SEEDS):
            if not new: u, v = (torch.load(CK / f"{n}.pt", map_location="cpu") for n in (f"fr_{10 + s % 2}", f"qo_{s}")); torch.save({k: torch.lerp(x.float(), v[k].float(), .5).to(x.dtype) if x.is_floating_point() else x for k, x in u.items()}, CK / f"qh_{s}.pt")
            for a in arms: n = f"{a}_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
        print("QUICKPREP")


if __name__ == "__main__": main()
