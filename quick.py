"""H129, queue v49: a reader of your own in a minute. Queue v48 (few.py) showed that some fifty real receipts teach a country, but each of those readers went once more through
740,000 lines (six minutes of GPU and gigabytes of data). Here we start from the finished reader (fr) and study almost nothing but the fifty receipts.

  python quick.py pool                    data/rehearse.npz: 4,000 lines of each old source, the only old data that is needed
  python quick.py train SEED              the arms below, for one draw of fifty receipts
  python quick.py prep                    half (weights), export, whole numbers and packs of the fast mode, all with the big reader gx_b
  python quick.py leak                    v48 and v49 again, only on validation pieces whose text is not among the fifty receipts studied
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
"""
import json, math, sys, time

import numpy as np

from data import D
from few import B, FIT

SEEDS, OLD = (10, 11, 12, 13), ("train", "rcpt", "real_train32", "comma", "pbox", "gface", "wild")
ARMS = {"qr": ("turk", True, 400), "qc": ("sroie", True, 400), "qo": ("turk", False, 400), "qa": ("turk", True, 100), "qz": ("turk", True, 1600)}


def draw(s, n=50): return np.concatenate([np.arange(b * B, b * B + B) for b in np.random.default_rng(s).permutation(FIT // B)[:n]])      # the same receipts as few.py


def take(name, i): z = np.load(D / f"{name}.npz"); return [z[q][i] for q in "XWYL"]


class Source:
    """Batches of one width bucket, buckets drawn by how many lines they hold."""
    def __init__(s, v, rng):
        import torch
        from train2 import pack
        s.X, s.r = v[0], rng; s.B = pack(v[0], v[1])[2]; s.Y, s.L = (torch.from_numpy(q.astype(np.int64)).cuda() for q in v[2:]); s.by = {b: np.flatnonzero(s.B == b) for b in np.unique(s.B)}

    def __call__(s, k=64):
        import torch
        b = s.B[s.r.integers(len(s.B))]; i = s.r.choice(s.by[b], k); j = torch.from_numpy(i).cuda(); return torch.from_numpy(s.X[i, :, :b]).cuda(), s.Y[j], s.L[j]


def fit(name, init, new, old, steps, seed, lr=5e-4):
    import torch, torch.nn.functional as F
    from model import load_reader
    from nearby import around
    from train import augment
    from train2 import CK
    torch.manual_seed(seed); torch.backends.cudnn.benchmark = False; net = load_reader(CK / f"{init}.pt", "far2").cuda()                          # eval mode on purpose: the running statistics stay as they were
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}; kf = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02, fused=True); sc = torch.amp.GradScaler(init_scale=1024.); t0 = time.time(); tot = []
    for q in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (q + 1) / (steps * .1)) * (.5 + .5 * math.cos(math.pi * q / steps)) + 1e-6
        opt.zero_grad(set_to_none=True); src = [new] + ([old] if old else [])
        for f in src:
            x, y, l = f()
            with torch.autocast("cuda", torch.float16): lg = net(augment(around(x, True)))[1]
            lp = lg.float().log_softmax(-1).transpose(0, 1); loss = (F.ctc_loss(lp, y, torch.full_like(l, len(lp)), l, reduction="none", zero_infinity=True) / l).mean(); sc.scale(loss / len(src)).backward()
            if f is new: tot.append(loss.detach())
        sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); sc.step(opt); sc.update()
        if q % 4 == 3: m = min(.99, q / (q + 40)); w = net.state_dict(); torch._foreach_lerp_([ema[k] for k in kf], [w[k].float() for k in kf], 1 - m)
    w = net.state_dict(); torch.save({k: ema[k].to(v.dtype) if k in kf else v for k, v in w.items()}, CK / f"{name}.pt"); e = torch.stack(tot); k = max(1, steps // 10)
    print(name, "from", init, "steps", steps, f"loss on the new lines {e[:k].mean():.4f} -> {e[-k:].mean():.4f}, {time.time() - t0:.0f} s", flush=True)


def leak():
    from pathlib import Path
    from data import CHARS
    R = Path(__file__).resolve().parent; T = [t for _, t in json.load(open(R / "turk_val.json", encoding="utf-8"))]; n = len(T); g = np.arange(n) // 20; k = g.max() + 1; b = np.random.default_rng(0).integers(0, k, (4000, k))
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
    elif what == "leak": leak()
    elif what == "show": import turk; turk.show(["results_quick_val.json", "results_turk_val.json", "results_turk_ref_val.json"], sys.argv[2:])      # with TURKSET=turk_val.json
    else:
        import shutil, subprocess
        from bench import OUT
        from bench_real import export
        from int8 import make
        from v36_prep import folder
        import torch
        from train2 import CK
        for s in SEEDS:
            u, v = (torch.load(CK / f"{n}.pt", map_location="cpu") for n in (f"fr_{10 + s % 2}", f"qo_{s}")); torch.save({k: torch.lerp(x.float(), v[k].float(), .5).to(x.dtype) if x.is_floating_point() else x for k, x in u.items()}, CK / f"qh_{s}.pt")
            for a in (*ARMS, "qh"): n = f"{a}_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
        print("QUICKPREP")


if __name__ == "__main__": main()
