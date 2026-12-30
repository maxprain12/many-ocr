"""One corrector that knows how to read a line alone AND inside its receipt, and a dial between both (H32, H33).
  python tools/run.py mixdoc data                                        slots of 40,000 general lines (H32), of the general validation, and CORD by height (H31)
  python tools/run.py mixdoc train NAME diffusion|plain --units mix|line [--seed S] [--steps N]        then scores VALIDATION
  python tools/run.py mixdoc eval  NAME diffusion|plain --units doc|line                               scores a corrector of docnet.py on the same sets
  python tools/run.py mixdoc compare
H32  many-ocr-08 fixed receipts and broke general lines: its corrector had only ever seen receipts. Now general lines are in the training mix.
H33  context guidance, as in guided image diffusion: letters = line + g x (receipt - line), in log-probabilities, from the SAME weights.
     g = 0 ignores the rest of the receipt, g = 1 is the plain receipt reading. If g > 0 does not beat g = 0, the receipt is not helping."""
import argparse, copy, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import CHARS, D, NCLS, ROOT
from docnet import RES, DocNet, Set, dev, hide, hits
from model import MASK, nparams

VAL = ("synth_val", "val_gen", "val_sroie", "val_cord", "val_cord_y"); GS = (0, .5, 1, 1.5)


def data():
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    from real import R, crop, rows
    from slots import build
    from train import NVAL, augment
    z = np.load(D / "train.npz"); X, W, Y, L = (z[k] for k in "XWYL"); n = len(W)
    for name, ix, seed in (("val_gen", np.arange(n - NVAL, n), 1), ("gen", np.arange(40000), 77)):
        g = torch.Generator("cuda").manual_seed(seed); A = augment(torch.from_numpy(X[ix]).cuda(), g).cpu() if name == "val_gen" else torch.cat([augment(torch.from_numpy(X[k]).cuda(), g).cpu() for k in np.array_split(ix, 8)])
        build([(5 * 10 ** 8 + int(i), A[j:j + 1, :, :, :min(384, (int(W[i]) + 23) // 8 * 8)], "".join(CHARS[c - 1] for c in Y[i, :L[i]]).strip(), True) for j, i in enumerate(ix)], name, False, False)
    P = []                                                                                    # the same lines as real.cord(), with their place on the page
    for i, r in enumerate(rows("cord/validation.parquet")):
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
        for l in json.loads(r["ground_truth"])["valid_line"]:
            by = {}
            for w in l["words"]: by.setdefault(w["row_id"], []).append(w)
            for ws in by.values():
                ws.sort(key=lambda w: w["quad"]["x1"]); q = [w["quad"] for w in ws]
                if any(abs(a["y1"] - a["y2"]) > .25 * abs(a["y4"] - a["y1"]) for a in q): continue
                xs = [a[k] for a in q for k in ("x1", "x2", "x3", "x4")]; ys = [a[k] for a in q for k in ("y1", "y2", "y3", "y4")]
                if crop(im, min(xs), min(ys), max(xs), max(ys)) is not None and " ".join(w["text"] for w in ws).strip(): P.append((i, min(xs), min(ys), max(ys)))
    s = torch.load(D / f"slots{os.environ.get('SLOT_TAG', '')}_val_cord.pt", weights_only=False); assert len(P) == len(s["text"]), (len(P), len(s["text"]))
    order, by = [], {}
    for j, p in enumerate(P): by.setdefault(p[0], []).append(j)
    for js in by.values():
        js.sort(key=lambda j: P[j][2] + P[j][3]); row = [js[0]]; out = []
        for j in js[1:]:                                                                      # one printed row: centres closer than half a line
            a = P[row[-1]]
            if (P[j][2] + P[j][3] - a[2] - a[3]) / 2 < .5 * (a[3] - a[2]): row.append(j)
            else: out += sorted(row, key=lambda j: P[j][1]); row = [j]
        order += out + sorted(row, key=lambda j: P[j][1])
    L = s["line"].numpy(); st = np.searchsorted(L, np.arange(len(P))); en = np.searchsorted(L, np.arange(len(P)), "right"); ix = np.concatenate([np.arange(st[j], en[j]) for j in order])
    ln, last, c = np.zeros(len(ix), int), None, 0; q = 0
    for j in order: c = 0 if P[j][0] != last else c + 1; last = P[j][0]; ln[q:q + en[j] - st[j]] = c; q += en[j] - st[j]
    n = len(s["y"]); s = {k: v[torch.from_numpy(ix)] if torch.is_tensor(v) and len(v) == n and k not in ("feat", "prob") else v for k, v in s.items()}; s["ln"] = torch.from_numpy(ln)
    torch.save(s, D / f"slots{os.environ.get('SLOT_TAG', '')}_val_cord_y.pt"); print("CORD by height:", 100 * np.mean(np.array(order) != np.arange(len(P))), "% of the lines change place"); print("DATADONE")


def views(names):
    """The same slots as whole receipts and as single lines; the features are shared."""
    A = Set(names, "doc"); B = copy.copy(A); k = A.v["line"]; e = ((k[1:] != k[:-1]).nonzero()[:, 0] + 1).cpu().numpy(); s, e = np.r_[0, e], np.r_[e, len(k)]
    B.u = np.stack([s, e, 0 * s], 1); B.v = dict(A.v, ln=A.v["ln"] * 0); return {"doc": A, "line": B}


@torch.no_grad()
def decode(net, V, mode, K, g):
    A = V["doc"]; st = torch.where(A.v["d"], MASK, A.v["w"]); left = A.v["d"].clone(); pos = left.long().cumsum(0) - 1; n = int(left.sum())
    for t in range(K):
        mix = torch.zeros(n, NCLS, device=dev)
        for k, c in (("line", 1 - g), ("doc", g)):
            if not c: continue
            S = V[k]
            for u in S.batches(budget=40000):
                b = S.get(u); T = torch.arange(b["d"].shape[1], device=dev); ix = torch.where(b["pad"], torch.from_numpy(u[:, 0]).to(dev)[:, None] + T, 0)
                if not b["d"].any(): continue
                with torch.autocast("cuda", torch.float16): lg = net(b, st[ix], torch.zeros_like(b["d"]))
                mix[pos[ix[b["d"]]]] += c * lg[b["d"]].float().log_softmax(-1)
        i = left.nonzero()[:, 0]; p, w = mix[pos[i]].softmax(-1).max(-1)
        if t < K - 1:                                                                         # the surest letters of each line are uncovered first
            o = p.argsort(descending=True, stable=True); o = o[A.v["line"][i[o]].argsort(stable=True)]; _, inv, cnt = A.v["line"][i[o]].unique_consecutive(return_inverse=True, return_counts=True)
            rank = torch.arange(len(o), device=dev) - (cnt.cumsum(0) - cnt)[inv]; o = o[rank < (cnt[inv] / (K - t)).ceil()]; i, w = i[o], w[o]
        st[i] = w; left[i] = False
        if not left.any(): break
    return st


def score(net, name, mode, units):
    net.eval(); r = {}
    for v in VAL:
        V = views([v]); fold = v == "val_sroie"; k, base, _ = hits(V["doc"], V["doc"].v["w"], fold); r[f"{v}/vote"], r[f"{v}/rec"] = base, V["doc"].rec[k]; m = f"  {v:10s} vote {100 * base.mean():.2f}"
        for g in GS if units == "mix" else (0,) if units == "line" else (1,):
            for K in (1, 8) if mode == "diffusion" else (1,): h = hits(V["doc"], decode(net, V, mode, K, g), fold)[1]; r[f"{v}/g{g} K{K}"] = h; m += f" | g{g} K{K} {100 * h.mean():.2f}"
        print(m, flush=True)
    RES.mkdir(parents=True, exist_ok=True); np.savez(RES / f"mix_{name}.npz", **r); net.train()


def train(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); V = views(["synth", "sroie", "sroie_photo", "gen"]); S = V["doc"]; net = DocNet(S.feat.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02, fused=True); sc = torch.amp.GradScaler(); t0 = time.time(); tot = torch.zeros(2, device=dev)
    print(json.dumps(dict(vars(a), params=nparams(net), slots=len(S.v["y"]))), flush=True)
    def forever(S):
        while True: yield from S.batches(rng, a.budget)
    it = {k: forever(v) for k, v in V.items()}
    for step in range(a.steps):
        k = "doc" if a.units == "mix" and step % 2 else "line"; u = next(it[k])
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, (step + 1) / 200) * (.5 + .5 * math.cos(math.pi * step / a.steps)) + 1e-6
        b = V[k].get(u); s, m, bl = hide(b, a.mode)
        if k == "doc": b["ln"] = b["ln"] + torch.randint(0, 40, (len(u), 1), device=dev) * (torch.rand(len(u), 1, device=dev) < .5)
        with torch.autocast("cuda", torch.float16): lg = net(b, s, bl)
        ce = F.cross_entropy(lg.transpose(1, 2), b["y"].clamp(0, NCLS - 1), reduction="none"); l1 = (ce * m).sum() / m.sum().clamp(min=1); l2 = (ce * bl).sum() / bl.sum().clamp(min=1)
        opt.zero_grad(); sc.scale(l1 + .1 * l2).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); tot += torch.stack([l1.detach(), torch.ones((), device=dev)])
        if (step + 1) % 500 == 0: print(f"step {step + 1} {time.time() - t0:.0f}s doubtful {(tot[0] / tot[1]).item():.4f}", flush=True); tot *= 0
    torch.save(net.state_dict(), ROOT / f"ckpt/{a.name}.pt"); del V, S, it; torch.cuda.empty_cache(); score(net, a.name, a.mode, a.units); print("DONE", flush=True)


def compare():
    R = {}
    for f in sorted(RES.glob("mix_*.npz")):
        if "smoke" not in f.stem: z = np.load(f); R.setdefault(f.stem[4:].rsplit("_s", 1)[0], []).append({k: z[k] for k in z.files})
    any_ = next(iter(R.values()))[0]
    def row(lab, x, y):
        o = []
        for v in VAL:
            get = lambda q: any_[f"{v}/vote"] if q == "vote" else np.mean([z[f"{v}/{q[1]}"] for z in R[q[0]]], 0)
            a, b = get(x), get(y); d = 100 * (a - b); c = np.unique(any_[f"{v}/rec"], return_inverse=True)[1]; se = np.sqrt((np.bincount(c, d - d.mean()) ** 2).sum()) / len(d); o.append(f"{v} {100 * a.mean():.2f} ({d.mean():+.2f}+-{se:.2f})")
        print(f"{lab:46s} " + "  ".join(o))
    keys = lambda f: sorted({k.split("/")[1] for k in R[f][0]} - {"rec", "vote"}); print({f: len(z) for f, z in R.items()})
    for f in sorted(R):
        for k in keys(f): row(f"{f} {k} vs vote", (f, k), "vote")
    print("-- general lines in the training mix (H32)"); [row(f"{a} {k} vs {b}", (a, k), (b, k)) for a, b, ks in (("ml_diff", "rd_diffline", ("g0 K1", "g0 K8")), ("ml_plain", "rd_plainline", ("g0 K1",))) for k in ks]
    print("-- does the receipt help? same weights, dial g (H33)"); [row(f"{f} {k} vs g0", (f, k), (f, "g0 " + k.split()[1])) for f in ("mx_diff", "mx_plain") for k in keys(f) if k[:3] != "g0 "]
    print("-- diffusion against its control"); [row(f"{a} {k} vs {b}", (a, k), (b, k.split()[0] + " K1")) for a, b in (("mx_diff", "mx_plain"), ("ml_diff", "ml_plain")) for k in keys(a)]
    print("-- two ways of training against one"); [row(f"mx_{m} g0 {k} vs ml_{m}", (f"mx_{m}", f"g0 {k}"), (f"ml_{m}", f"g0 {k}")) for m, k in (("diff", "K1"), ("diff", "K8"), ("plain", "K1"))]
    print("-- CORD by height against annotation order (H31)")
    for f, k in [(f, k) for f in sorted(R) for k in keys(f) if k[:3] != "g0 "]:
        o = lambda v: np.array([x for x in np.mean([z[f"{v}/{k}"] for z in R[f]], 0)]); d = 100 * (o("val_cord_y") - o("val_cord")); c = np.unique(any_["val_cord/rec"], return_inverse=True)[1]; print(f"{f} {k} {d.mean():+.2f}+-{np.sqrt((np.bincount(c, d - d.mean()) ** 2).sum()) / len(d):.2f}")
    print("COMPAREDONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("names", nargs="*"); p.add_argument("--units", default="line"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=3000); p.add_argument("--budget", type=int, default=26000); a = p.parse_args()
    if a.cmd == "data": data()
    elif a.cmd == "compare": compare()
    else:
        a.name, a.mode = a.names; assert a.mode in ("diffusion", "plain")
        if a.cmd == "train": train(a)
        else: w = torch.load(ROOT / f"ckpt/{a.name}.pt"); net = DocNet(w["f.1.weight"].shape[1]).to(dev); net.load_state_dict(w); score(net, a.name, a.mode, a.units); print("DONE")
