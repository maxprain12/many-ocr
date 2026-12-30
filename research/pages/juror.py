"""H65: a corrector that sees the four readings of the jury at once, letter by letter, with diffusion and without it.
  python tools/run.py juror read big|val|sroie|synth      data/jury_*.json: what every member read, with a probability per letter (8 processes, no times here)
  python tools/run.py juror train NAME diffusion|plain [--seed S] [--steps N]
  python tools/run.py juror show NAME...                  800 CORD validation receipts and the validation pages; seeds NAME_s0, NAME_s1... are averaged
The readings are aligned on the text the jury already chose. Only the slots where they clash may change. Same net, data and steps for both modes:
diffusion covers the clashing slots and uncovers the surest first; plain decides all of them in one pass, without seeing the others."""
import argparse, json, math, sys, time
from multiprocessing import Pool

import numpy as np
from rapidfuzz.distance import Levenshtein as Lv

from cordbig import ROOT, grow, tally
from data import CHARS, D, NCLS, STOI
from team import MARGINS, f1, settle

MEM = {"A": ("pb_10", "pb_b", "pb_diff_s0", 0), "E": ("pf_10", "pf_b", "pf_diff_s0", 1), "B": ("pb_11", "pb_b", "pb_diff_s0", 0), "F": ("pf_11", "pf_b", "pf_diff_s0", 1), "C": ("pf_12", "pf_b2", "pf_diff_s0", 1)}
MASK, SHOTS, NSYN, CUT = NCLS, 10, 60000, -.2


# ---------------------------------------------------------------- reading
def members(names):
    from bench import sess
    from bench import text
    from correct import Correct, pool, soft
    from relook import SURE, wider
    from slots import NL, line
    from team import Once
    S = {}

    def get(n, once=False):
        if n not in S: S[n] = Once(sess(n)) if once else sess(n)
        return S[n]

    def mk(small, big, net):
        s1, s2, c = get(small), get(big, True), get(net); df = c.get_inputs()[3].shape[2]

        def read(x):
            """-> text, certainty of the line, probability of each letter, text and certainty of the small reader alone.   Same steps as Correct (one pass)."""
            h1, l1 = s1.run(None, {"x": x}); h1 = h1[0]; p1, f = soft(l1[0]); g = None; conf = f[2]; first = text(f[0]).strip()
            if f[2] < SURE: h2, l2 = s2.run(None, {"x": wider(x)}); h2 = h2[0]; p2, g = soft(l2[0]); conf = max(f[2], g[2])
            Z = line(f, g); w = [q[2] for q in Z]; Dq = [i for i, q in enumerate(Z) if q[3]]; pr = [1.] * len(w)
            if Dq:
                T = len(Z) + 1; d1 = h1.shape[1]; abw = np.full((1, T, 3), NL, np.int64); abw[0, :-1] = [q[:3] for q in Z]; d = np.zeros((1, T), np.int64); d[0, Dq] = 1
                F, P, R = np.zeros((1, T, df), np.float32), np.zeros((1, T, NCLS), np.float32), np.zeros((1, T, NCLS), np.float32)
                for i in Dq:
                    F[0, i, :d1], v = pool(h1, p1, *Z[i][4])
                    if g is not None: F[0, i, d1:], u = pool(h2, p2, *Z[i][5]); v = (v + u) / 2
                    P[0, i] = v; r = np.log(np.maximum(v, 1e-4)); r[w[i]] = r.max() + .5; R[0, i] = r
                z = abw[0, :, 2].copy(); z[Dq] = MASK; y = c.run(None, {"state": z[None], "abw": abw, "d": d, "feat": F, "prob": P, "prior": R})[0][0, Dq]
                q = np.exp(y - y.max(-1, keepdims=True)); q = 1 / q.sum(-1)
                for i, a, b in zip(Dq, y.argmax(-1), q): w[i] = int(a); pr[i] = float(b)
            k = [(CHARS[a - 1], b) for a, b in zip(w, pr) if 0 < a < NCLS]
            while k and k[0][0] == " ": k.pop(0)
            while k and k[-1][0] == " ": k.pop()
            return "".join(a for a, _ in k), round(float(conf), 4), [round(b, 3) for _, b in k], first, round(float(f[2]), 4)
        return read
    return [(mk(*MEM[n][:3]), MEM[n][3]) for n in names]


def rough(g, r, n):
    """A second round of wear, so that lines the readers have already seen are hard again."""
    import cv2
    if r.random() < .6: g = cv2.GaussianBlur(g, (0, 0), r.uniform(.4, 1.3))
    if r.random() < .5: z = r.uniform(.5, .9); h, w = g.shape; g = cv2.resize(cv2.resize(g, (max(8, int(w * z)), max(8, int(h * z))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if r.random() < .5: g = np.clip(g + n.normal(0, r.uniform(2, 14), g.shape), 0, 255).astype(np.uint8)
    return g


def job(a):
    import random
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from bench_real import prep
    from detect import Detect, cut, sroie_pages
    from page_eval import grey
    what, lo, hi = a; big = what in ("big", "val"); R = members("AEBFC" if big else "AEBF"); out = []

    def read(X):
        o = [R[0][0](X[0]), R[1][0](X[1])]
        return o + [r(X[m]) for r, m in R[2:]] if big or o[0][0] != o[1][0] else None
    if what == "synth":
        z = np.load(D / "rdocs.npz"); Y, L, W = z["Y"], z["L"], z["W"]; ix = np.random.default_rng(4).permutation(len(L))[:NSYN][lo:hi]; X = z["X"][np.sort(ix)]; r, n = random.Random(lo), np.random.default_rng(lo)
        for i, x in zip(np.sort(ix), X):
            x = x[:, :max(8, int(W[i]))]; z = r.uniform(.28, .6); x = cv2.resize(cv2.resize(x, (max(8, int(x.shape[1] * z)), int(32 * z)), interpolation=cv2.INTER_AREA), (x.shape[1], 32), interpolation=cv2.INTER_LINEAR); x = rough(x, r, n); x = 255 - ((255 - x.astype(float)) * r.uniform(.3, 1)); x = x.astype(np.uint8)
            y = cv2.resize(np.pad(x, ((0, 3), (0, 0)), "edge")[1:], (x.shape[1], 32), interpolation=cv2.INTER_LINEAR); o = read((prep(x), prep(y)))
            if o: out.append(dict(t="".join(CHARS[c - 1] for c in Y[i, :L[i]]), r=o))
        return out, hi - lo
    d = Detect(sess("det2"))
    if big:
        if what == "big":
            import cordbig
            P = ((im, w, "cord") for im, w, _ in cordbig.chunk(lo))
        else:
            from pages import pages
            P = [(im, y["words"], k) for k, im, y in pages("val")[lo:hi]]
        for im, w, k in P:
            g = grey(im); o = []
            for b in d(g):
                X = [cut(g, grow(b, m)) for m in MARGINS]
                if any(x is None or x.shape[0] < 6 for x in X): continue
                o.append(read([prep(x) for x in X]))
            out.append(dict(set=k, words=w, read=o))
        return out, 0
    import pyarrow.parquet as pq
    from pboxes import bend, partner
    T, i, cnt = [], -1, 0
    for b in pq.ParquetFile(D / "real/sroie/train.parquet").iter_batches(16, columns=["words"]):
        for w in b.to_pylist():
            i += 1
            if lo <= i < hi: T.append(w["words"])
    for k, ((im, Q), t) in enumerate(zip(sroie_pages(lo, hi), T)):
        for s in range(SHOTS):
            z = 500000 + (lo + k) * 100 + s; r, n = random.Random(z), np.random.default_rng(z); g, q = bend(r, n, im, Q); g = rough(g, r, n) if s % 2 else g; B = d(g)
            for v, y in zip(q, t):
                b = partner(v, B); y = y.strip()
                if b is None or not y or any(c not in STOI for c in y): continue
                X = [cut(g, grow(b, m)) for m in MARGINS]
                if any(x is None or x.shape[0] < 6 for x in X): continue
                cnt += 1; o = read([prep(x) for x in X])
                if not o: continue
                al = [c for c in o[0][0] if c.isalpha()]                     # SROIE labels are all capitals: the rule of real32.py
                if any(c.isalpha() for c in y) and not (al and np.mean([c.isupper() for c in al]) >= .8):
                    y = next((m[0] for m in o if m[0].upper() == y.upper()), None)
                if y: out.append(dict(t=y, r=o))
    return out, cnt


# ---------------------------------------------------------------- slots
def slots(L):
    """The four readings [(text, certainty, letter probabilities)] in columns.  -> letters [n, 4], evidence [n, 4], winner [n], line certainty [4], (spots, room)"""
    w, _ = settle([(m[0], m[1]) for m in L]); n = len(w); at = [[None] * n for _ in L]; ins = [[[] for _ in range(n + 1)] for _ in L]
    for j, (t, q, p, *_) in enumerate(L):
        for o in Lv.opcodes(w, t):
            a, b = o.src_end - o.src_start, o.dest_end - o.dest_start
            for k in range(b):
                v = (STOI[t[o.dest_start + k]], p[o.dest_start + k])
                if o.tag in ("equal", "replace") and k < a: at[j][o.src_start + k] = v
                else: ins[j][o.src_end].append(v)
    room = [max(len(ins[j][i]) for j in range(len(L))) for i in range(n + 1)]; C, E, W = [], [], []; no = (0, 1.)
    for i in range(n + 1):
        for k in range(room[i]): v = [ins[j][i][k] if k < len(ins[j][i]) else no for j in range(len(L))]; C.append([a for a, _ in v]); E.append([b for _, b in v]); W.append(0)
        if i < n: v = [at[j][i] or no for j in range(len(L))]; C.append([a for a, _ in v]); E.append([b for _, b in v]); W.append(STOI[w[i]])
    return C, E, W, [max(m[1], -3) for m in L], (w, room)


def target(t, w, room):
    y = []; at = [0] * len(w); ins = [[] for _ in range(len(w) + 1)]
    for o in Lv.opcodes(w, t):
        for k in range(o.dest_end - o.dest_start):
            c = STOI[t[o.dest_start + k]]
            if o.tag in ("equal", "replace") and k < o.src_end - o.src_start: at[o.src_start + k] = c
            else: ins[o.src_end].append(c)
    for i in range(len(w) + 1):
        y += (ins[i] + [0] * room[i])[:room[i]]
        if i < len(w): y.append(at[i])
    return y


def pack(R, T=None):
    import torch
    M = 64; n = len(R); c = np.zeros((n, M, 4), np.int64); e = np.zeros((n, M, 4), np.float32); w = np.zeros((n, M), np.int64); q = np.zeros((n, 4), np.float32); y = np.full((n, M), -1, np.int64); pad = np.zeros((n, M), bool)
    for i, L in enumerate(R):
        C, E, W, Q, sp = slots(L); k = min(M, len(W)); q[i] = Q
        if not k: continue
        c[i, :k], e[i, :k], w[i, :k], pad[i, :k] = C[:k], E[:k], W[:k], True
        if T is not None: y[i, :k] = target(T[i], *sp)[:k]
    b = dict(c=c, e=e, w=w, q=q, y=y, pad=pad, d=pad & (c != c[..., :1]).any(-1)); return {k: torch.from_numpy(v) for k, v in b.items()}


# ---------------------------------------------------------------- the net
def build(d=128, n=3):
    import torch, torch.nn as nn
    from docnet import Block

    class Juror(nn.Module):
        def __init__(s):
            super().__init__(); s.st = nn.Embedding(NCLS + 1, d); s.c = nn.ModuleList([nn.Embedding(NCLS, d) for _ in range(4)]); s.col, s.kind = nn.Embedding(64, d), nn.Embedding(3, d); s.e = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
            s.b = nn.ModuleList([Block(d) for _ in range(n)]); s.n, s.head = nn.LayerNorm(d), nn.Linear(d, NCLS); nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
            for m in (s.st, *s.c, s.col, s.kind): nn.init.normal_(m.weight, std=.3)

        def forward(s, b, state, blind):
            ev = (b["pad"] & ~blind)[..., None]; x = s.st(state) + s.col.weight[:state.shape[1]] + s.kind(torch.where(blind, 2, b["d"].long()))
            x = x + (sum(m(b["c"][..., j]) for j, m in enumerate(s.c)) + s.e(torch.cat([b["e"], b["q"][:, None].expand(-1, state.shape[1], -1)], -1))) * ev
            for m in s.b: x = m(x, b["pad"])
            v = torch.zeros(*state.shape, NCLS, device=x.device).scatter_add_(2, b["c"], b["e"] * (3 * b["q"][:, None]).exp()); v = (v / v.sum(-1, keepdim=True).clamp(min=1e-6)).clamp(min=1e-3).log()
            return s.head(s.n(x)).float() + v * ev
    return Juror()


def train(a):
    import torch, torch.nn as nn, torch.nn.functional as F
    from model import nparams
    dev = "cuda"; torch.manual_seed(a.seed); P = [json.loads((D / f"jury_{k}.json").read_text(encoding="utf-8")) for k in ("sroie", "synth")]; B = [pack([p["r"] for p in q], [p["t"] for p in q]) for q in P]
    B = {k: torch.cat([b[k] for b in B]).to(dev) for k in B[0]}; n = len(B["w"]); d = B["d"] & (B["y"] >= 0); net = build().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); t0 = time.time(); tot = 0.
    print(json.dumps(dict(vars(a), params=nparams(net), sroie=len(P[0]), synth=len(P[1]), clashing=int(d.sum()), winner_right=round(100 * (B["w"][d] == B["y"][d]).float().mean().item(), 2), possible=round(100 * (B["c"][d] == B["y"][d][:, None]).any(-1).float().mean().item(), 2))), flush=True)
    r = lambda *s: torch.rand(*s, device=dev)
    for step in range(1, a.steps + 1):
        for g in opt.param_groups: g["lr"] = 1e-3 * min(1, step / 200) * (.5 + .5 * math.cos(math.pi * step / a.steps)) + 1e-6
        i = torch.randint(0, n, (512,), device=dev); b = {k: v[i] for k, v in B.items()}; m = int(b["pad"].sum(1).max()); b = {k: v[:, :m] if k != "q" else v for k, v in b.items()}; N = len(i)
        if step % 2: o = [2, 3, 0, 1] if r(1) < .0 else [2, 1, 0, 3] if r(1) < .5 else [0, 3, 2, 1]; b["c"], b["e"], b["q"] = b["c"][..., o], b["e"][..., o], b["q"][:, o]          # A and B, E and F are interchangeable
        known = b["y"] >= 0; show = torch.zeros_like(b["d"]) if a.mode == "plain" else r(N, m) < torch.where(r(N, 1) < .3, 0., r(N, 1)); show = show & b["d"] & known
        blind = ~b["d"] & b["pad"] & known & (r(N, m) < .06); told = torch.where(r(N, m) < .05, b["w"], b["y"]); s = torch.where(show, told, torch.where(b["d"] | blind, MASK, b["w"]))
        ce = F.cross_entropy(net(b, s, blind).transpose(1, 2), b["y"].clamp(min=0), reduction="none"); u = b["d"] & ~show & known; l = (ce * u).sum() / u.sum().clamp(min=1); l2 = (ce * blind).sum() / blind.sum().clamp(min=1)
        opt.zero_grad(); (l + .1 * l2).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); tot += l.detach()
        if step % 1000 == 0: print(f"step {step} {time.time() - t0:.0f}s clashing {float(tot) / 1000:.4f}", flush=True); tot = 0.
    torch.save(net.state_dict(), ROOT / f"ckpt/{a.name}.pt"); print("DONE", flush=True)


def decode(net, R, K, only=True):
    """K passes over the clashing slots, the surest first. only: a slot may take nothing that no reading proposed.  -> texts"""
    import torch
    b = {k: v.cuda() for k, v in pack(R).items()}; out = []
    with torch.no_grad():
        for z in range(0, len(R), 1024):
            v = {k: x[z:z + 1024] for k, x in b.items()}; left = v["d"].clone(); s = torch.where(left, MASK, v["w"]); no = torch.zeros_like(left)
            for t in range(K):
                y = net(v, s, no)
                if only: y = y.masked_fill(torch.ones_like(y, dtype=torch.bool).scatter_(2, v["c"], False), -1e9)
                p, w = y.softmax(-1).max(-1); q = p.masked_fill(~left, -1); k = (left.sum(1, keepdim=True) / (K - t)).ceil().long().clamp(min=1); pick = left & (q >= q.sort(1, descending=True)[0].gather(1, k - 1)); s = torch.where(pick, w, s); left = left & ~pick
            out.append(s.cpu().numpy())
    return ["".join(CHARS[c - 1] for c in r if 0 < c < NCLS).strip() if len(slots(L)[2]) <= 64 else slots(L)[4][0] for r, L in zip(np.concatenate(out), R)]


def columns(R):
    """No net: every clashing slot goes to the letter with most evidence, each reading weighted by its certainty."""
    o = []
    for L in R:
        C, E, W, Q, _ = slots(L); t = []
        for c, e, w in zip(C, E, W):
            if len(set(c)) > 1:
                v = {}
                for a, b, q in zip(c, e, Q): v[a] = v.get(a, 0) + b * math.exp(3 * q)
                w = max(v, key=v.get)
            t.append(w)
        o.append("".join(CHARS[c - 1] for c in t if c).strip())
    return o


def show(names):
    import torch
    P = {k: json.loads((D / f"jury_{k}.json").read_text(encoding="utf-8")) for k in ("big", "val")}; P = {"CORD 800": P["big"], "SROIE 60": [p for p in P["val"] if p["set"] == "sroie"], "CORD 100": [p for p in P["val"] if p["set"] == "cord"]}
    nets = {n: [] for n in names}
    for n in names:
        for f in sorted((ROOT / "ckpt").glob(f"{n}_s?.pt")): m = build(); m.load_state_dict(torch.load(f)); nets[n].append(m.cuda().eval())
    for S, Q in P.items():
        u = (lambda s: s.upper()) if "SROIE" in S else (lambda s: s); L = [m[:4] for p in Q for m in p["read"]]; own = [i for i, p in enumerate(Q) for _ in p["read"]]; J = [settle([(a[0], a[1]) for a in (m if m[0][0] != m[1][0] else m[:2])]) for m in L]; go = [i for i, m in enumerate(L) if m[0][0] != m[1][0]]; H = [L[i] for i in go]; W = [[u(w) for w in p["words"]] for p in Q]

        def score(T):
            t = [j[0] for j in J]
            for i, v in zip(go, T): t[i] = v
            o = [[] for _ in Q]
            for i, v, j in zip(own, t, J):
                if j[1] > CUT: o[i].append(u(v))
            return tally(W, o)
        V = {"jury (many-ocr-10)": [score([J[i][0] for i in go])], "columns, no net": [score(columns(H))]}
        for n, M in nets.items():
            for K in ((1, 4) if "diff" in n else (1,)):
                for only in (True, False): V[f"{n} {K}{'' if only else ' free'}"] = [score(decode(m, H, K, only)) for m in M]
        ix = np.random.default_rng(0).integers(0, len(Q), (3000, len(Q))); F = lambda v, i: np.mean([f1(x, i) for x in v], 0); base = V["jury (many-ocr-10)"]; print(f"{S}: {len(go)} contested lines of {len(L)}")
        for k, v in V.items(): print(f"   {k:28s} F1 {F(v, slice(None)):.2f}  minus jury {F(v, slice(None)) - F(base, slice(None)):+.2f}+-{(F(v, ix) - F(base, ix)).std():.2f}   seeds {' '.join('%.2f' % f1(x, slice(None)) for x in v)}")
        d, p = (next((n for n in names if q in n), None) for q in ("diff", "plain"))
        if d and p:
            for a, b in ((f"{d} 4", f"{p} 1"), (f"{d} 1", f"{p} 1"), (f"{d} 4", f"{d} 1"), (f"{d} 4 free", f"{p} 1 free"), (f"{p} 1", "columns, no net")): print(f"   {a} - {b}: {F(V[a], slice(None)) - F(V[b], slice(None)):+.2f}+-{(F(V[a], ix) - F(V[b], ix)).std():.2f}")
    print("SHOWDONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("names", nargs="*"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=6000); a = p.parse_args()
    if a.cmd == "read":
        w = a.names[0]; n, st = {"big": (800, 20), "val": (160, 20), "sroie": (566, 6), "synth": (NSYN, 1500)}[w]; t = time.time()
        with Pool(8) as q: R = q.map(job, [(w, i, min(n, i + st)) for i in range(0, n, st)], chunksize=1)
        O = [o for r in R for o in r[0]]; (D / f"jury_{w}.json").write_text(json.dumps(O, ensure_ascii=False), encoding="utf-8"); print("READDONE", w, len(O), "of", sum(r[1] for r in R), f"{time.time() - t:.0f}s")
    elif a.cmd == "train": a.name, a.mode = a.names; train(a)
    else: show(a.names)
