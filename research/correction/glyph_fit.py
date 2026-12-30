"""H89: how much to trust the letters of the same receipt (glyph.py) is learned instead of fixed: a network of some 240 numbers looks at each doubtful frame
and says how strongly its memory speaks. It studies synthetic folded receipts (fold.py) only.
CONTROL: the same network, trained and used with the memory of ANOTHER receipt.   python tools/run.py glyph_fit data PAGES | fit | read | show"""
import json, os, pickle, random, sys
from multiprocessing import Pool
from pathlib import Path
os.environ["OCR_QUANT"] = "q8"
import numpy as np
from data import LMAX, ROOT, STOI
from glyph import DOUBT, facts, job, memory, soft

SEEDS = 3


def lines(V, m):
    """[(h, l, text)] and a memory -> what training needs from each line that has doubtful frames"""
    o = []
    if m is None: return o
    c, s, C, M = m
    for h, l, t in V:
        p = soft(l); d = (p.max(1) < DOUBT) & (p[:, 0] < .9)
        if not d.any() or len(t) > len(l): continue
        v = (h[d] - c) / s; v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6; q = v @ M.T; Q = np.zeros((d.sum(), l.shape[1]), np.float32); Q[:, C] = q - q.mean(1, keepdims=True); o.append((l.astype(np.float32), np.flatnonzero(d), Q, facts(p[d], q, C), t))
    return o


def pages_job(a):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import fold
    from bench import sess
    from bench_real import prep
    from cordbig import grow
    from correct import soft as conf
    from detect import Detect, cut
    from relook import SURE as CALL, wider
    lo, hi, docs, fs = a; mono = [f for f in fs if any(m in Path(f).name.lower() for m in ("consola", "cour", "lucon", "cascadia", "lucida"))]; det = Detect(sess("det2")); r1, r2 = sess("pb_10"), sess("pb_b"); A = []
    for i in range(lo, hi):
        r, n = random.Random(39 * 10 ** 6 + i), np.random.default_rng(39 * 10 ** 6 + i); im, B, N, T = fold.page(r, docs, fs, mono)
        if len(T) < 4: continue
        x, Q = fold.shoot(r, n, im, B); V1, V2 = [], []
        for b in det(x):
            if min(np.linalg.norm(b[1] - b[0]), np.linalg.norm(b[3] - b[0])) < 5: continue
            c = cut(x, grow(b, "-0.08"))
            if c is None or c.shape[0] < 6: continue
            s, v, at = fold.inside(b, Q); k = (s > .5) & (v > .5); part = (s > .08) & (v > .3) & ~((s > .93) & (v > .8)); t = None
            if k.any() and not part.any() and len(set(N[k])) == 1: j = np.flatnonzero(k); t = " ".join(T[m] for m in j[np.argsort(at[j])]); t = t if len(t) <= LMAX else None
            y = prep(c); f = lambda o: (o[0][0], o[1][0]); u = f(r1.run(None, {"x": y})); V1.append((*u, t))
            if conf(u[1])[1][2] < CALL: V2.append((*f(r2.run(None, {"x": wider(y)})), t))
        A.append((V1, V2))
    M = [[memory([(h, l) for h, l, _ in V]) for V in p] for p in A]; o = {}
    for k in (0, 1):
        for w, sh in (("own", 0), ("other", 1)): o[k, w] = [z for i, p in enumerate(A) for z in lines([v for v in p[k] if v[2]], M[(i + sh) % len(A)][k])]
    return o


class Gate:
    def __init__(s, w): s.w = w
    def __call__(s, f): a, b, c, d = s.w; return np.logaddexp(0, (np.tanh(f @ a + b) @ c + d)[:, 0])


def gates():
    G = pickle.loads((ROOT / "ckpt/glyph_gates.pkl").read_bytes()); return [("none", "own", 0., 0.)] + [(f"{w} {s}", w, Gate(G[0, w, s]), Gate(G[1, w, s])) for w in ("own", "other") for s in range(SEEDS)]


if __name__ == "__main__":
    how = sys.argv[1]
    if how == "data":
        from data import corpus, fonts
        n = int(sys.argv[2]); docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]
        with Pool(8) as p: R = p.map(pages_job, [(i, min(n, i + 20), docs, fs) for i in range(0, n, 20)], chunksize=1)
        o = {k: [z for a in R for z in a[k]] for k in R[0]}; (ROOT / "glyph_data.pkl").write_bytes(pickle.dumps(o)); print({k: len(v) for k, v in o.items()}); print("GFDATA")
    elif how == "fit":
        import torch
        import torch.nn.functional as F
        D = pickle.loads((ROOT / "glyph_data.pkl").read_bytes()); G = {}
        for (k, w), Z in D.items():
            h = len(Z) // 10

            def batch(I):
                T = max(len(Z[i][0]) for i in I); L = torch.zeros(len(I), T, Z[0][0].shape[1]); L[:, :, 0] = 20.; at, Q, f, Y, n = [], [], [], [], []
                for b, i in enumerate(I): l, d, q, x, t = Z[i]; L[b, :len(l)] = torch.from_numpy(l); at += [(b, j) for j in d]; Q.append(q); f.append(x); Y += [STOI[c] for c in t]; n.append(len(t))
                a = torch.tensor(np.array(at)); return L.cuda(), a.cuda(), torch.from_numpy(np.concatenate(Q)).cuda(), torch.from_numpy(np.concatenate(f)).cuda(), torch.tensor(Y), torch.tensor(n), torch.tensor([len(Z[i][0]) for i in I])

            def loss(m, B, on=True):
                L, a, Q, f, Y, n, T = B
                if on: L = L.index_put((a[:, 0], a[:, 1]), F.softplus(m(f)) * Q, accumulate=True)
                return F.ctc_loss(L.log_softmax(-1).transpose(0, 1), Y.cuda(), T.cuda(), n.cuda(), reduction="sum", zero_infinity=True) / n.sum()
            H = [batch(range(i, min(h, i + 256))) for i in range(0, h, 256)]
            for s in range(SEEDS):
                torch.manual_seed(s); g = np.random.default_rng(s); m = torch.nn.Sequential(torch.nn.Linear(8, 24), torch.nn.Tanh(), torch.nn.Linear(24, 1)).cuda(); torch.nn.init.constant_(m[2].bias, -2.); o = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=.01)
                for ep in range(12):
                    I = h + g.permutation(len(Z) - h)
                    for i in range(0, len(I), 256): l = loss(m, batch(I[i:i + 256])); o.zero_grad(); l.backward(); o.step()
                with torch.no_grad(): a, b = (float(np.mean([loss(m, B, on).item() for B in H])) for on in (True, False)); v = F.softplus(m(torch.cat([B[3] for B in H]))).cpu().numpy()
                G[k, w, s] = tuple(x.detach().cpu().numpy() for x in (m[0].weight.T, m[0].bias, m[2].weight.T, m[2].bias)); print(f"reader {k + 1} {w} {s}: held out synthetic loss per letter {b:.4f} -> {a:.4f}   strength 10/50/90 {np.quantile(v, [.1, .5, .9]).round(2)}", flush=True)
        (ROOT / "ckpt/glyph_gates.pkl").write_bytes(pickle.dumps(G)); print("GFFIT")
    elif how == "read":
        for w, n in (("val", 160), ("big", 800)):
            with Pool(8) as p: R = [x for r in p.map(job, [(w, i, gates) for i in range(0, n, 20)], chunksize=1) for x in r]
            assert len(R) == n; (ROOT / f"results_glyphfit_{w}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
        print("GFREAD")
    else:
        from cordbig import tally
        f = lambda v, i: 200 * v[i, 0].sum(-1) / (v[i, 1].sum(-1) + v[i, 2].sum(-1)); al = slice(None)
        for w, k in (("big", "cord"), ("val", "sroie")):
            P = [p for p in json.loads((ROOT / f"results_glyphfit_{w}.json").read_text(encoding="utf-8")) if p["set"] == k]; u = str.upper if k == "sroie" else str; V = {n: tally([[u(x) for x in p["words"]] for p in P], [[u(x) for x in p["read"][n]] for p in P]) for n in P[0]["read"]}
            b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); g = lambda w, i: np.mean([f(V[f"{w} {s}"], i) for s in range(SEEDS)], 0); n = lambda i: f(V["none"], i)
            print(k, "none %.2f" % n(al), {x: round(float(f(V[x], al) - n(al)), 3) for x in V})
            for t, x in (("DECIDES own - other", lambda i: g("own", i) - g("other", i)), ("ADOPT   own - none", lambda i: g("own", i) - n(i)), ("        other - none", lambda i: g("other", i) - n(i))): print(f"  {t} {x(al):+.3f}+-{x(b).std():.3f}")
        print("GFSHOW")
