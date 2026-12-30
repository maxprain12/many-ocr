"""H92: commas of real photographs for the eye (eye.py). Until now it had only seen signs printed by us. Receipts of CORU / ReceiptSense (CC BY 4.0), never CORD.
The same signs, four ways of naming them:
  agree    only signs that our jury and PP-OCRv6 small (an outside opinion, eye_real_ref.py) print alike
  outside  whatever PP-OCRv6 small prints
  receipt  the receipt names its own signs: all amounts of a photo with the same number of digits after the sign share one name, by the votes of both (80 %, 3 votes)
  self     CONTROL: what our own first reader printed, on the signs of "outside"
A quarter of every batch is real, in both classes, so that "photograph" never means "dot".
Judge: the rule of many-ocr-14 (eye + readers' odds, no constant) on the 800 CORD validation receipts.
  python tools/run.py eye_real data | fit | show"""
import json, os, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

os.environ["OCR_QUANT"] = "q8"
import cv2
import numpy as np

import sign_eye as e
from data import ROOT

P = e.P; ARMS = ("agree", "outside", "receipt", "self"); SHARE = 32          # real signs of each class, of 128


def window(x, c):
    I = np.concatenate([x, np.repeat(x[-1:], 14, 0)])
    return cv2.warpAffine(I, np.float32([[.8, 0, c - 16], [0, .8, 12.6]]), (P, P), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def match(a, b):
    """positions of a -> positions of b, commas and dots counted as equal"""
    from rapidfuzz.distance import Levenshtein as Lv
    q = lambda u: u.replace(",", "."); m = {}
    for o in Lv.opcodes(q(a), q(b)):
        if o.tag == "equal": m |= dict(zip(range(o.src_start, o.src_end), range(o.dest_start, o.dest_end)))
    return m


def near(m, s, j):
    """the sign s prints at place j, only if both digits around it are the same"""
    return s[m[j]] if all(k in m for k in (j - 1, j, j + 1)) and m[j + 1] - m[j - 1] == 2 and s[m[j]] in ".," else "?"


def digits(t, j): d = t[j + 1:]; return len(d) - len(d.lstrip("0123456789"))


def job(L):
    from bench_real import prep
    sess, _ = e.tools(); tap = e.Tap(sess("pb_10")); V, O = [], []
    for x, w, t, pp in L:
        tap.run(None, {"x": prep(x[:, :w])}); S = e.signs(tap, t[1], w)
        if not S: continue
        mp, mo = match(t[1], pp), match(t[1], t[3])
        for j, u in S: V.append(window(x[:, :w], u * w)); O.append((t[0], digits(t[1], j), t[1][j], near(mp, pp, j), near(mo, t[3], j)))
    return V, O


def names(O):
    """arm -> 1 comma, 0 dot, -1 not used"""
    n = lambda c: {",": 1, ".": 0}.get(c, -1); J, Q, S = (np.array([n(o[k]) for o in O]) for k in (2, 3, 4)); G = defaultdict(list)
    for i, o in enumerate(O): G[int(o[0]), min(int(o[1]), 4)].append(i)
    R = np.full(len(O), -1)
    for g in G.values():
        v = [x for i in g for x in (J[i], Q[i]) if x >= 0]; m = np.mean(v) if v else .5
        if len(v) >= 3 and max(m, 1 - m) >= .8: R[g] = int(m > .5)
    both = (Q >= 0) & (S >= 0)
    return dict(agree=np.where(J == Q, J, -1), outside=np.where(both, Q, -1), receipt=np.where(Q >= 0, R, -1), self=np.where(both, S, -1))


def mixed(X, Y, XR, YR, seed, steps=5000):
    """sign_eye.fit, with SHARE real signs in each half of the batch"""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); m = e.net().cuda(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); sc = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps); g = torch.Generator().manual_seed(seed); n0 = len(X)
    X = torch.from_numpy(np.concatenate([X, XR]))[:, None].cuda(); Y = np.concatenate([Y, YR]).astype(np.float32); real = np.arange(len(Y)) >= n0
    K = [torch.from_numpy(np.flatnonzero((Y == v) & (real == r))) for v in (0, 1) for r in (False, True)]; Y = torch.from_numpy(Y).cuda(); m.train()
    for _ in range(steps):
        i = torch.cat([k[torch.randint(len(k), (c,), generator=g)] for k, c in zip(K, (128 - SHARE, SHARE) * 2)]).cuda(); x = X[i].float(); n = len(i)
        A = torch.zeros(n, 2, 3, device="cuda"); u = lambda s: (torch.rand(n, device="cuda") * 2 - 1) * s; A[:, 0, 0] = 1 + u(.12); A[:, 1, 1] = 1 + u(.12); A[:, 0, 1] = u(.12); A[:, 0, 2] = u(.12); A[:, 1, 2] = u(.1)
        x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), padding_mode="border", align_corners=False); x = e.norm(x); x = x + torch.randn_like(x) * .12 * torch.rand(n, 1, 1, 1, device="cuda")
        loss = F.binary_cross_entropy_with_logits(m(x)[:, 0], Y[i]); o.zero_grad(); loss.backward(); o.step(); sc.step()
    return m.eval()


def data():
    from wild import load
    X, W, T = load(); R = json.loads((ROOT / "eye_real_ref.json").read_text(encoding="utf-8")); L = [(X[int(i)], int(W[int(i)]), T[int(i)], t) for i, t in R.items()]
    with Pool(8) as p: D = p.map(job, [L[a:a + 400] for a in range(0, len(L), 400)], chunksize=1)
    V = np.array([v for d in D for v in d[0]], np.uint8); O = np.array([o for d in D for o in d[1]], dtype=object); np.savez(ROOT / "eye_real.npz", X=V, O=O); N = names(O)
    print("signs", len(V), "photos", len({o[0] for o in O}))
    for a, y in N.items(): print(f"{a:8s} commas {(y == 1).sum()} in {len({O[i][0] for i in np.flatnonzero(y == 1)})} photos   dots {(y == 0).sum()}")
    print("jury, outside:", Counter((o[2], o[3]) for o in O).most_common()); r = np.random.default_rng(0); rows = []
    for a, y in (("jury . outside ,", (O[:, 2] == ".") & (O[:, 3] == ",")), ("jury , outside .", (O[:, 2] == ",") & (O[:, 3] == ".")), ("agree ,", N["agree"] == 1), ("agree .", N["agree"] == 0), ("receipt , not agree", (N["receipt"] == 1) & (N["agree"] != 1))):
        k = np.flatnonzero(y); print("row", len(rows), a, len(k)); k = r.choice(k, min(24, len(k)), False); q = np.full((P, 24 * P), 255, np.uint8)
        for c, i in enumerate(k): q[:, c * P:(c + 1) * P] = V[i]
        rows.append(q)
    cv2.imwrite(str(ROOT / "eye_real_sample.png"), cv2.resize(np.vstack(rows), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)); print("REALDATA")


def study():
    import torch
    z = np.load(ROOT / "eye_train.npz"); X, Y = z["X"][:, 2], z["Y"]; h = len(X) // 12; z = np.load(ROOT / "eye_real.npz", allow_pickle=True); XR, N = z["X"], names(z["O"])
    for s in range(3):
        for a in ARMS:
            k = N[a] >= 0; m = mixed(X[h:], Y[h:], XR[k], N[a][k], s); torch.save(m.state_dict(), ROOT / f"ckpt/eyer_{a}_{s}.pt")
            print(a, s, "synthetic held out AUC %.2f" % e.auc(e.score(m, X[:h]), Y[:h]), flush=True)
    print("REALFIT")


def show():
    import torch
    from cordbig import tally

    def get(w):
        X, K, G = e.load(w); d = {tuple(o[:3]): o[4] for o in np.load(ROOT / f"eye_odds_{w}.npy")}; return X[:, 2], K, G, np.array([d[tuple(k[:3])] for k in K])
    X, K, G, r = get("cord"); XS, KS, GS, rs = get("val"); y = e.truth(K, G); k = y >= 0; W = [p["words"] for p in G]; base = tally(W, [p["read"] for p in G])
    f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); al = np.arange(800)[None]; bt = np.random.default_rng(0).integers(0, 800, (4000, 800))
    sro = [i for i, p in enumerate(GS) if p["set"] == "sroie"]; up = lambda L: [[t.upper() for t in q] for q in L]; ws = up([GS[i]["words"] for i in sro]); ts = lambda L: tally(ws, up([L[i] for i in sro]))
    sb = ts([p["read"] for p in GS]); n = len(sro); sa = np.arange(n)[None]; st = np.random.default_rng(1).integers(0, n, (4000, n)); D, S = {"12": [base]}, {"12": [sb]}
    for a in ("eye", *ARMS):
        D[a], S[a] = [], []
        for s in range(3):
            m = e.net().cuda(); m.load_state_dict(torch.load(ROOT / (f"ckpt/eye_trim_{s}.pt" if a == "eye" else f"ckpt/eyer_{a}_{s}.pt"))); m.eval(); q, qs = e.score(m, X), e.score(m, XS); v = q + r
            D[a].append(tally(W, e.fixed(K, G, v, 0))); S[a].append(ts(e.fixed(KS, GS, qs + rs, 0)))
            print(f"{a:8s}{s} AUC alone {e.auc(q[k], y[k]):.2f} with odds {e.auc(v[k], y[k]):.2f}  commas right {100 * (v[y == 1] > 0).mean():.1f} dots right {100 * (v[y == 0] < 0).mean():.1f}  F1 {f1(D[a][-1], al)[0]:.2f}")
    g = lambda Z, a, i: np.mean([f1(o, i) for o in Z[a]], 0)
    for a, b in (("eye", "12"), ("agree", "12"), *((a, "eye") for a in ARMS), ("agree", "self"), ("outside", "self"), ("receipt", "self"), ("receipt", "agree")):
        print(f"{a} - {b}: CORD {g(D, a, al)[0] - g(D, b, al)[0]:+.3f}+-{(g(D, a, bt) - g(D, b, bt)).std():.3f}   SROIE {g(S, a, sa)[0] - g(S, b, sa)[0]:+.3f}+-{(g(S, a, st) - g(S, b, st)).std():.3f}")
    print("REALSHOW")


if __name__ == "__main__": {"data": data, "fit": study, "show": show}[sys.argv[1]]()
