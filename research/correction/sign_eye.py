"""H87 + H13: is the tail of a comma lost when a line is squeezed to 32 px? A very small network looks again at every separator printed between two digits.
Three views of the SAME sign, same network, same recipe:
  native   the pixels of the photograph, down to the foot of the line
  px32     the same window after squeezing the line to 32 px like the reader does (control of resolution)
  trim     px32 without the foot of the line: what the reader really sees (control of the cut)
  python tools/run.py sign_eye train PAGES     eye_train.npz: synthetic folded receipts (fold.py) with thermal signs (thermal.py), cut by our detector, signs found by our reader
  python tools/run.py sign_eye cord | val      eye_cord.npz (800 validation receipts), eye_val.npz (the 160 validation pages); texts of many-ocr-12
  python tools/run.py sign_eye fit             ckpt/eye_VIEW_SEED.pt
  python tools/run.py sign_eye show            who tells a comma from a dot, and the F1 of the pages once the eye corrects them
  python tools/run.py sign_eye probe           DIAGNOSIS ONLY, never a model we use: networks fitted on half of the CORD validation signs, scored on the other receipts
The eye itself never studies CORD."""
import json, os, random, sys
from multiprocessing import Pool
from pathlib import Path

os.environ["OCR_QUANT"] = "q8"
import cv2
import numpy as np

from data import CHARS, NCLS, ROOT

VIEWS, P = ("native", "px32", "trim"), 40


class Tap:
    """A session that keeps its last answer: where each letter was seen."""
    def __init__(s, r): s.r = r
    def run(s, o, d): s.w = d["x"].shape[3]; s.v = s.r.run(o, d); return s.v


def signs(tap, t, wide):
    """[(index in t, position 0..1 along the line)] of the separators between two digits. wide = pixels the line takes in the reader's input."""
    from rapidfuzz.distance import Levenshtein as Lv
    a = tap.v[1][0].argmax(-1); st = tap.w / len(a); k = 0; S, X = [], []
    while k < len(a):
        e = k
        while e < len(a) and a[e] == a[k]: e += 1
        if 0 < a[k] < NCLS: S.append(CHARS[a[k] - 1]); X.append((k + e) / 2 * st)
        k = e
    n = len(S); at = {}
    for o in Lv.opcodes("".join(S), t):
        if o.tag in ("equal", "replace"):
            for i, j in zip(range(o.src_start, o.src_end), range(o.dest_start, o.dest_end)): at[j] = X[i]
    out = []
    for j in range(1, len(t) - 1):
        if t[j] in ".," and t[j - 1].isdigit() and t[j + 1].isdigit():
            x = at.get(j, (at[j - 1] + at[j + 1]) / 2 if j - 1 in at and j + 1 in at else None)
            if x is not None and x < wide: out.append((j, x / wide))
    return out


def views(g, b, xs):
    """(len(xs), 3, P, P) windows around the signs of box b, and the height in pixels of the line in the photograph."""
    from PIL import Image
    from cordbig import grow
    from detect import cut
    F = cut(g, grow(b, "-0.08:0.25"))
    if F is None: return None, 0
    h = F.shape[0] / 1.17; line = .84 * h; z = 32 / line; R = np.asarray(Image.fromarray(F).resize((max(8, round(F.shape[1] * z)), max(8, round(F.shape[0] * z))), Image.BILINEAR))
    T = R.copy(); foot = min(32, T.shape[0]); T[foot:] = T[foot - 1]; o = []
    for x in xs:
        v = []
        for I in (F, R, T):
            s = I.shape[0] / 1.17 * .84 / P; J = I                                       # source pixels per pixel of the window
            if s > 1.3: J = cv2.GaussianBlur(I, (0, 0), .4 * s)
            M = np.float32([[s, 0, x * I.shape[1] - s * P / 2], [0, s, I.shape[0] - s * P]]); v.append(cv2.warpAffine(J, M, (P, P), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        o.append(v)
    return np.array(o, np.uint8).reshape(-1, 3, P, P), line


def tools():
    import torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from detect import Detect
    return sess, Detect(sess("det2"))


def width(x): return round(x.shape[1] * 32 / x.shape[0])


def thermal_ink(r):
    """fold.py prints with the typeface's own signs; from here on, half of the sheets use the short tails of thermal.py."""
    from PIL import ImageDraw
    import thermal; from types import SimpleNamespace
    real = ImageDraw.Draw; Thermal = thermal.Thermal; thermal.ImageDraw = SimpleNamespace(Draw=real); seed = r.random(); short = r.random() < .75; F = {}

    class Pen:
        def __init__(s, im): s.im, s.d = im, real(im)
        def __getattr__(s, k): return getattr(s.d, k)
        def text(s, xy, t, font=None, fill=0):
            if not short or not any(c in ".," for c in t): return s.d.text(xy, t, font=font, fill=fill)
            k = (font.path, font.size)
            if k not in F: F[k] = Thermal(random.Random(seed), font.path, font.size, True)
            x, y = xy; i = 0
            for j, c in enumerate(t + "\0"):
                if c in ".,\0":
                    if j > i: s.d.text((x + font.getlength(t[:i]), y), t[i:j], font=font, fill=fill)
                    if c != "\0": F[k].paint(s.im, x + font.getlength(t[:j]), y, c)
                    i = j + 1
    return real, Pen


def train_job(a):
    from PIL import ImageDraw
    import fold, receipts
    from cordbig import grow
    from detect import cut
    from bench_real import prep
    from rapidfuzz.distance import Levenshtein as Lv
    sess, det = tools(); r1 = Tap(sess("pb_10")); lo, hi, docs, fs = a; mono = [f for f in fs if any(m in Path(f).name.lower() for m in ("consola", "cour", "lucon", "cascadia", "lucida"))]; V, Y, H = [], [], []
    amount = receipts.amount
    from bench import text
    for i in range(lo, hi):
        r, n = random.Random(19 * 10 ** 6 + i), np.random.default_rng(19 * 10 ** 6 + i); dice = random.Random(29 * 10 ** 6 + i); swap = dice.random() < .4
        receipts.amount = (lambda q: amount(q).translate(str.maketrans(",.", ".,"))) if swap else amount        # as many dots as commas
        real, Pen = thermal_ink(dice); ImageDraw.Draw = Pen
        try: im, B, N, T = fold.page(r, docs, fs, mono)
        finally: ImageDraw.Draw = real; receipts.amount = amount
        if len(T) < 4: continue
        x, Q = fold.shoot(r, n, im, B)
        for b in det(x):
            if min(np.linalg.norm(b[1] - b[0]), np.linalg.norm(b[3] - b[0])) < 5: continue
            s, v, at = fold.inside(b, Q); k = (s > .5) & (v > .5)
            if not k.any() or len(set(N[k])) != 1: continue
            j = np.flatnonzero(k); t = " ".join(T[m] for m in j[np.argsort(at[j])]); c = cut(x, grow(b, "-0.08"))
            if c is None or c.shape[0] < 6: continue
            r1.run(None, {"x": prep(c)}); p = text(r1.v[1][0].argmax(-1)); q = lambda u: u.replace(",", ".")
            if Lv.normalized_distance(q(p), q(t)) > .3: continue
            S = signs(r1, p, width(c)); m = {}
            for o in Lv.opcodes(q(p), q(t)):
                if o.tag == "equal": m |= dict(zip(range(o.src_start, o.src_end), range(o.dest_start, o.dest_end)))
            S = [(m[j], u) for j, u in S if j in m]
            if not S: continue
            w, h = views(x, b, [u for _, u in S])
            if w is not None: V.append(w); Y += [t[j] == "," for j, _ in S]; H += [h] * len(S)
    return (np.concatenate(V) if V else np.zeros((0, 3, P, P), np.uint8)), Y, H


def read_job(a):
    from bench_real import prep
    from correct import Correct
    from cordbig import chunk, grow
    from detect import cut
    from page_eval import grey
    what, lo = a; sess, det = tools(); tap = Tap(sess("pb_10")); R = Correct(tap, sess("pb_b"), sess("pb_diff_s0"), 1); V, K, G = [], [], []
    if what == "cord": pages = [(im, w, "cord") for im, w, _ in chunk(lo)]
    else:
        from pages import pages as load
        pages = [(im, y["words"], k) for k, im, y in load("val")[lo:lo + 20]]
    for i, (im, w, k) in enumerate(pages, lo):
        g = grey(im); L = []
        for b in det(g):
            c = cut(g, grow(b, "-0.08"))
            if c is None or c.shape[0] < 6: continue
            t = R(prep(c))
            if R.conf <= -.2: continue
            S = signs(tap, t, width(c)); v, h = views(g, b, [u for _, u in S]) if S else (None, 0)
            if v is not None: V.append(v); K += [(i, len(L), j, h) for j, _ in S]
            L.append(t)
        G.append(dict(set=k, words=w, read=L))
    return (np.concatenate(V) if V else np.zeros((0, 3, P, P), np.uint8)), K, G


def net():
    import torch.nn as nn
    c = lambda a, b, s=1: nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())
    return nn.Sequential(c(1, 16), c(16, 24, 2), c(24, 32), c(32, 48, 2), c(48, 64), c(64, 64, 2), nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Dropout(.2), nn.Linear(64 * 9, 1))


def norm(x):
    x = x.float(); lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True); return (x - lo) / (hi - lo).clamp(min=8) * 2 - 1


def fit(X, Y, seed, steps):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); m = net().cuda(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); sc = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps); g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(X)[:, None].cuda(); Y = torch.from_numpy(np.asarray(Y, np.float32)).cuda(); a, b = (torch.nonzero(Y == v)[:, 0].cpu() for v in (0, 1)); m.train()
    for _ in range(steps):
        i = torch.cat([k[torch.randint(len(k), (128,), generator=g)] for k in (a, b)]).cuda(); x = X[i].float(); n = len(i)
        A = torch.zeros(n, 2, 3, device="cuda"); u = lambda s: (torch.rand(n, device="cuda") * 2 - 1) * s; A[:, 0, 0] = 1 + u(.12); A[:, 1, 1] = 1 + u(.12); A[:, 0, 1] = u(.12); A[:, 0, 2] = u(.12); A[:, 1, 2] = u(.1)
        x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), padding_mode="border", align_corners=False); x = norm(x); x = x + torch.randn_like(x) * .12 * torch.rand(n, 1, 1, 1, device="cuda")
        loss = F.binary_cross_entropy_with_logits(m(x)[:, 0], Y[i]); o.zero_grad(); loss.backward(); o.step(); sc.step()
    return m.eval()


def score(m, X):
    import torch
    with torch.no_grad(): return torch.cat([m(norm(torch.from_numpy(X[i:i + 2048])[:, None].cuda()))[:, 0] for i in range(0, len(X), 2048)]).cpu().numpy() if len(X) else np.zeros(0)


def auc(s, y):
    y = np.asarray(y, bool); _, k, c = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(c) - (c - 1) / 2)[k]; n = y.sum(); return 100 * (r[y].sum() - n * (n + 1) / 2) / max(1, n * (~y).sum())


def load(what):
    z = np.load(ROOT / f"eye_{what}.npz"); return z["X"], z["K"], json.loads((ROOT / f"eye_{what}.json").read_text(encoding="utf-8"))


def truth(K, G, lo=0):
    """1 comma, 0 dot, -1 the label does not say: words whose letters are right, when the receipt writes that amount in one way only."""
    from collections import Counter
    q = lambda u: u.replace(",", "."); o = []; W = [{} for _ in G]
    for d, p in zip(W, G):
        for w in p["words"]: d.setdefault(q(w), set()).add(w)
    for i, l, j, _ in K:
        t = G[int(i)]["read"][int(l)]; j = int(j); a = t.rfind(" ", 0, j) + 1; e = t.find(" ", j); w = t[a:e if e > 0 else len(t)]; c = W[int(i)].get(q(w), ())
        o.append(-1 if len(c) != 1 else int(next(iter(c))[j - a] == ","))
    return np.array(o)


def fixed(K, G, s, tau, pool=False):
    """The texts once the eye has spoken: a sign changes only if it is surer than tau. pool: signs before exactly three digits share one opinion per receipt."""
    L = [list(p["read"]) for p in G]; s = np.array(s, float)
    if pool:
        three = np.array([len(t := G[int(i)]["read"][int(l)][int(j) + 1:]) - len(t.lstrip("0123456789")) == 3 for i, l, j, _ in K]) if len(K) else np.zeros(0, bool)
        for i in np.unique(K[three, 0]): k = three & (K[:, 0] == i); s[k] = s[k].mean()
    for (i, l, j, _), v in zip(K, s):
        if abs(v) > tau: t = L[int(i)][int(l)]; L[int(i)][int(l)] = t[:int(j)] + ("," if v > 0 else ".") + t[int(j) + 1:]
    return L


if __name__ == "__main__":
    how = sys.argv[1]
    if how == "train":
        from data import corpus, fonts
        n = int(sys.argv[2]); docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]
        with Pool(8) as p: R = p.map(train_job, [(i, min(n, i + 25), docs, fs) for i in range(0, n, 25)], chunksize=1)
        X = np.concatenate([a[0] for a in R]); Y = np.array([y for a in R for y in a[1]]); H = np.array([h for a in R for h in a[2]]); np.savez(ROOT / "eye_train.npz", X=X, Y=Y, H=H)
        k = np.random.default_rng(0).permutation(len(X))[:60]; k = k[np.argsort(Y[k])]; cv2.imwrite(str(ROOT / "eye_sample.png"), np.vstack([np.hstack([X[i, v] for i in k[a:a + 20]]) for a in (0, 20, 40) for v in range(3)]))
        print("signs", len(X), "commas", int(Y.sum()), "line height 10/50/90", np.quantile(H, [.1, .5, .9]).round(1)); print("EYETRAIN")
    elif how in ("cord", "val"):
        with Pool(8) as p: R = p.map(read_job, [(how, i) for i in range(0, 800 if how == "cord" else 160, 20)], chunksize=1)
        X = np.concatenate([a[0] for a in R]); K = np.array([k for a in R for k in a[1]], float).reshape(-1, 4); G = [g for a in R for g in a[2]]
        np.savez(ROOT / f"eye_{how}.npz", X=X, K=K); (ROOT / f"eye_{how}.json").write_text(json.dumps(G, ensure_ascii=False), encoding="utf-8"); y = truth(K, G); print("pages", len(G), "signs", len(X), "known", int((y >= 0).sum()), "commas", int((y == 1).sum()), "dots", int((y == 0).sum()), "line height 10/50/90", np.quantile(K[:, 3], [.1, .5, .9]).round(1)); print("EYEREAD")
    elif how == "fit":
        import torch
        z = np.load(ROOT / "eye_train.npz"); X, Y = z["X"], z["Y"]; h = len(X) // 12
        for v, name in enumerate(VIEWS):
            for s in range(3): m = fit(X[h:, v], Y[h:], s, 5000); torch.save(m.state_dict(), ROOT / f"ckpt/eye_{name}_{s}.pt"); print(name, s, "synthetic held out AUC %.2f" % auc(score(m, X[:h, v]), Y[:h]), flush=True)
        print("params", sum(p.numel() for p in m.parameters())); print("EYEFIT")
    elif how == "probe":
        X, K, G = load("cord"); y = truth(K, G); k = np.flatnonzero(y >= 0); d = K[k, 0].astype(int); old = np.array([G[int(i)]["read"][int(l)][int(j)] == "," for i, l, j, _ in K[k]]); fold = np.random.default_rng(1).integers(0, 5, 800)[d]; S = {}
        for v, name in enumerate(VIEWS):
            S[name] = np.zeros((3, len(k)))
            for f in range(5):
                for s in range(3): S[name][s, fold == f] = score(fit(X[k[fold != f], v], y[k[fold != f]], s, 1500), X[k[fold == f], v])
        b = [np.random.default_rng(i).integers(0, 800, 800) for i in range(300)]; by = [np.flatnonzero(d == i) for i in range(800)]; J = [np.concatenate([by[i] for i in q]) for q in b]; m = lambda n, j: np.mean([auc(t[j], y[k][j]) for t in S[n]])
        for n in VIEWS: print(f"PROBE {n:7s} AUC {m(n, np.arange(len(k))):.2f}")
        for a, c in (("native", "px32"), ("px32", "trim")): print(f"PROBE {a} - {c}: {m(a, np.arange(len(k))) - m(c, np.arange(len(k))):+.2f}+-{np.std([m(a, j) - m(c, j) for j in J]):.2f}")
        print("EYEPROBE")
    else:
        import torch
        from cordbig import tally
        X, K, G = load("cord"); y = truth(K, G); k = y >= 0; old = np.array([G[int(i)]["read"][int(l)][int(j)] == "," for i, l, j, _ in K]); W = [p["words"] for p in G]
        print(f"many-ocr-12 on known signs: commas right {100 * old[y == 1].mean():.1f}%  dots right {100 * (~old[y == 0]).mean():.1f}%")
        XS, KS, GS = load("val"); f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); al = np.arange(800)[None]; bt = np.random.default_rng(0).integers(0, 800, (4000, 800)); TAU = (0., 1., 2., 3., 4., 6., 8., 99.); half = np.random.default_rng(5).permutation(800) < 400
        base = tally(W, [p["read"] for p in G]); D = {}; sro = [i for i, p in enumerate(GS) if p["set"] == "sroie"]; up = lambda L: [[t.upper() for t in q] for q in L]; ws = up([GS[i]["words"] for i in sro]); vb = tally(ws, up([GS[i]["read"] for i in sro])).sum(0)
        print(f"many-ocr-12 F1 {f1(base, al)[0]:.2f}")
        for v, name in enumerate(VIEWS):
            for pool in (False, True):
                e = []; info = []
                for s in range(3):
                    m = net().cuda(); m.load_state_dict(torch.load(ROOT / f"ckpt/eye_{name}_{s}.pt")); m.eval(); q = score(m, X[:, v]); T = [tally(W, fixed(K, G, q, t, pool)) for t in TAU]; o = base.copy(); pick = []
                    for h in (half, ~half): b = max(range(len(TAU)), key=lambda j: f1(T[j], np.flatnonzero(~h)[None])[0]); o[h] = T[b][h]; pick.append(TAU[b])      # tau chosen on the other half
                    qs = score(m, XS[:, v]); sv = tally(ws, up([L for i, L in enumerate(fixed(KS, GS, qs, max(pick), pool)) if i in set(sro)])).sum(0); e.append(o); info.append(f"AUC {auc(q[k], y[k]):.1f} commas {100 * (q[y == 1] > 0).mean():.0f}% dots {100 * (q[y == 0] < 0).mean():.0f}% tau {pick} SROIE {200 * sv[0] / (sv[1] + sv[2]) - 200 * vb[0] / (vb[1] + vb[2]):+.2f}")
                D[name, pool] = e; g = lambda i: np.mean([f1(o, i) for o in e], 0) - f1(base, i); print(f"{name:7s}{' page' if pool else ' sign'}  F1 minus many-ocr-12 {g(al)[0]:+.3f}+-{g(bt).std():.3f}"); [print("      ", t) for t in info]
        for a, c in (("native", "px32"), ("px32", "trim")):
            for pool in (False, True): g = lambda i: np.mean([f1(o, i) for o in D[a, pool]], 0) - np.mean([f1(o, i) for o in D[c, pool]], 0); print(f"{a} - {c}{' page' if pool else ' sign'}: {g(al)[0]:+.3f}+-{g(bt).std():.3f}")
        print("EYESHOW")
