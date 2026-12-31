"""H158, second part: real lines whose decimal dot becomes a comma. Only sources the reader of the 18 already studies (SROIE, CORU, both CC BY 4.0, and wild) plus the lines of wpt
(Portuguese receipts, CC BY 4.0) that already carry a decimal comma. In the real lines of its recipe there are 92 with a decimal comma and some 48,900 with a decimal dot.
  python tools/run.py comma_make build     data/cma.npz (tail drawn on the dot; wpt commas) and data/cmc.npz (THE CONTROL: the same lines untouched; as many other amounts instead of wpt), and packs
  python tools/run.py comma_make sample    comma_sample.png: left the line as it was, right with its comma"""
import re, sys

import numpy as np

from data import CHARS, D, LMAX, STOI, WMAX

SRC = ("real_train32f", "pboxf", "wild", "coru"); N = 35000; K = 4
CENT = re.compile(r"(?<![\d.,:/-])\d{1,5}(\.)\d\d(?![\d.,:/%-]|\s?%)"); INNER = re.compile(r"(?<=\d)[.](?=\d)"); COMMA = re.compile(r"(?<![\d.,:/-])\d{1,5}(?:\.\d{3})*,\d\d(?![\d.,:/%-]|\s?%)"); DOTTED = re.compile(r"(?<!\d)\d+\.\d\d(?!\d)")


def words(z): return ["".join(CHARS[c - 1] for c in y[:l]) for y, l in zip(z["Y"], z["L"])]


def wants(t):
    """places of the decimal dots, or nothing if some other sign between figures would be left"""
    p = [m.start(1) for m in CENT.finditer(t)]; return p if p and "," not in t and len(p) == len(INNER.findall(t)) else []


def places(X, W, T, P):
    """for every line, the pixel where the reader of the 18 sees each of those dots; None if it does not read the line as its label says"""
    import torch
    from model import load_reader
    from train2 import CK
    net = load_reader(CK / "lfo_11.pt", "far2").cuda().eval(); o = [None] * len(T); B = np.minimum(WMAX, (W.astype(int) + 47) // 32 * 32)
    with torch.no_grad():
        for b in np.unique(B):
            I = np.flatnonzero(B == b)
            for q in range(0, len(I), 256):
                i = I[q:q + 256]; a = net(torch.from_numpy(X[i, :, :b]).cuda().float()[:, None] / 127.5 - 1)[1].argmax(-1).cpu().numpy(); s = b / a.shape[1]
                for j, v in zip(i, a):
                    e = np.flatnonzero(np.diff(v)) + 1; R = [(v[x], x, y) for x, y in zip(np.r_[0, e], np.r_[e, len(v)]) if v[x]]
                    if "".join(CHARS[c - 1] for c, _, _ in R) == T[j]: o[j] = [((R[k][1] + R[k][2]) / 2 * s, s) for k in P[j]]
    return o


def tail(x, w, c, s, r):
    """x (32, w) uint8, the dot near column c -> the same line with a comma there, or None if the dot does not stand alone or has no room under it"""
    import cv2
    g = x[:, :w].astype(np.float32); paper = float(np.median(g)); ink = float(np.percentile(g, 2))
    if paper - ink < 25: return None
    m = ((paper - g) > .45 * (paper - ink)).astype(np.uint8); n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8); best = None
    for i in range(1, n):
        a, y, ww, hh, ar = st[i]
        if ww <= 7 and hh <= 7 and ar >= 3 and ce[i][1] > 16 and abs(ce[i][0] - c) <= s + 3 and (best is None or abs(ce[i][0] - c) < abs(ce[best][0] - c)): best = i
    if best is None: return None
    a, y, ww, hh, ar = st[best]; cx, bottom = ce[best][0] + .5, y + hh; k = float(np.clip((ww + hh) / 2, 1.6, 6)); room = 32 - bottom
    if room < 3: return None
    v = float(np.percentile(g[lab == best], 25)); mass = float((paper - g[lab == best]).sum())
    for _ in range(5):                                                                       # a tail nobody can see would teach that a dot is a comma: it must weigh 0.4 dots or more
        L = max(2.5, min(k * r.uniform(.7, 1.9), room + r.uniform(0, 1.))); lean, thin = r.uniform(-.1, .8), r.uniform(.4, .95); q = np.zeros((32 * K, w * K), np.uint8)
        p = np.array([[cx + k / 2, bottom - k * r.uniform(.3, .8)], [cx + k / 2 - k * lean * .4, bottom + L * .5], [cx + k / 2 - k * lean - k * thin * .4, bottom + L], [cx + k / 2 - k * thin - k * lean * .8, bottom + L * .9], [cx - k / 2 + k * r.uniform(0, .4), bottom - k * .2]])
        cv2.fillPoly(q, [np.round(p * K).astype(np.int32)], 255); q = cv2.GaussianBlur(q, (0, 0), K * r.uniform(.3, .7)); q = cv2.resize(q, (w, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        e = np.minimum(g, g * (1 - q) + v * q)
        if float((g - e)[bottom:].sum()) >= .4 * mass: o = x.copy(); o[:, :w] = e.round().astype(np.uint8); return o
    return None


def coded(T):
    Y = np.zeros((len(T), LMAX), np.uint8)
    for a, t in enumerate(T): Y[a, :len(t)] = [STOI[c] for c in t]
    return Y


def make():
    r = np.random.default_rng(158); X, W, T, P = [], [], [], []
    for s in SRC:
        z = np.load(D / f"{s}.npz"); t = words(z); w = z["W"]; p = [wants(v) for v in t]; i = np.array([j for j, v in enumerate(p) if v]); X.append(z["X"][i]); W.append(w[i].astype(int)); T += [t[j] for j in i]; P += [p[j] for j in i]; print(s, len(i), flush=True)
    X, W = np.concatenate(X), np.concatenate(W); at = places(X, W, T, P); print("read as their label:", sum(v is not None for v in at), "of", len(T)); ok, E, spare = [], [], []
    for j in r.permutation(len(T)):
        if at[j] is None: continue
        x = X[j]
        for c, s in at[j]:
            x = tail(x, W[j], c, s, r)
            if x is None: break
        if x is None: spare.append(j)
        elif len(ok) < N: ok.append(j); E.append(x)
        else: spare.append(j)
    t2 = [CENT.sub(lambda m: m[0].replace(".", ","), T[j]) for j in ok]; print("with their comma:", len(ok), "left over", len(spare)); assert all("." not in "".join(INNER.findall(t)) for t in t2)
    return X, W, T, ok, np.stack(E), t2, spare


def build():
    import long
    X, W, T, ok, E, t2, spare = make(); z = np.load(D / "wpt.npz"); t = words(z); i = np.array([j for j, v in enumerate(t) if COMMA.search(v) and not DOTTED.search(v)]); rep = 3
    print("Portuguese lines with a comma:", len(i), "x", rep); c = np.array(spare)[np.random.default_rng(1).permutation(len(spare))[:len(i)]]; assert len(c) == len(i)
    for name, x, w, y in (("cma", [E] + [z["X"][i]] * rep, [W[ok]] + [z["W"][i]] * rep, t2 + [t[j] for j in i] * rep), ("cmc", [X[ok]] + [X[c]] * rep, [W[ok]] + [W[c]] * rep, [T[j] for j in ok] + [T[j] for j in c] * rep)):
        x = np.concatenate(x); np.savez(D / f"{name}.npz", X=x, W=np.concatenate(w).astype(np.int16), Y=coded(y), L=np.array([len(v) for v in y], np.uint8)); print(name, len(x), "commas", sum(v.count(",") for v in y), "dots", sum(v.count(".") for v in y), flush=True)
    long.packs(["cma", "cmc"]); print("BUILDDONE")


def sample():
    from PIL import Image, ImageDraw
    global N
    N = 60; X, W, T, ok, E, t2, _ = make(); im = Image.new("L", (1000, 30 * 68), 255); d = ImageDraw.Draw(im)
    for a in range(30):
        for q, (x, t) in enumerate(((X[ok[a]], T[ok[a]]), (E[a], t2[a]))): w = min(W[ok[a]], 250); im.paste(Image.fromarray(x[:, :w]).resize((w * 2, 64), Image.BICUBIC), (q * 500, a * 68))
    im.save("comma_sample.png"); print(t2[:30]); print("SAMPLEDONE")


if __name__ == "__main__": dict(build=build, sample=sample)[sys.argv[1]]()
