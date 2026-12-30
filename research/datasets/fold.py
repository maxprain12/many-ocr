"""H77: WHOLE synthetic receipts, printed, folded in three dimensions, photographed and cut by OUR detector. Until now synthetic lines were bent one by one
(scene.py, no gain); here the fold, the shadow and the neighbours belong to the paper, and the crop is the one the detector really makes.
  python tools/run.py fold build [PAGES]    data/fold.npz (the photograph) and data/fold_flat.npz (the control: THE SAME words, cut from the flat page)
  FOLD_NAME=foldfoot FOLD_M=-0.12:0   the same photographs with another cut (the second member of the jury); only the photograph is saved
  python tools/run.py fold sample           fold_pages.png and fold_sample.png (left photograph, right control)
Texts come from receipts.py, with its training fonts and documents. No CORD image or label is used."""
import os, random, sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from data import D, H, LMAX, STOI, WMAX, corpus, fonts
from pboxes import strip

NAME, M = os.environ.get("FOLD_NAME", "fold"), os.environ.get("FOLD_M", "-0.08")


def page(r, docs, fs, mono):
    """Flat receipt -> grey image, word boxes (x0, y0, x1, y1), row of each word, words."""
    from PIL import Image, ImageDraw, ImageFont
    from receipts import LAB, amount, parts, words
    size = r.randint(20, 32); pick = lambda: r.choice(mono if mono and r.random() < .6 else fs); font = pick(); F = {}
    f = lambda name, s: F.setdefault((name, s), ImageFont.truetype(name, s)); base = f(font, size); W = int(base.getlength("0") * r.randint(24, 42)) + 40
    rows = [([words(r, docs, r.randint(1, 3))], "c") for _ in range(r.randint(1, 4))] + [(parts(r, docs), "s") for _ in range(r.randint(1, 4))]
    kind = r.random()
    for _ in range(r.randint(2, 12)):
        name = words(r, docs, r.randint(1, 3)); q = str(r.choice([1, 1, 2, 3, r.randint(4, 40)]))
        if kind < .4: rows.append(([q + r.choice(["", " ", "x "]) + name if kind < .2 else name, amount(r)], "s"))
        elif kind < .75: rows += [([name], "l"), ([q + r.choice([" x ", "x ", " @ ", " X "]) + amount(r), amount(r)], "s")]
        else: rows.append(([q, name, amount(r)], "s"))
    rows += [([(lambda t: t.upper() if r.random() < .5 else t)(r.choice(LAB)) + r.choice(["", "", ":", " :"]), amount(r)], "s") for _ in range(r.randint(2, 7))]
    rows += [([words(r, docs, r.randint(2, 4))], "c") for _ in range(r.randint(0, 3))]
    lead = r.uniform(1.0, 1.45); im = Image.new("L", (W, int(len(rows) * size * 3.2) + 120), 255); d = ImageDraw.Draw(im); y = r.randint(14, 50); B, N, T = [], [], []; bold = pick() if r.random() < .4 else font
    for k, (c, al) in enumerate(rows):
        c = [" ".join(x.split()) for x in c]; big = r.random() < .1; g = f(bold if big or al == "c" else font, int(size * (r.uniform(1.2, 1.7) if big else 1))); a, e = g.getbbox("Ag0")[1], g.getbbox("Agj,")[3]
        if r.random() < .12: y += size * r.uniform(.3, 1.2)
        if r.random() < .1: d.text((14, y - a), r.choice("-=*_.") * int((W - 28) / max(1, g.getlength("-"))), font=g, fill=0); y += (e - a) * lead
        ws = [g.getlength(x) for x in c]
        if sum(ws) + 14 * len(c) > W - 28 or any(ch not in STOI for x in c for ch in x): continue
        if al == "c": xs = [(W - ws[0]) / 2]
        elif len(c) == 1: xs = [16]
        elif len(c) == 2: xs = [16, W - 16 - ws[1]]
        else: xs = [16, 16 + ws[0] + g.getlength("0") * r.uniform(.8, 3), W - 16 - ws[2]]; xs[1] = min(xs[1], xs[2] - ws[1] - 12)
        for x, t in zip(xs, c):
            d.text((x, y - a), t, font=g, fill=r.choice([0, 0, 30])); p = 0
            for w in t.split(" "): q0 = g.getlength(t[:p]); b = g.getbbox(w); B.append((x + q0 + b[0], y - a + b[1], x + q0 + b[2], y - a + b[3])); N.append(k); T.append(w); p += len(w) + 1
        y += (e - a) * lead
    im = np.asarray(im.crop((0, 0, W, int(y) + r.randint(14, 60)))); B = np.array(B, np.float32).reshape(-1, 4); z = r.uniform(.75, 1.35)                      # printers with narrow and wide letters
    im = cv2.resize(im, (int(W * z), im.shape[0]), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR); B[:, [0, 2]] *= im.shape[1] / W
    if r.random() < .15: im = im.copy(); im[r.randrange(4)::r.randint(3, 6)] = 255                                                                        # dot matrix, worn head
    return im, B, np.array(N), T


def shoot(r, n, im, B):
    """The sheet as a surface in space: creases, curl and crumples give height, height gives perspective AND shading. -> photograph, word corners in it"""
    h, w = im.shape; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); z = np.zeros((h, w), np.float32); u = r.uniform
    for axis, size, P, k in ((0, h, Y, r.choice([0, 1, 1, 2, 3])), (1, w, X, r.choice([0, 0, 1, 1, 2]))):                                                  # creases across and along: a zigzag of planes
        for c in (u(.08, .92) * size for _ in range(k)): z += u(-.3, .3) * np.abs(P + u(-.12, .12) * (X if axis == 0 else Y) - c)
    if r.random() < .6: z += u(4, 30) * np.sin(X * 6.283 / u(1, 3) / w + u(0, 6)) * (1 + u(-.5, .5) * Y / h)
    if r.random() < .5: k = r.randint(5, 14); z += cv2.resize(n.normal(0, u(1, 7), (k * h // w + 2, k)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    z = cv2.GaussianBlur(z, (0, 0), u(1, 4)); s = u(.55, 1.15) if h * 1.15 < 1500 else u(.45, .9); a, b, c = np.radians([r.gauss(0, 4), r.gauss(0, 13), r.gauss(0, 13)]); R = np.eye(3)
    for i, j, t in ((0, 1, a), (0, 2, b), (1, 2, c)): Q = np.eye(3); Q[i, i] = Q[j, j] = np.cos(t); Q[i, j] = -np.sin(t); Q[j, i] = np.sin(t); R = R @ Q
    far = u(1.4, 3) * max(h, w); V = np.stack([X - w / 2, Y - h / 2, z - z.mean()], -1) @ R.T.astype(np.float32); q = V[..., :2] * (s * far / (far + V[..., 2:])); q = q.astype(np.float32)
    pad = n.uniform(6, 70, 2); q -= q.reshape(-1, 2).min(0) - pad; W2, H2 = (int(v) for v in q.reshape(-1, 2).max(0) + n.uniform(6, 70, 2))
    src, dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), np.stack([q[0, 0], q[0, -1], q[-1, -1], q[-1, 0]]); M = cv2.getPerspectiveTransform(src, dst); inv = np.linalg.inv(M)
    e = q - cv2.perspectiveTransform(np.stack([X, Y], -1).reshape(-1, 1, 2), M).reshape(h, w, 2)                                                           # what the plane does not explain
    U, G = np.meshgrid(np.arange(W2, dtype=np.float32), np.arange(H2, dtype=np.float32)); o = np.stack([U, G], -1); d = np.zeros_like(o)
    for _ in range(7): p = cv2.perspectiveTransform((o - d).reshape(-1, 1, 2), inv).reshape(H2, W2, 2).astype(np.float32); d = .3 * d + .7 * cv2.remap(e, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = cv2.perspectiveTransform((o - d).reshape(-1, 1, 2), inv).reshape(H2, W2, 2).astype(np.float32); t = lambda v, back: cv2.remap(v, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=back)
    gy, gx = np.gradient(z); L = n.normal(0, 1, 2); L = L / np.linalg.norm(L) * u(.3, 1.3); shade = np.clip(1 - (gx * L[0] + gy * L[1]) - .3 * (gx ** 2 + gy ** 2), .35, 1.25).astype(np.float32)
    ink = 255 - (255 - (cv2.GaussianBlur(im, (0, 0), .4 / s) if s < .8 else im).astype(np.float32)) * u(.5, 1) * cv2.resize(n.uniform(u(.45, 1), 1, (5, 3)).astype(np.float32), (w, h))   # faded print, by zones
    for _ in range(r.choice([0, 0, 1, 3])): ink -= u(-10, 45) * np.exp(-((X - u(0, w)) / u(6, 60)) ** 2 - ((Y - u(0, h)) / u(6, 60)) ** 2)                    # stains
    paper = np.clip(t(np.ones((h, w), np.float32), 0.), 0, 1); x = t(ink, 255.) * t(shade, 1.) * u(.6, 1)
    from detect import background
    x = x * paper + cv2.resize(np.float32(background(r, n)), (W2, H2)) * (1 - paper)
    for _ in range(r.choice([0, 1, 1, 2])):                                                                                                               # shadows of the hand and the phone, over paper and table
        k = np.zeros((H2, W2), np.uint8); cv2.fillPoly(k, [(n.uniform(-.3, 1.3, (r.randint(3, 6), 2)) * [W2, H2]).astype(np.int32)], 255); x *= 1 - u(.15, .55) * cv2.GaussianBlur(k, (0, 0), r.choice([1.5, 5, 25])).astype(np.float32) / 255
    if r.random() < .55: x = cv2.GaussianBlur(x, (0, 0), u(.3, 1.2))
    if r.random() < .15: m = r.randint(2, 4); x = cv2.blur(x, (m, 1) if r.random() < .5 else (1, m))
    x = np.clip(x + n.normal(0, r.choice([1, 3, 6]), x.shape), 0, 255).astype(np.uint8)
    if r.random() < .6: x = cv2.imdecode(cv2.imencode(".jpg", x, [1, r.randint(35, 90)])[1], 0)
    C = B[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 2); return x, q[np.clip(C[:, 1].round().astype(int), 0, h - 1), np.clip(C[:, 0].round().astype(int), 0, w - 1)].reshape(-1, 4, 2)


def inside(b, Q):
    """Share of each word (corners Q) that box b covers: along the line and across it."""
    u = b[1] - b[0]; w = np.linalg.norm(u); u = u / w; v = np.array([-u[1], u[0]]); hh = np.linalg.norm(b[3] - b[0]); p = Q - b[0]; x, y = p @ u, p @ v
    f = lambda a, c, top: (np.minimum(c, top) - np.maximum(a, 0)).clip(0) / np.maximum(c - a, 1e-3)
    return f(x[:, [0, 3]].mean(1), x[:, [1, 2]].mean(1), w), f(y[:, [0, 1]].mean(1), y[:, [2, 3]].mean(1), hh), x[:, 0]


def job(a):
    cv2.setNumThreads(1)
    import torch; torch.set_num_threads(1)
    from bench import sess
    from cordbig import grow
    from detect import Detect, cut
    lo, hi, docs, fs = a; mono = [f for f in fs if any(m in Path(f).name.lower() for m in ("consola", "cour", "lucon", "cascadia", "lucida"))]; det = Detect(sess("det2")); O, V, c = [], [], [0, 0, 0]
    for i in range(lo, hi):
        r, n = random.Random(9 * 10 ** 6 + i), np.random.default_rng(9 * 10 ** 6 + i); im, B, N, T = page(r, docs, fs, mono)
        if len(T) < 4: continue
        x, Q = shoot(r, n, im, B); boxes = det(x); c[0] += len(set(N)); c[1] += len(boxes)
        if hi - lo < 6: V.append((x, boxes))
        for b in boxes:
            if min(np.linalg.norm(b[1] - b[0]), np.linalg.norm(b[3] - b[0])) < 5: continue
            s, v, at = inside(b, Q); k = (s > .5) & (v > .5); part = (s > .08) & (v > .3) & ~((s > .93) & (v > .8))                                     # a word cut in two, or a second row: no honest label
            if not k.any() or part.any() or len(set(N[k])) != 1: continue
            j = np.flatnonzero(k); j = j[np.argsort(at[j])]; t = " ".join(T[m] for m in j)
            if len(t) > LMAX: continue
            x0, y0, x1, y1 = B[j, 0].min(), B[j, 1].min(), B[j, 2].max(), B[j, 3].max(); g = n.uniform(-1, 5, 4); y0, y1, x0, x1 = (max(0, int(round(e))) for e in (y0 - g[0], y1 + g[1], x0 - g[2], x1 + g[3]))
            p, f = strip(cut(x, grow(b, M))), strip(im[y0:y1, x0:x1])
            if p and f and p[1] >= 4 * len(t): O.append((p, f, t)); c[2] += 1
    return O, V, c


if __name__ == "__main__":
    how = sys.argv[1]; n = 8 if how == "sample" else int(sys.argv[2]) if len(sys.argv) > 2 else 4000; st = 1 if how == "sample" else 25
    docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]                 # the same split as receipts.py
    with Pool(8) as p: R = p.map(job, [(i, min(i + st, n), docs, fs) for i in range(0, n, st)], chunksize=1)
    O = [o for a in R for o in a[0]]; print("rows, boxes, lines kept", np.sum([a[2] for a in R], 0), "mean letters", np.mean([len(o[2]) for o in O]), flush=True)
    if how == "sample":
        V = [v for a in R for v in a[1]][:6]; S = []
        for x, b in V: x = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR); [cv2.polylines(x, [q.astype(np.int32)], True, (0, 160, 0), 1) for q in b]; z = 700 / x.shape[0]; S.append(cv2.resize(x, (max(1, int(x.shape[1] * z)), 700)))
        cv2.imwrite("fold_pages.png", np.hstack(S)); k = np.random.default_rng(0).permutation(len(O))[:24]; cv2.imwrite("fold_sample.png", np.vstack([np.hstack([np.pad(v[0], 3) for v in O[i][:2]]) for i in k])); [print(O[i][2]) for i in k]; sys.exit()
    Y = np.zeros((len(O), LMAX), np.uint8)
    for i, o in enumerate(O): Y[i, :len(o[2])] = [STOI[ch] for ch in o[2]]
    for j, name in enumerate(("fold", "fold_flat") if NAME == "fold" else (NAME,)): np.savez(D / f"{name}.npz", X=np.stack([o[j][0] for o in O]), W=np.array([o[j][1] for o in O], np.int16), Y=Y, L=np.array([len(o[2]) for o in O], np.uint8))
    print("FOLDDONE", len(O))
