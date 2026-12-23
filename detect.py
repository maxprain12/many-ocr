"""many-ocr line detector: finds the text lines of a whole page or photo, so that the reader no longer needs somebody else's crops.

Tiny fully convolutional net (grey image in, one map at half resolution out). Each line is learnt as a SHRUNKEN quadrilateral, so that tight
neighbouring lines stay apart; boxes grow back by the same known amount. Trained on SROIE train pages (never the last 60, which are validation)
and on synthetic paragraphs, both bent into photographs: perspective, shade, blur, noise, clutter, fingers. CORD is never trained on.

  detect.py train NAME MINUTES [--nophoto]     detect.py export NAME     detect.py boxes NAME IMAGE...
"""
import io, json, math, random, sys, time
import cv2
import numpy as np
from data import D, ROOT, corpus, fonts

S, SHR = 640, .22                     # training crop, shrink per side in line heights
LONG = 1280                           # long side at reading time


# ---------------------------------------------------------------- pages
def sroie_pages(lo, hi):
    import pyarrow.parquet as pq
    from PIL import Image
    i = -1
    for b in pq.ParquetFile(D / "real/sroie/train.parquet").iter_batches(16):
        for r in b.to_pylist():
            i += 1
            if lo <= i < hi:
                q = np.array(r["bboxes"], np.float32).reshape(-1, 4)
                im = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"))
                yield im, np.stack([q[:, [0, 1]], q[:, [2, 1]], q[:, [2, 3]], q[:, [0, 3]]], 1)


def synth(r, docs, fs):
    """A page of paragraphs, often with very tight leading: what receipts of SROIE hardly have."""
    from PIL import Image, ImageDraw, ImageFont
    w = r.randint(420, 900); h = r.randint(600, 1100); im = Image.new("L", (w, h), 255); d = ImageDraw.Draw(im); Q = []; y = r.randint(8, 60)
    while y < h - 60:
        f = ImageFont.truetype(r.choice(fs), r.choice([12, 14, 16, 18, 20, 22, 26, 34, 48])); k = r.uniform(.95, 1.5); lh = f.size * 1.15 * k; x0 = r.randint(6, w // 3)
        words = r.choice(docs).split(); i = r.randrange(len(words)); mode = r.random()
        for _ in range(r.randint(1, 9)):
            if y > h - lh - 4: break
            t = ""; lim = r.uniform(.3, 1) * (w - x0 - 6) if mode < .4 else w - x0 - 6
            while i < len(words) and f.getlength(t + " " + words[i]) < lim: t = (t + " " + words[i]).strip(); i += 1
            if not t: break
            if r.random() < .15: t = t.upper()
            x = x0 if mode < .75 else (w - f.getlength(t)) / 2
            a, b, c, e = d.textbbox((x, y), t, font=f)
            if c < w and e < h: d.text((x, y), t, fill=r.randint(0, 90), font=f); Q.append([[a, b], [c, b], [c, e], [a, e]])
            if mode < .3 and c < w * .6:                                  # a price column
                p = f"{r.randint(0, 999)},{r.randint(0, 99):02d}"; px = w - 8 - f.getlength(p); a, b, c2, e = d.textbbox((px, y), p, font=f)
                if a > c + f.size: d.text((px, y), p, fill=20, font=f); Q.append([[a, b], [c2, b], [c2, e], [a, e]])
            y += lh
        y += r.randint(4, 70)
        if r.random() < .2: d.line((x0, y - 3, w - 8, y - 3), fill=r.randint(0, 150), width=r.randint(1, 3))
    return np.asarray(im), np.array(Q, np.float32).reshape(-1, 4, 2)


# ---------------------------------------------------------------- bending pages into photographs
def smooth(n, lo, hi, k):
    return cv2.resize(n.uniform(lo, hi, (k, k)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)


def grain(r, n):
    """Wood, cloth, brushed metal: fine streaks along one direction, the thing a text detector takes for lines of text."""
    K = int(S * 1.5); o = np.zeros((K, K), np.float32)
    for _ in range(r.randint(1, 3)):
        lx, ly = r.uniform(20, 260), r.uniform(1, 9); g = cv2.resize(n.normal(0, 1, (max(4, int(K / ly)), max(4, int(K / lx)))).astype(np.float32), (K, K), interpolation=cv2.INTER_CUBIC)
        if r.random() < .5: g = np.minimum(g, r.uniform(-.8, .5))                       # only dark, short marks
        if r.random() < .3: g = (g > r.uniform(.5, 1.5)).astype(np.float32) * -2
        o += g * r.uniform(5, 32)
    if r.random() < .25: X, Y = np.meshgrid(np.arange(K), np.arange(K)); f, h = r.uniform(3, 30), r.uniform(3, 30); o += r.uniform(5, 40) * (np.sin(X * 6.283 / f) * (np.sin(Y * 6.283 / h) if r.random() < .6 else 1)).astype(np.float32)
    X, Y = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32)); a = r.choice([0, 0, 90, r.uniform(0, 180)]) + r.gauss(0, 12); c, d = math.cos(math.radians(a)), math.sin(math.radians(a))
    x, y = X - S / 2, Y - S / 2; w = r.uniform(0, 14) * np.sin(x * 6.283 / r.uniform(200, 900) + r.uniform(0, 6))
    return cv2.remap(o, c * x + d * y + K / 2, -d * x + c * y + K / 2 + w, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def background(r, n):
    b = smooth(n, 20, 235, r.choice([2, 3, 5]))
    if r.random() < .65:
        b = smooth(n, *sorted(n.uniform(30, 235, 2)), 2) + grain(r, n)
        if r.random() < .6: return b
    for _ in range(r.randint(0, 9)):
        c = r.randint(0, 255); p = n.uniform(-60, S + 60, (r.randint(3, 5), 2)).astype(np.int32)
        if r.random() < .5: cv2.fillPoly(b, [p], c)
        else: cv2.polylines(b, [p], False, c, r.randint(1, 26))
    if r.random() < .5: b = cv2.GaussianBlur(b, (0, 0), r.uniform(.8, 9))
    if r.random() < .4: b += cv2.GaussianBlur(n.normal(0, 60, (S, S)).astype(np.float32), (0, 0), r.uniform(.7, 3))
    return b


def shrink(q, k=SHR):
    """Move the four sides inwards by k line heights."""
    h = (np.linalg.norm(q[:, 3] - q[:, 0], axis=1) + np.linalg.norm(q[:, 2] - q[:, 1], axis=1)) / 2
    u = q[:, 1] - q[:, 0] + q[:, 2] - q[:, 3]; w = np.linalg.norm(u, axis=1) / 2; u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    v = q[:, 3] - q[:, 0] + q[:, 2] - q[:, 1]; v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    a = np.minimum(k * h, w * .3)[:, None]; b = (k * h)[:, None]
    return np.stack([q[:, 0] + u * a + v * b, q[:, 1] - u * a + v * b, q[:, 2] - u * a - v * b, q[:, 3] + u * a - v * b], 1), h


def sample(r, n, im, Q, photo):
    if photo and r.random() < .35:                                                       # lines nobody could read any more: not text
        im = im.copy(); k = np.zeros(len(Q), bool); i = r.randrange(len(Q)); k[i:i + r.randint(1, 8)] = 1
        for a, b, c, e in np.round([[q[0, 0] - 3, q[0, 1] - 2, q[2, 0] + 3, q[2, 1] + 2] for q in Q[k]]).astype(int):
            a, b = max(a, 0), max(b, 0)
            if c > a + 4 and e > b + 4: im[b:e, a:c] = cv2.GaussianBlur(im[b:e, a:c], (0, 0), (e - b) * r.uniform(.22, .5))
        if k.sum() < len(k): Q = Q[~k]
    lh = float(np.median(Q[:, 3, 1] - Q[:, 0, 1])); z = math.exp(r.uniform(math.log(10), math.log(38))) / max(lh, 4)
    H, W = im.shape; a = math.radians(r.gauss(0, 7) if photo else r.gauss(0, 1.2)); c = Q[r.randrange(len(Q))].mean(0) + n.uniform(-1, 1, 2) * r.choice([.35, .35, .6]) * S / z
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * z; f = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    g = ((f - c) @ R.T + S / 2).astype(np.float32)
    if photo: g += (n.uniform(-.13, .13, (4, 2)) * np.array([W, min(H, 1.4 * W)]) * z).astype(np.float32)
    M = cv2.getPerspectiveTransform(f, g)
    src = cv2.GaussianBlur(im, (0, 0), .45 / z) if z < .7 else im                         # no aliasing when shrinking
    x = cv2.warpPerspective(src, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=255).astype(np.float32)
    q = cv2.perspectiveTransform(Q.reshape(-1, 1, 2), M).reshape(-1, 4, 2)
    if photo and r.random() < .5:                                                        # paper curls: rows shift along a slow wave
        A, L, ph = r.uniform(0, 9), r.uniform(500, 1600), r.uniform(0, 6.28); X, Y = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
        x = cv2.remap(x, X, Y - A * np.sin(X * 6.283 / L + ph), cv2.INTER_LINEAR, borderValue=255); curl = lambda p: np.stack([p[..., 0], p[..., 1] + A * np.sin(p[..., 0] * 6.283 / L + ph)], -1)
    else: curl = lambda p: p
    s, h = shrink(q.astype(np.float32)); y = np.zeros((S // 2, S // 2), np.uint8); m = np.ones((S // 2, S // 2), np.uint8)
    t = np.linspace(0, 1, 9)[:, None]
    for p, k in zip(s, h):
        if p[:, 0].max() < 0 or p[:, 1].max() < 0 or p[:, 0].min() > S or p[:, 1].min() > S: continue
        e = np.concatenate([p[0] + (p[1] - p[0]) * t, p[2] + (p[3] - p[2]) * t]); e = np.round(curl(e) * 8 - 4).astype(np.int32)       # shift=4 on the half map
        cv2.fillPoly(y if k > 7 else m, [e], 1 if k > 7 else 0, shift=4)                  # too small to be read: neither right nor wrong
    if photo:
        paper = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (S, S)).astype(np.float32) / 255
        x = 255 - (255 - x) * r.uniform(.45, 1); x = x * r.uniform(.6, 1) * smooth(n, r.uniform(.45, .95), 1.05, r.choice([2, 3, 4]))
        x = x * paper + background(r, n) * (1 - paper)
        for _ in range(r.choice([0, 0, 1, 2])):                                          # fingers and objects on top
            o = np.zeros((S, S), np.uint8); cv2.ellipse(o, (r.randint(-40, S + 40), r.randint(-40, S + 40)), (r.randint(30, 90), r.randint(90, 260)), r.randint(0, 180), 0, 360, 255, -1)
            o = cv2.GaussianBlur(o, (0, 0), 1.5).astype(np.float32) / 255; x = x * (1 - o) + o * (r.uniform(60, 210) + smooth(n, -25, 25, 3)); h2 = cv2.resize(o, (S // 2, S // 2))
            y[h2 > .5] = 0; m[(h2 > .02) & (h2 < .98)] = 0
        if r.random() < .5: x = cv2.GaussianBlur(x, (0, 0), r.uniform(.3, 1.5))
    x = x * r.uniform(.8, 1.15) + r.uniform(-25, 15) + n.normal(0, r.choice([1, 3, 8]), (S, S))
    if r.random() < .06: x = 255 - x
    x = np.clip(x, 0, 255).astype(np.uint8)
    if r.random() < .4: x = cv2.imdecode(cv2.imencode(".jpg", x, [1, r.randint(25, 85)])[1], 0)
    return x, y, m


def feed(q, seed, photo):
    cv2.setNumThreads(1); r = random.Random(seed); n = np.random.default_rng(seed); P = list(sroie_pages(0, 566)); docs, fs = corpus(), fonts(); P = [p for p in P if len(p[1])]
    while True:
        out = []
        while len(out) < 12:
            im, Q = r.choice(P) if r.random() < .6 else synth(r, docs, fs)
            if len(Q): out.append(sample(r, n, im, Q, photo and r.random() < .75))
        q.put([np.stack(a) for a in zip(*out)])


# ---------------------------------------------------------------- net
def build():
    import torch.nn as nn, torch, torch.nn.functional as F

    def cb(a, b, k=1, s=1, g=1, act=True):
        return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(b), *([nn.Hardswish()] if act else []))

    class B(nn.Module):
        def __init__(s, a, b, k=3, st=1):
            super().__init__(); s.f = nn.Sequential(cb(a, a, k, st, a), cb(a, 2 * b), cb(2 * b, b, act=False)); s.r = a == b and st == 1
        def forward(s, x): return x + s.f(x) if s.r else s.f(x)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.a = nn.Sequential(cb(1, 12, 3, 2), B(12, 24, 3, 2), B(24, 24)); s.b = nn.Sequential(B(24, 40, 3, 2), B(40, 40, 5), B(40, 40, 5))
            s.c = nn.Sequential(B(40, 72, 5, 2), B(72, 72, 5), B(72, 72, 5), B(72, 72, 5)); s.d = nn.Sequential(B(72, 112, 5, 2), B(112, 112, 5), B(112, 112, 5))
            s.l = nn.ModuleList(cb(k, 40, act=False) for k in (24, 40, 72, 112)); s.m = nn.ModuleList(nn.Sequential(cb(40, 40, 5, 1, 40), cb(40, 40)) for _ in range(3))
            s.o = nn.Conv2d(40, 4, 1); nn.init.constant_(s.o.bias, -2.)
        def forward(s, x):
            a = s.a(x); b = s.b(a); c = s.c(b); y = s.l[3](s.d(c))
            for f, l, m in zip((c, b, a), (2, 1, 0), s.m): y = m(F.interpolate(y, scale_factor=2., mode="nearest") + s.l[l](f))
            return F.pixel_shuffle(s.o(y), 2)[:, 0]
    return Net()


def train(name, minutes, photo=True, seed=0):
    import torch, torch.nn.functional as F, multiprocessing as mp
    torch.manual_seed(seed); q = mp.Queue(24); W = [mp.Process(target=feed, args=(q, seed * 100 + i, photo), daemon=True) for i in range(7)]; [w.start() for w in W]
    m = build().cuda(); ema = {k: v.clone() for k, v in m.state_dict().items()}; print("params", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=.02); sc = torch.amp.GradScaler("cuda"); q.get(); t0 = time.time(); i = 0; run = 0.
    while (u := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups: g["lr"] = 3e-3 * min(1, i / 200) * (.5 + .5 * math.cos(math.pi * u)) + 1e-6
        x, y, k = (torch.from_numpy(a).cuda(non_blocking=True) for a in q.get()); x = (x.float()[:, None] / 255 - .5) * 4; y = y.float(); k = k.float()
        with torch.autocast("cuda", torch.float16): l = m(x)
        l = l.float(); b = F.binary_cross_entropy_with_logits(l, y, reduction="none") * k; pos = (y * k).sum()
        neg = (b * (1 - y)).flatten(); hard = torch.topk(neg, int(min(neg.numel(), max(2000, 3 * pos.item())))).values
        p = torch.sigmoid(l) * k; dice = 1 - ((2 * p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + (y * k).sum((1, 2)) + 1)
        loss = ((b * y).sum() + hard.sum()) / (pos + len(hard)) + dice.mean()
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); sc.step(opt); sc.update(); i += 1; run += loss.item()
        e = min(.998, i / (i + 50))
        for a, v in m.state_dict().items(): ema[a].mul_(e).add_(v, alpha=1 - e) if v.is_floating_point() else ema[a].copy_(v)
        if i % 50 == 0: print(f"{i} {u:.2f} loss {run / 50:.4f} {i / (time.time() - t0):.1f} it/s queue {q.qsize()}", flush=True); run = 0.; torch.save(ema, ROOT / f"ckpt/{name}.pt")
    torch.save(ema, ROOT / f"ckpt/{name}.pt"); [w.terminate() for w in W]; export(name); print("DETDONE", i, flush=True)


def export(name):
    import torch
    m = build(); m.load_state_dict(torch.load(ROOT / f"ckpt/{name}.pt", map_location="cpu")); m.eval()
    torch.onnx.export(m, torch.zeros(1, 1, 640, 640), str(ROOT / f"onnx/{name}.onnx"), input_names=["x"], output_names=["y"], dynamic_axes={"x": {2: "h", 3: "w"}, "y": {1: "h", 2: "w"}}, opset_version=17, dynamo=False)


# ---------------------------------------------------------------- reading a page
class Detect:
    """Grey page -> quadrilaterals in page pixels, top to bottom. Only needs onnxruntime and OpenCV."""
    def __init__(s, sess, thr=.4, keep=.55, long=LONG): s.n, s.thr, s.keep, s.long = sess, thr, keep, long

    def __call__(s, g):
        H, W = g.shape; z = min(s.long / max(H, W), 2.); h, w = (max(32, round(k * z / 32) * 32) for k in (H, W))
        x = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR).astype(np.float32)
        l = s.n.run(None, {"x": ((x / 255 - .5) * 4)[None, None]})[0][0]; b = (l > math.log(s.thr / (1 - s.thr))).astype(np.uint8); out = []
        k, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=4)
        for i in range(1, k):
            x0, y0, a, c, n = st[i]
            if n < 6: continue
            v = lab[y0:y0 + c, x0:x0 + a] == i
            if (1 / (1 + np.exp(-l[y0:y0 + c, x0:x0 + a][v]))).mean() < s.keep: continue
            yy, xx = np.nonzero(v); (cx, cy), (rw, rh), t = cv2.minAreaRect(np.stack([xx, yy], 1).astype(np.float32)); rw += 1; rh += 1
            if t > 45: rw, rh, t = rh, rw, t - 90
            if t < -45: rw, rh, t = rh, rw, t + 90
            d = rh * SHR / (1 - 2 * SHR); q = cv2.boxPoints(((cx + x0 + .5, cy + y0 + .5), (rw + 2 * d, rh + 2 * d), 0.)); c0, s0 = math.cos(math.radians(t)), math.sin(math.radians(t))
            hw, hh = rw / 2 + d, rh / 2 + d; q = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]) @ np.array([[c0, s0], [-s0, c0]]) + [cx + x0 + .5, cy + y0 + .5]
            out.append(q * [2 * W / w, 2 * H / h])
        return np.array(sorted(out, key=lambda q: q[:, 1].mean()), np.float32).reshape(-1, 4, 2)


def cut(g, q, m=0.):
    """Straighten one quadrilateral of the page into a horizontal strip."""
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))); h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 6 or h < 6: return None
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "train": train(a[2], float(a[3]), "--nophoto" not in a, int(a[a.index("--seed") + 1]) if "--seed" in a else 0)
    if a[1] == "export": export(a[2])
    if a[1] == "sample":
        r = random.Random(5); n = np.random.default_rng(5); P = list(sroie_pages(0, 20)); docs, fs = corpus(), fonts(); T = []
        for i in range(8):
            t = time.time(); im, Q = P[i] if i % 2 else synth(r, docs, fs); x, y, m = sample(r, n, im, Q, i < 6); print(f"{1000 * (time.time() - t):.0f} ms", y.mean())
            v = np.stack([x] * 3, -1); y = cv2.resize(y, (S, S), interpolation=0); m = cv2.resize(m, (S, S), interpolation=0); v[y > 0, 0] = 255; v[m == 0, 2] = 255; T.append(v)
        cv2.imwrite("det_sample.png", cv2.resize(np.vstack([np.hstack(T[:4]), np.hstack(T[4:])])[..., ::-1], None, fx=.6, fy=.6, interpolation=3))
