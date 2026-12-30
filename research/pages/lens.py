"""H107: letters with few pixels. A line under 18 pixels tall is redrawn at 32 before the reader sees it, by a small net that also looks at other lines of the SAME page:
one printer, one camera, one JPEG, so the rest of the page tells how this letter was spoiled. Diffusion on the picture, not on the text: x_t goes from the clean strip
(t = 0) to the poor one plus noise (t = 1), and the net predicts the clean one.
  python tools/run.py lens data                       SROIE training scans and CORU photographs, made small by us           -> lens_data.npz
  python tools/run.py lens train diff|plain SEED      same net, same data, same losses, same minutes; plain = always t = 1 without noise, one step
  python tools/run.py lens read OUT | show OUT | ms

Losses: absolute difference with the clean strip, and the frozen published reader (pb_10) must say of the redrawn strip what it says of the clean one. No text label.
Written before looking (24-12). Pictures: "third" = a third of the size and JPEG 85 on srd 129-193 and the first 200 CORD validation receipts (the receipts of move2.py,
never read at this size); "wild" = every fourth picture of WildReceipt training list whose lines are under 18 pixels as they come: real, nobody shrank them (labels without spaces, realshake.py);
srd, CORD 800, SROIE validation as they are: only the lines under 18 pixels change.
Arms, fast mode, two seeds: none (what the package does); diff3 (three steps), diff1; plain; and with the page code of ANOTHER page: diff3 other, plain other.
DECIDES diffusion: diff3 - plain on third, mean of the seeds, 2 standard errors. DECIDES page: own - other, the same. USEFUL: the better one - none on third at 3 AND on
wild at 2, and clean sets not below -0.3. If neither net gains on wild, redrawing is closed as a trick against our own shrinking."""
import io, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; LOW, NS, WW, NC, SIG = 18, 12, 256, 8, .5; ARMS = ("diff_0", "diff_1", "plain_0", "plain_1")


def tall(q): v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; return .84 * float(np.linalg.norm(v))      # what cut() keeps of a line


def strip(g, q, W=None):
    """engine.cut without the margin -> 32 x W in -1..1; W given: the same letters at the same places as in the other picture"""
    import cv2
    from PIL import Image
    v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; q = q + np.stack([v * .08, v * .08, -v * .08, -v * .08]); w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))); h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 6 or h < 5: return None
    a = cv2.warpPerspective(g, cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.asarray(Image.fromarray(a).resize((W or int(np.clip(round(w * 32 / h), 8, 936)), 32), Image.BILINEAR), np.float32) / 127.5 - 1


def data_job(a):
    import cv2, zipfile, zlib; cv2.setNumThreads(1)
    from itertools import islice
    from PIL import Image, ImageOps
    from bench import sess
    from many_ocr.engine import detect
    from move import camera
    from pages import rows
    s, what = a; d = sess("det2"); X, Y = [], []
    if s == "sroie": F = (io.BytesIO(r["image"]["bytes"]) for r in islice(rows("sroie/train.parquet", what), min(16, 566 - what))); r = np.random.default_rng(11000 + what)
    else: Z = zipfile.ZipFile(ROOT.parent / "coru-raw/receipt_val.zip"); F = (io.BytesIO(Z.read(n)) for n in what); r = np.random.default_rng(zlib.crc32(what[0].encode()) + 11)
    for f in F:
        try: im = ImageOps.exif_transpose(Image.open(f)).convert("L"); im.thumbnail((2600, 2600), Image.BILINEAR); g = np.asarray(im)
        except Exception: continue
        B = [b for b in detect(d, g) if tall(b) >= 22 and np.linalg.norm(b[1] - b[0]) > 2.5 * tall(b)]
        if len(B) < 6: continue
        m = float(np.median([tall(b) for b in B]))
        for _ in range(3):
            k = math.exp(r.uniform(math.log(7), math.log(LOW))) / m; v = g
            if r.random() < .3: v = cv2.GaussianBlur(v, (0, 0), r.uniform(.2, .7) / k)
            v = cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if r.random() < .7 else cv2.INTER_LINEAR); v = camera(v.astype(np.float32), r, r.uniform(0, 4), r.uniform(55, 97)) if r.random() < .9 else v
            I = r.permutation(len(B))[:NS] if len(B) >= NS else r.integers(0, len(B), NS); x, y = np.zeros((2, NS, 32, WW), np.uint8); z = np.array([v.shape[1] / g.shape[1], v.shape[0] / g.shape[0]], np.float32)
            for n, i in enumerate(I):
                b = B[i] + r.normal(0, .02, (4, 2)).astype(np.float32) * tall(B[i]); c = strip(g, b)
                if c is None or (e := strip(v, b * z, c.shape[1])) is None: continue
                o = int(r.integers(0, max(1, c.shape[1] - WW + 1)))
                for dst, src in ((y, c), (x, e)): u = src[:, o:o + WW]; dst[n] = 127 if u.shape[1] < 1 else np.uint8(np.clip((float(np.median(src[[0, -1]])) + 1) * 127.5, 0, 255)); dst[n, :, :u.shape[1]] = np.clip((u + 1) * 127.5 + .5, 0, 255)
            X.append(x); Y.append(y)
    return np.array(X, np.uint8).reshape(-1, NS, 32, WW), np.array(Y, np.uint8).reshape(-1, NS, 32, WW)


def nets():
    import torch, torch.nn as nn, torch.nn.functional as F
    C, K = 56, 64

    class Block(nn.Module):
        def __init__(s): super().__init__(); s.a = nn.Conv2d(C, C, (5, 7), 1, (2, 3), groups=C); s.n = nn.GroupNorm(1, C); s.f = nn.Linear(K, 2 * C); s.b = nn.Conv2d(C, 2 * C, 1); s.c = nn.Conv2d(2 * C, C, 1); nn.init.zeros_(s.c.weight); nn.init.zeros_(s.c.bias)
        def forward(s, x, k): g, b = s.f(k)[:, :, None, None].chunk(2, 1); return x + s.c(F.silu(s.b(s.n(s.a(x)) * (1 + g) + b)))

    class Eye(nn.Module):
        """other lines of the page (n, 1, 32, 256) -> one code each; their mean is the code of the page"""
        def __init__(s): c = lambda i, o, k, t: nn.Sequential(nn.Conv2d(i, o, k, t, k // 2), nn.GroupNorm(4, o), nn.SiLU()); super().__init__(); s.f = nn.Sequential(c(1, 16, 5, 2), c(16, 32, 3, 2), c(32, 64, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, K))
        def forward(s, x): return s.f(x)

    class Lens(nn.Module):
        def __init__(s): super().__init__(); s.i = nn.Conv2d(8, C, 3, 1, 1); s.t = nn.Sequential(nn.Linear(2, K), nn.SiLU(), nn.Linear(K, K)); s.b = nn.ModuleList(Block() for _ in range(6)); s.o = nn.Conv2d(C, 4, 3, 1, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
        def forward(s, y, x, t, k):
            k = F.silu(k + s.t(torch.cat([t, t * t], 1))); h = s.i(torch.cat([F.pixel_unshuffle(y, 2), F.pixel_unshuffle(x, 2)], 1))
            for b in s.b: h = b(h, k)
            return y + F.pixel_shuffle(s.o(h), 2)
    return Eye(), Lens()


def train(kind, seed, minutes=8.):
    import torch, torch.nn.functional as F
    from model import load_reader
    torch.manual_seed(100 + seed); z = np.load(ROOT / "lens_data.npz"); X, Y = torch.from_numpy(z["X"]), torch.from_numpy(z["Y"]); n = len(X); hold = torch.arange(n) // 3 % 15 == 0; tr, va = (~hold).nonzero()[:, 0], hold.nonzero()[:, 0]
    eye, net = (m.cuda() for m in nets()); R = load_reader(ROOT / "ckpt/pb_10.pt").cuda().requires_grad_(False); P = [*eye.parameters(), *net.parameters()]; o = torch.optim.AdamW(P, 1.5e-3, weight_decay=.01); ema = [p.detach().clone() for p in P]; up = lambda v: v.cuda().float() / 127.5 - 1
    t0 = time.time(); step = 0; print(kind, seed, "pages", len(tr), len(va), "parameters", sum(p.numel() for p in P), flush=True)

    def loss(i, train_=True):
        x, y = up(X[i]), up(Y[i]); m = len(i); q = NS - NC; k = eye(x[:, q:].reshape(-1, 1, 32, WW)).reshape(m, NC, -1).mean(1).repeat_interleave(q, 0); a, c = x[:, :q].reshape(-1, 1, 32, WW), y[:, :q].reshape(-1, 1, 32, WW)
        if kind == "diff": t = torch.rand(len(a), 1).cuda(); t = torch.where(torch.rand_like(t) < .25, torch.ones_like(t), t); u = t[:, :, None, None]; s = (1 - u) * c + u * a + SIG * u * torch.randn_like(a)
        else: t = torch.ones(len(a), 1).cuda(); s = a
        g = net(a, s, t, k); px = (g - c).abs().mean()
        with torch.no_grad(): p = F.softmax(R(c)[1].float(), -1)
        rd = F.kl_div(F.log_softmax(R(g)[1].float(), -1), p, reduction="none").sum(-1).mean()
        with torch.no_grad(): ba = F.kl_div(F.log_softmax(R(a)[1].float(), -1), p, reduction="none").sum(-1).mean() if not train_ else 0.
        return px, rd, ba, (a - c).abs().mean()
    while (e := (time.time() - t0) / (60 * minutes)) < 1:
        for g in o.param_groups: g["lr"] = 1.5e-3 * min(1, (step + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * e)))
        px, rd, *_ = loss(tr[torch.randint(len(tr), (16,))]); l = px + .5 * rd; o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); o.step(); step += 1; torch._foreach_lerp_(ema, [p.detach() for p in P], min(.1, 10 / (step + 10)) if step < 1000 else .005)
        if step % 1000 == 0: print(step, round(float(px), 4), round(float(rd), 4), flush=True)
    with torch.no_grad():
        for p, v in zip(P, ema): p.copy_(v)
        V = np.mean([[float(v) for v in loss(i, False)] for i in va.split(16)], 0); print(f"held-out pages: pixels {V[0]:.4f} (untouched {V[3]:.4f})  reader {V[1]:.4f} (untouched {V[2]:.4f})")
    eye, net = eye.cpu().eval(), net.cpu().eval(); v = torch.zeros(2, 1, 32, 264); W = {1: "n", 3: "w"}
    torch.onnx.export(eye, torch.zeros(2, 1, 32, WW), str(ROOT / f"onnx/lens_eye_{kind}_{seed}.onnx"), input_names=["x"], output_names=["k"], dynamic_axes={"x": {0: "n"}, "k": {0: "n"}}, dynamo=False)
    torch.onnx.export(net, (v, v, torch.ones(2, 1), torch.zeros(2, 64)), str(ROOT / f"onnx/lens_{kind}_{seed}.onnx"), input_names=["y", "x", "t", "k"], output_names=["o"], dynamic_axes={"y": {0: "n", 3: "w"}, "x": {0: "n", 3: "w"}, "t": {0: "n"}, "k": {0: "n"}, "o": {0: "n", 3: "w"}}, dynamo=False); print("LENSTRAIN", kind, seed, step)


class Lens:
    def __init__(s, name): from bench import sess; s.e, s.n, s.diff = sess(f"lens_eye_{name}"), sess(f"lens_{name}"), name.startswith("diff")

    def code(s, S):
        """S: strips of the page, any width. Eight of them spread over it."""
        S = [S[i] for i in np.unique(np.linspace(0, len(S) - 1, NC).astype(int))]; x = np.stack([np.pad(v[:, :WW], ((0, 0), (0, max(0, WW - v.shape[1]))), constant_values=float(np.median(v[[0, -1]]))) for v in S])[:, None]
        return s.e.run(None, {"x": x.astype(np.float32)})[0].mean(0, keepdims=True)

    def draw(s, y, k, steps=1):
        f = lambda x, t: s.n.run(None, {"y": y, "x": x, "t": np.full((1, 1), t, np.float32), "k": k})[0]
        if not s.diff: return f(y, 1.)
        z = np.random.default_rng(y.shape[3]).normal(size=y.shape).astype(np.float32); x = y + SIG * z; T = np.linspace(1, 0, steps + 1)
        for t, u in zip(T[:-1], T[1:]):
            c = f(x, t)
            if u == 0: return c
            z = (x - (1 - t) * c - t * y) / (SIG * t); x = ((1 - u) * c + u * y + SIG * u * z).astype(np.float32)


def job(a):
    import cv2; cv2.setNumThreads(1)
    import move3 as M3
    import realshake as W
    from many_ocr import engine as E
    s, lo, how = a; r = E.Reader("fast"); L = {n: Lens(n) for n in ARMS}; out = []
    if s == "wild": P = [(W.picture(f), w, i) for i, (f, w) in list(enumerate(W.files("train")))[lo:lo + 40:4]]
    else: P = [(im, w, lo + i) for i, (im, w, *_) in enumerate(M3.pictures(s, lo, ""))]
    prev = {}
    for im, w, i in P:
        if how == "third": im = cv2.resize(im, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA); im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)
        g = E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY)); B = E.detect(r.det, g); low = [tall(b) < LOW for b in B]; o = dict(set=s, i=i, how=how, words=w, low=sum(low), n=len(B), rows=[int(v) for v in E.rows(B)], x=[float(b[:, 0].min()) for b in B]); T = {"none": []}; X = [E.cut(g, b, *E.CUTS[0]) for b in B]
        go = lambda x: None if x is None else (lambda v: (v[0], float(v[1])))(r.m[0](x)); T["none"] = [go(x) for x in X]; S = [v for b, k in zip(B, low) if k and (v := strip(g, b)) is not None]
        if S:
            for n, l in L.items():
                k = l.code(S); other = prev.get(n, np.zeros_like(k)); t = n[:-2]; arms = [("plain", k, 1), ("plain other", other, 1)] if t == "plain" else [("diff3", k, 3), ("diff1", k, 1), ("diff3 other", other, 3)]
                for nm, c, st in arms: T[f"{nm}|{n[-1]}"] = [q if x is None or not m else go(l.draw(x, c, st)) for x, m, q in zip(X, low, T["none"])]
                prev[n] = k
        o["read"] = T; out.append(o)
    return out


def show(f):
    import realshake as W
    from field import f1, score
    R = json.load(open(f, encoding="utf-8")); K = [f"{a}|{s}" for a in ("diff3", "diff1", "plain", "diff3 other", "plain other") for s in (0, 1)]; A = ["none", "diff3", "diff1", "plain", "diff3 other", "plain other"]
    G = {"THIRD": lambda r: r["how"] == "third", "third srd": lambda r: r["how"] == "third" and r["set"] == "srd", "third cord": lambda r: r["how"] == "third" and r["set"] == "big", "WILD small": lambda r: r["set"] == "wild" and 2 * r["low"] > r["n"], "srd": lambda r: r["set"] == "srd" and not r["how"], "cord800": lambda r: r["set"] == "big" and not r["how"], "sroie60": lambda r: r["set"] == "val" and r["i"] < 60}
    for g, ok in G.items():
        P = [r for r in R if ok(r)]; w = g.startswith("WILD"); u = (lambda x: x.upper()) if g == "sroie60" else (lambda x: x)
        if w: V = {k: W.score(P, lambda r, k=k: W.printed(r, r["read"].get(k, r["read"]["none"]))) for k in ["none", *K]}; m = W.found
        else: V = {k: score([[u(x) for x in r["words"]] for r in P], [[u(q[0]) for q in r["read"].get(k, r["read"]["none"]) if q and q[0] and q[1] > -.2] for r in P]) for k in ["none", *K]}; m = f1
        b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); M = {a: ([a] if a == "none" else [f"{a}|0", f"{a}|1"]) for a in A}; e = {a: np.mean([m(V[k]) for k in v]) for a, v in M.items()}; q = {a: np.mean([m(V[k], b) for k in v], 0) for a, v in M.items()}
        print(f"{g:11s}{len(P):4d} pictures, lines under {LOW} px {sum(r['low'] for r in P)} of {sum(r['n'] for r in P)}  " + "  ".join(f"{a} {e[a]:.2f}" for a in A) + "  seeds " + " ".join(f"{k} {m(V[k]):.2f}" for k in K[:6]))
        print("      " + "  ".join(f"{x} - {y} {e[x] - e[y]:+.2f}+-{(q[x] - q[y]).std():.2f}" for x, y in (("diff3", "plain"), ("diff3", "diff1"), ("diff3", "diff3 other"), ("plain", "plain other"), ("diff3", "none"), ("plain", "none"))))
    print("LENSSHOW")


def ms():
    import cv2; cv2.setNumThreads(1)
    import page_exam as e
    from many_ocr import engine as E
    e.pin(); r = E.Reader("fast"); D, P = Lens("diff_0"), Lens("plain_0"); import move3 as M3; t = {k: [] for k in ("read", "code", "plain", "diff3")}
    for im, *_ in list(M3.pictures("big", 0, ""))[:12]:
        im = cv2.resize(im, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA); g = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY); B = E.detect(r.det, g); X = [x for b in B if (x := E.cut(g, b, *E.CUTS[0])) is not None]; S = [v for b in B if (v := strip(g, b)) is not None]
        if not S: continue
        q = time.perf_counter(); k = P.code(S); t["code"].append(time.perf_counter() - q)
        for x in X:
            for n, f in (("read", lambda: r.m[0](x)), ("plain", lambda: P.draw(x, k)), ("diff3", lambda: D.draw(x, k, 3))): q = time.perf_counter(); f(); t[n].append(time.perf_counter() - q)
    print("median ms: " + "  ".join(f"{k} {1000 * np.median(v):.2f}" for k, v in t.items()) + "  (code once a page, the rest per line)"); print("LENSMS")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "data":
        import move2 as M2
        with Pool(8) as p: R = p.map(data_job, M2.sources(), chunksize=1)
        X, Y = (np.concatenate([r[k] for r in R]) for k in (0, 1)); np.savez(ROOT / "lens_data.npz", X=X, Y=Y); print("LENSDATA", X.shape)
    elif what == "train": train(sys.argv[2], int(sys.argv[3]))
    elif what == "read":
        import move3 as M3
        J = [(*j, "third") for j in M3.HURT] + [("wild", i, "") for i in range(0, 1267, 40)] + [("srd", i, "") for i in range(0, 193, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 60, 20)]
        with Pool(8) as p: R = [x for v in p.map(job, J, chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("LENSREAD", len(R))
    elif what == "show": show(sys.argv[2])
    else: ms()
