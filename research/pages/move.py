"""H103: undo the shake of the hand BEFORE reading. One movement of the camera blurs every line of the picture in the same way, so the whole page is the instrument:
a tiny net looks at patches of text from all over it, their opinions are averaged, and the page is deconvolved (Wiener) with the movement they agree on.
Readers untouched. No text label is used.
  python tools/run.py move data                    patches of SROIE training scans and CORU photographs, moved by us (CPU, 8 processes)      -> move_data.npz
  python tools/run.py move train                   the net (GPU)                                                                          -> onnx/move.onnx
  python tools/run.py move tune                    noise constant of the deconvolution, on the FIRST 64 receipts of srd (field.py "wear", already seen)
  python tools/run.py move read OUT                wear2 shaken, srd, 800 CORD validation receipts, validation pages; "fast" mode
  python tools/run.py move show OUT

Written before looking (24-12). Two damages: "shake" = the straight, noiseless one of field.py (undoing it is unrealistically easy), and "hand" = a curved path at
uneven speed, then sensor noise and JPEG 85. "hand" decides.
Arms: none; own (the page's movement); other (the movement measured on another picture of the same set and damage); each (every line measures its own: same net, one
patch place); true (the movement we applied, straight part: the ceiling, only where there is one).
DECIDES: own - other and own - each on hand, both at 2 standard errors. ADOPT: own - none on hand at 3, and srd, CORD 800 and SROIE validation none below -0.3.
If it fails: look at "true". If the ceiling is low too, undoing is closed; if it is high, the net is the problem and gets one more try."""
import io, json, math, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; NA, LS = 12, (4., 6., 8.5, 12., 16.); EDGE = (3., 5., 7.2, 10., 14., 19.); PH, PW, NP = 64, 192, 12


def line_kernel(t, L, bend=0., rough=None):
    """Path of the camera as a kernel. t: direction in the picture (x right, y down); L: length in pixels; bend: sagitta; rough: random speed."""
    n = 400; u = np.linspace(-.5, .5, n); w = np.ones(n) if rough is None else np.interp(u, np.linspace(-.5, .5, len(rough)), rough)
    x, y = L * u, bend * L * (4 * u * u - 1 / 3); px, py = x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t); r = int(math.ceil(max(np.abs(px).max(), np.abs(py).max()))) + 1; K = np.zeros((2 * r + 1,) * 2, np.float32)
    fx, fy = np.floor(px).astype(int), np.floor(py).astype(int); ax, ay = px - fx, py - fy
    for dx, dy, v in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)): np.add.at(K, (fy + dy + r, fx + dx + r), v * w)
    return K / K.sum()


def camera(a, r, sigma, q):
    import cv2
    a = np.clip(a.astype(np.float32) + r.normal(0, sigma, a.shape), 0, 255).astype(np.uint8); return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], 0 if a.ndim == 2 else 1)


def hand(a, seed):
    """-> picture, direction, length in its own pixels"""
    import cv2
    r = np.random.default_rng(1000 + seed); k = max(a.shape[:2]) / 1000; t, L = r.uniform(0, math.pi), r.uniform(4, 9) * k; return camera(cv2.filter2D(a, -1, line_kernel(t, L, r.uniform(-.15, .15), r.uniform(.4, 1.6, 5))), r, 3, 85), t, L


def scale(B): return 32 / max(4., float(np.median([(np.linalg.norm(b[3] - b[0]) + np.linalg.norm(b[2] - b[1])) / 2 for b in B])) * .84)


def patches(g, B, r, n=NP):
    """g: page already at 32 pixels a line, B: its boxes. n patches centred on text, spread over the page, each flattened to its own contrast."""
    o = []
    for i in r.permutation(len(B))[:n] if len(B) >= n else r.integers(0, len(B), n):
        c = B[i].mean(0); w = max(0, np.ptp(B[i][:, 0]) - PW); x = int(c[0] + r.uniform(-.5, .5) * w - PW / 2); y = int(c[1] - PH / 2); o.append(crop(g, x, y))
    return np.stack(o)


def crop(g, x, y):
    yy, xx = np.clip(np.arange(y, y + PH), 0, g.shape[0] - 1), np.clip(np.arange(x, x + PW), 0, g.shape[1] - 1); p = g[yy[:, None], xx[None]].astype(np.float32); return (p - p.mean()) / max(p.std(), 4.)


def label(t, L): return 0 if L < EDGE[0] else 1 + int(np.searchsorted(EDGE[1:-1], L)) * NA + int(round((t % math.pi) / math.pi * NA)) % NA
def meaning(c): return None if c == 0 else (((c - 1) % NA) * math.pi / NA, LS[(c - 1) // NA])


def sources():
    import zipfile
    import pyarrow.parquet as pq
    n = pq.ParquetFile(ROOT / "data/real/sroie/train.parquet").metadata.num_rows - 60; J = [("sroie", i) for i in range(0, n, 16)]
    z = ROOT.parent / "coru-raw/receipt_val.zip"; N = [x for x in sorted(zipfile.ZipFile(z).namelist()) if x.lower().endswith((".jpg", ".jpeg", ".png"))]; r = np.random.default_rng(0); N = [N[i] for i in sorted(r.permutation(len(N))[:900])]
    return J + [("coru", N[i:i + 16]) for i in range(0, len(N), 16)]


def data_job(a):
    import cv2, zipfile; cv2.setNumThreads(1)
    from PIL import Image, ImageOps
    from bench import sess
    from many_ocr.engine import detect
    s, what = a; d = sess("det2"); X, Y, S = [], [], []
    if s == "sroie":
        from pages import rows
        from itertools import islice
        F = (io.BytesIO(r["image"]["bytes"]) for r in islice(rows("sroie/train.parquet", what), min(16, 566 - what if what + 16 > 566 else 16)))
    else: Z = zipfile.ZipFile(ROOT.parent / "coru-raw/receipt_val.zip"); F = (io.BytesIO(Z.read(n)) for n in what)
    r = np.random.default_rng(what if s == "sroie" else __import__("zlib").crc32(what[0].encode()))
    for f in F:
        try: im = ImageOps.exif_transpose(Image.open(f)).convert("L"); im.thumbnail((2600, 2600), Image.BILINEAR); g = np.asarray(im)
        except Exception: continue
        B = detect(d, g)
        if len(B) < 5: continue
        z = scale(B); g0 = g
        for _ in range(8):
            y, u, v = 0, r.random(), g0.astype(np.float32)
            if u < .65: t, L = r.uniform(0, math.pi), math.exp(r.uniform(math.log(2.2), math.log(18))); y = label(t, L); v = cv2.filter2D(v, -1, line_kernel(t, max(L / z, .5), r.uniform(-.15, .15), r.uniform(.4, 1.6, 5)))
            elif u < .8: v = cv2.GaussianBlur(v, (0, 0), r.uniform(.5, 4) / z)
            elif u < .9: k = r.uniform(.3, .8); v = cv2.resize(cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)
            v = camera(v, r, r.uniform(0, 5), r.uniform(60, 97)) if r.random() < .85 else np.clip(v, 0, 255).astype(np.uint8)
            e = float(np.exp(r.normal(0, .12))); w = cv2.resize(v, None, fx=z * e, fy=z * e, interpolation=cv2.INTER_AREA if z * e < 1 else cv2.INTER_LINEAR)
            if y: y = label(t, L * e)
            X.append(np.clip(patches(w, B * z * e, r) * 32, -127, 127).astype(np.int8)); Y.append(y); S.append(s == "coru")
    return np.array(X, np.int8).reshape(-1, NP, PH, PW), np.array(Y, np.int64), np.array(S, bool)


def net():
    import torch.nn as nn
    c = lambda i, o, k, s: nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())
    return nn.Sequential(c(1, 24, 7, 1), c(24, 32, 5, 2), c(32, 48, 3, 2), c(48, 64, 3, 2), c(64, 96, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, 1 + NA * len(LS)))


def train(minutes=8.):
    import time, torch
    import torch.nn.functional as F
    torch.manual_seed(0); z = np.load(ROOT / "move_data.npz"); X, Y = torch.from_numpy(z["X"]), torch.from_numpy(z["Y"]); n = len(Y); I = np.arange(n) // 8; hold = torch.from_numpy(I % 12 == 0); tr, va = torch.nonzero(~hold)[:, 0], torch.nonzero(hold)[:, 0]
    m = net().cuda(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); t0 = time.time(); step = 0; print("pages", len(tr), len(va), "still", float((Y == 0).float().mean()), "parameters", sum(p.numel() for p in m.parameters()), flush=True)
    # soft targets: neighbours in direction and length share part of the credit
    C = 1 + NA * len(LS); T = torch.eye(C) * .8
    for c in range(1, C):
        a, l = (c - 1) % NA, (c - 1) // NA; N = [1 + l * NA + (a + e) % NA for e in (-1, 1)] + [1 + k * NA + a for k in (l - 1, l + 1) if 0 <= k < len(LS)]
        for k in N: T[c, k] += .2 / len(N)
    T[0, 0] = 1.; T = T.cuda()
    while (e := (time.time() - t0) / (60 * minutes)) < 1:
        for g in o.param_groups: g["lr"] = 2e-3 * min(1, step / 300) * (.02 + .98 * .5 * (1 + math.cos(math.pi * e)))
        i = tr[torch.randint(len(tr), (48,))]; k = [1, 2, 4, 8, 12][torch.randint(5, (1,)).item()]; x = X[i][:, torch.randperm(NP)[:k]].cuda().float() / 32; y = Y[i].cuda()
        # turning a patch upside down keeps the movement; a mirror turns the direction round
        if step % 2: x = x.flip(-1); q = y > 0; y = torch.where(q, 1 + (y - 1) // NA * NA + (NA - (y - 1) % NA) % NA, y)
        if step % 4 > 1: x = x.flip(-1, -2)
        with torch.autocast("cuda"): l = m(x.reshape(-1, 1, PH, PW))
        l = l.float().reshape(48, k, -1).mean(1); loss = -(T[y] * F.log_softmax(l, -1)).sum(-1).mean(); o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); step += 1
        if step % 2000 == 0: print(step, round(float(loss), 3), flush=True)
    m.eval()
    with torch.inference_mode(): P = torch.cat([m(X[j].cuda().float().reshape(-1, 1, PH, PW) / 32).reshape(len(j), NP, -1).cpu() for j in va.split(32)])
    y = Y[va].numpy(); one, all_ = P[:, 0].argmax(-1).numpy(), P.mean(1).argmax(-1).numpy(); s = z["S"][va.numpy()]
    for n_, p in (("one patch", one), ("twelve patches", all_)):
        q = (y > 0) & (p > 0); da = np.abs((y[q] - 1) % NA - (p[q] - 1) % NA); da = np.minimum(da, NA - da); dl = np.abs((y[q] - 1) // NA - (p[q] - 1) // NA)
        print(f"{n_}: still pictures called moved {100 * (p[y == 0] > 0).mean():.1f}% (photographs {100 * (p[(y == 0) & s] > 0).mean():.1f}%)   moved ones missed {100 * (p[y > 0] == 0).mean():.1f}%   direction within 15 degrees {100 * (da <= 1).mean():.1f}%   length within one step {100 * (dl <= 1).mean():.1f}%")
    torch.save(m.state_dict(), ROOT / "ckpt/move.pt"); torch.onnx.export(m.cpu(), torch.zeros(2, 1, PH, PW), str(ROOT / "onnx/move.onnx"), input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, dynamo=False); print("MOVETRAIN", step)


def undo(g, k, c):
    """Wiener filter; the borders are mirrored so that they do not ring."""
    import cv2
    p = 32; a = cv2.copyMakeBorder(g, p, p, p, p, cv2.BORDER_REFLECT_101).astype(np.float32); H, W = (cv2.getOptimalDFTSize(v) for v in a.shape); a = cv2.copyMakeBorder(a, 0, H - a.shape[0], 0, W - a.shape[1], cv2.BORDER_REFLECT_101); m = a.mean()
    K = np.zeros((H, W), np.float32); r = k.shape[0] // 2; K[:k.shape[0], :k.shape[1]] = k; K = np.fft.rfft2(np.roll(K, (-r, -r), (0, 1))); o = np.fft.irfft2(np.fft.rfft2(a - m) * np.conj(K) / (np.abs(K) ** 2 + c), (H, W)) * (1 + c) + m
    return np.clip(o[p:p + g.shape[0], p:p + g.shape[1]], 0, 255).astype(np.uint8)


class Page:
    """One picture: where its lines are, and what the net thinks of its movement."""
    def __init__(s, E, det, mv, im):
        import cv2
        s.g = E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY)); s.B = E.detect(det, s.g); s.z = scale(s.B) if len(s.B) else 1.; s.done = {}; s.p = None; s.E = E
        if not len(s.B): return
        s.w = cv2.resize(s.g, None, fx=s.z, fy=s.z, interpolation=cv2.INTER_AREA if s.z < 1 else cv2.INTER_LINEAR); C = s.B * s.z
        l = mv.run(None, {"x": np.stack([crop(s.w, int(b[:, 0].mean() - PW / 2), int(b[:, 1].mean() - PH / 2)) for b in C])[:, None].astype(np.float32)})[0]; s.each = [int(v) for v in l.argmax(-1)]; s.p = int(l.mean(0).argmax())

    def lines(s, c, const, true=None):
        """Strips of every line after undoing movement c (one class for all, or one per line). Still = the untouched path, pixel by pixel."""
        o = []
        for i, b in enumerate(s.B):
            k = c[i] if isinstance(c, list) else c
            if true is None and not k: o.append(s.E.cut(s.g, b, *s.E.CUTS[0])); continue
            if (k, const) not in s.done: t, L = true if true is not None else meaning(k); s.done[k, const] = undo(s.w, line_kernel(t, L), const)
            o.append(s.E.cut(s.done[k, const], b * s.z, *s.E.CUTS[0]))
        return [x for x in o if x is not None]


def spoiled(im, how, i):
    """-> picture, (direction, length) applied, or None"""
    from field import spoil
    if how == "hand": return hand(im, i)
    if how == "shake": k = max(im.shape[:2]) / 1000; n = max(3, int(7 * k)); return spoil(im, "shake", i), -math.radians(float(np.random.default_rng(i).uniform(0, 180))), n
    return im, None, None


def job(a):
    import cv2; cv2.setNumThreads(1)
    from bench import sess
    from many_ocr import engine as E
    s, lo, how, C = a; r = E.Reader("fast"); m = r.m[0]; mv = sess("move")
    if s in ("srd", "wear", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f) for f, _, im in pictures(s, lo, "as it is")]
    elif s == "big": import cordbig; P = [(im, w, str(lo + i)) for i, (im, w, _) in enumerate(cordbig.chunk(lo))]
    else:
        from pages import pages; P = [(im, y["words"], str(lo + i)) for i, (_, im, y) in enumerate(pages("val")[lo:lo + 20])]
    Q = []
    for i, (im, _, _) in enumerate(P): v, t, L = spoiled(im, how, lo + i); Q.append((Page(E, r.det, mv, v), t, L))
    out = []; say = lambda X: [t for t, q, *_ in (m(x) for x in X) if q > E.DROP]
    for i, ((_, w, f), (p, t, L)) in enumerate(zip(P, Q)):
        T = {"none": say(p.lines(0, 0))}
        for c in C:
            z = "" if len(C) == 1 else f"@{c}"; T["own" + z] = say(p.lines(p.p or 0, c))
            if len(C) == 1: T["other"] = say(p.lines(Q[i - 1][0].p or 0, c)); T["each"] = say(p.lines(p.each if len(p.B) else 0, c))
            if t is not None: T["true" + z] = say(p.lines("true", c, (t, L * p.z)))
        out.append(dict(set=s, file=f, how=how or s, words=w, read=T, own=p.p, true=None if t is None else label(t, L * p.z), size=max(p.g.shape)))
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "data":
        with Pool(8) as p: R = p.map(data_job, sources(), chunksize=1)
        X, Y, S = (np.concatenate([r[k] for r in R]) for k in range(3)); np.savez(ROOT / "move_data.npz", X=X, Y=Y, S=S); print("MOVEDATA", X.shape, "photographs", int(S.sum()))
    elif what == "train": train()
    elif what == "tune":
        from field import f1, score
        C = (.003, .01, .03, .1)
        with Pool(8) as p: R = [x for v in p.map(job, [("wear", i, "hand", C) for i in range(0, 64, 8)], chunksize=1) for x in v]
        F = {k: f1(score([r["words"] for r in R], [r["read"][k] for r in R])) for k in R[0]["read"]}; print({k: round(float(v), 2) for k, v in F.items()}); b = max(C, key=lambda c: F[f"own@{c}"]); (ROOT / "move_const.json").write_text(json.dumps(b)); print("MOVETUNE", b)
    elif what == "read":
        c = (json.loads((ROOT / "move_const.json").read_text()),); J = [("wear2", i, h, c) for h in ("hand", "shake") for i in range(0, 64, 8)] + [("srd", i, "", c) for i in range(0, 193, 8)] + [("big", i, "", c) for i in range(0, 800, 20)] + [("val", i, "", c) for i in range(0, 160, 20)]
        with Pool(8) as p: R = [x for v in p.map(job, J, chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("MOVEREAD", len(R))
    else:
        from field import f1, score
        R = json.load(open(sys.argv[2], encoding="utf-8"))
        for g, ok in {"hand": lambda r: r["how"] == "hand", "shake": lambda r: r["how"] == "shake", "srd": lambda r: r["set"] == "srd", "cord800": lambda r: r["set"] == "big", "sroie60": lambda r: r["set"] == "val" and int(r["file"]) < 60}.items():
            P = [r for r in R if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); V = {k: score([u(r["words"]) for r in P], [u(r["read"][k]) for r in P]) for k in P[0]["read"]}; b = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
            d = lambda x, y: f"{f1(V[x]) - f1(V[y]):+.2f}+-{(f1(V[x], b) - f1(V[y], b)).std():.2f}"
            print(f"{g:8s}{len(P):4d}  none {f1(V['none']):.2f}  " + "  ".join(f"{k} {d(k, 'none')}" for k in V if k != "none") + f"  | own - other {d('own', 'other')}  own - each {d('own', 'each')}  | pictures called moved {100 * np.mean([bool(r['own']) for r in P]):.0f}%")
        print("MOVESHOW")
