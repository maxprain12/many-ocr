"""H105: one net that measures on the whole page what went wrong with the camera, movement OR focus, and undoes it before reading (move2.py did the movement alone).
Also the step from experiment to version: both modes of the package, rivals on the same pictures, milliseconds.
  python tools/run.py move3 data | train | tune | read OUT | show OUT REF | ms        rivals OUT (.venv-ref)

Written before looking (24-12). Damages: "hand" (move.py) and "focus" = a disc of light, radius 1.5 to 4.5 px per 1000 of the picture, noise, JPEG 85; on receipts
129-193 of srd and the first 200 CORD validation receipts. The hand pictures are those of move2.py: seen, so for them only the comparison with move2 is new.
Arms, fast mode: none, own, other, each, move2 (its net, movement only), true. Accurate mode (many-ocr-16): none, own.
DECIDES focus: own - each and own - other on focus at 2 standard errors. ADOPT the joint net: own - none on focus at 3 in both modes; own - move2 on hand not below -1;
srd, CORD 800, SROIE validation none below -0.3 in both modes. If focus fails and hand holds, the candidate for many-ocr-17 is move2 alone. Either takes ONE exam later:
the exam receipts, clean and shaken by a hand, and spoiled as in exam16.py. The damages are ours; how much of this survives in truly shaken photographs is not known."""
import io, json, math, sys, time
from multiprocessing import Pool

import numpy as np

import move as M
import move2 as M2
from move import NP, PH, PW, ROOT, camera, crop, hand, line_kernel, patches, scale, undo

G = np.exp(np.linspace(math.log(.9), math.log(5), 8)); GS = float(np.log(G[1] / G[0])); NM = 1 + M2.A * len(M2.S)


def disc(r):
    n = int(math.ceil(r)) + 1; y, x = np.mgrid[-n:n + 1, -n:n + 1]; k = np.clip(r + .5 - np.hypot(x, y), 0, 1).astype(np.float32); return k / k.sum()


def bell(s):
    n = int(math.ceil(3 * s)); y, x = np.mgrid[-n:n + 1, -n:n + 1]; k = np.exp(-(x * x + y * y) / (2 * s * s)).astype(np.float32); return k / k.sum()


def focus(a, seed):
    """-> picture, radius in its own pixels"""
    import cv2
    r = np.random.default_rng(2000 + seed); R = r.uniform(1.5, 4.5) * max(a.shape[:2]) / 1000; return camera(cv2.filter2D(a, -1, disc(R)), r, 3, 85), R


def target(t, L, g):
    """g: blur as the sigma of a bell (a disc of radius r counts as r / 2)"""
    y = np.zeros(NM + len(G), np.float32)
    if g >= .8: h = np.exp(-(np.log(G) - math.log(g)) ** 2 / (2 * (.6 * GS) ** 2)); y[NM:] = h / h.sum()
    else: y[:NM] = M2.target(t, L)
    return y


def own(l):
    """-> None, ("move", direction, length) or ("focus", sigma)"""
    p = np.exp(l - l.max()); p /= p.sum(); m, f = p[1:NM].sum(), p[NM:].sum()
    if p[0] > .5 or p[0] > max(m, f): return None
    if m >= f: q = l[:NM].copy(); q[0] = -99; v = M2.peaks(q)[0]; return ("move", *v)
    w = p[NM:]; i = int(w.argmax()); I = [k for k in (i - 1, i, i + 1) if 0 <= k < len(G)]; return "focus", math.exp(float((w[I] * np.log(G[I])).sum() / w[I].sum()))


def kernel(c): return line_kernel(c[1], c[2]) if c[0] == "move" else bell(c[1]) if c[0] == "focus" else disc(c[1])


def data_job(a):
    import cv2, zipfile, zlib; cv2.setNumThreads(1)
    from itertools import islice
    from PIL import Image, ImageOps
    from bench import sess
    from many_ocr.engine import detect
    from pages import rows
    s, what = a; d = sess("det2"); X, Y, C = [], [], []
    if s == "sroie": F = (io.BytesIO(r["image"]["bytes"]) for r in islice(rows("sroie/train.parquet", what), min(16, 566 - what))); r = np.random.default_rng(9000 + what)
    else: Z = zipfile.ZipFile(ROOT.parent / "coru-raw/receipt_val.zip"); F = (io.BytesIO(Z.read(n)) for n in what); r = np.random.default_rng(zlib.crc32(what[0].encode()) + 9)
    for f in F:
        try: im = ImageOps.exif_transpose(Image.open(f)).convert("L"); im.thumbnail((2600, 2600), Image.BILINEAR); g = np.asarray(im)
        except Exception: continue
        B = detect(d, g)
        if len(B) < 5: continue
        z = scale(B)
        for _ in range(9):
            t = L = q = 0.; u, v = r.random(), g.astype(np.float32); e = float(np.exp(r.normal(0, .12)))
            if u < .5: t, L = r.uniform(0, math.pi), math.exp(r.uniform(math.log(2.2), math.log(19))); v = cv2.filter2D(v, -1, line_kernel(t, max(L / z, .5), r.uniform(-.15, .15), r.uniform(.4, 1.6, 5)))
            elif u < .75: q = math.exp(r.uniform(math.log(.5), math.log(5.5))); v = cv2.filter2D(v, -1, disc(2 * q / z)) if r.random() < .5 else cv2.GaussianBlur(v, (0, 0), q / z)
            elif u < .85: k = r.uniform(.4, .8); v = cv2.resize(cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)
            v = camera(v, r, r.uniform(0, 5), r.uniform(60, 97)) if r.random() < .85 else np.clip(v, 0, 255).astype(np.uint8)
            w = cv2.resize(v, None, fx=z * e, fy=z * e, interpolation=cv2.INTER_AREA if z * e < 1 else cv2.INTER_LINEAR); X.append(np.clip(patches(w, B * z * e, r) * 32, -127, 127).astype(np.int8)); Y.append((t, L * e, q * e)); C.append(s == "coru")
    return np.array(X, np.int8).reshape(-1, NP, PH, PW), np.array(Y, np.float32).reshape(-1, 3), np.array(C, bool)


def net():
    import torch.nn as nn
    n = M2.net(); n[-1] = nn.Linear(256, NM + len(G)); return n


def train(minutes=14.):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(2); z = np.load(ROOT / "move3_data.npz"); X, Y = torch.from_numpy(z["X"]), z["Y"]; T = torch.from_numpy(np.stack([target(*y) for y in Y])); U = torch.from_numpy(np.stack([target(-t, l, g) for t, l, g in Y]))
    hold = np.arange(len(Y)) // 9 % 12 == 0; tr, va = torch.from_numpy(np.flatnonzero(~hold)), np.flatnonzero(hold); m = net().cuda(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); t0 = time.time(); step = 0; print("pages", len(tr), len(va), "parameters", sum(p.numel() for p in m.parameters()), flush=True)
    while (e := (time.time() - t0) / (60 * minutes)) < 1:
        for g in o.param_groups: g["lr"] = 2e-3 * min(1, step / 300) * (.02 + .98 * .5 * (1 + math.cos(math.pi * e)))
        i = tr[torch.randint(len(tr), (40,))]; k = [1, 2, 4, 8, 12][torch.randint(5, (1,)).item()]; x = X[i][:, torch.randperm(NP)[:k]].cuda().float() / 32; y = (U if step % 2 else T)[i].cuda()
        if step % 2: x = x.flip(-1)
        if step % 4 > 1: x = x.flip(-1, -2)
        with torch.autocast("cuda"): l = m(x.reshape(-1, 1, PH, PW))
        l = l.float().reshape(len(i), k, -1).mean(1); loss = -(y * F.log_softmax(l, -1)).sum(-1).mean(); o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); step += 1
        if step % 2000 == 0: print(step, round(float(loss), 3), flush=True)
    m.eval()
    with torch.inference_mode(): P = torch.cat([m(X[j].cuda().float().reshape(-1, 1, PH, PW) / 32).reshape(len(j), NP, -1).cpu() for j in torch.from_numpy(va).split(32)]).numpy().mean(1)
    g = [own(q) for q in P]; was = ["focus" if q >= .8 else "move" if l >= M2.STILL else "still" for t, l, q in Y[va]]; now = [v[0] if v else "still" for v in g]
    for a in ("still", "move", "focus"): n = was.count(a); print(f"was {a} ({n}): " + "  ".join(f"called {b} {100 * sum(x == a and y == b for x, y in zip(was, now)) / n:.1f}%" for b in ("still", "move", "focus")))
    E = [abs(math.log(v[1] / y[2])) for v, y, w in zip(g, Y[va], was) if w == "focus" and v and v[0] == "focus"]; print(f"focus error median {100 * np.median(E):.0f}% p90 {100 * np.quantile(E, .9):.0f}%")
    torch.save(m.state_dict(), ROOT / "ckpt/move3.pt"); torch.onnx.export(m.cpu(), torch.zeros(2, 1, PH, PW), str(ROOT / "onnx/move3.onnx"), input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, dynamo=False); print("MOVE3TRAIN", step)


class Page:
    def __init__(s, E, det, mv, old, im):
        import cv2
        s.E = E; s.g = E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY)); s.B = E.detect(det, s.g); s.z = scale(s.B) if len(s.B) else 1.; s.done = {}; s.own = s.first = None; s.each = []
        if not len(s.B): return
        s.w = cv2.resize(s.g, None, fx=s.z, fy=s.z, interpolation=cv2.INTER_AREA if s.z < 1 else cv2.INTER_LINEAR); I = range(len(s.B)) if old else np.unique(np.linspace(0, len(s.B) - 1, 24).astype(int))      # the product looks at 24 lines at most
        x = np.stack([crop(s.w, int(b[:, 0].mean() - PW / 2), int(b[:, 1].mean() - PH / 2)) for b in s.B[I] * s.z])[:, None].astype(np.float32); l = mv.run(None, {"x": x})[0]; s.own = own(l[np.unique(np.linspace(0, len(l) - 1, 24).astype(int))].mean(0))
        if old: s.each = [own(v) for v in l]; v = M2.peaks(old.run(None, {"x": x})[0].mean(0))[0]; s.first = ("move", *v) if v else None

    def at(s, c, const):
        if (c, const) not in s.done: s.done[c, const] = undo(s.w, kernel(c), const)
        return s.done[c, const]

    def read(s, r, c, const):
        o = []
        for i, b in enumerate(s.B):
            k = c[i] if isinstance(c, list) else c; v = r.line(s.g, b) if k is None else r.line(s.at(k, const), b * s.z)
            if v and v[1] > s.E.DROP and v[0]: o.append(v[0])
        return o


def pictures(s, lo, how):
    """-> [(picture, words, name, what was done to it: (kind, ...) in its own pixels)]"""
    if s in ("srd", "wear"):
        from field import files, pictures as pics, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f) for f, _, im in pics(s, lo, "as it is")]
    elif s == "big": import cordbig; P = [(im, w, str(lo + i)) for i, (im, w, _) in enumerate(cordbig.chunk(lo))]
    else:
        from pages import pages; P = [(im, y["words"], str(lo + i)) for i, (_, im, y) in enumerate(pages("val")[lo:lo + 20])]
    for i, (im, w, f) in enumerate(P):
        if how == "hand": v, t, L = hand(im, lo + i + 5000); yield v, w, f, ("move", t, L)
        elif how == "focus": v, R = focus(im, lo + i + 5000); yield v, w, f, ("disc", R)
        else: yield im, w, f, None


HURT = [("srd", i) for i in range(128, 193, 8)] + [("big", i) for i in range(0, 200, 20)]


def job(a):
    import cv2; cv2.setNumThreads(1)
    from bench import sess
    from many_ocr import engine as E
    s, lo, how, C = a; r, acc = E.Reader("fast"), E.Reader("accurate"); mv, old = sess("move3"), sess("move2"); P = list(pictures(s, lo, how)); Q = [Page(E, r.det, mv, old, p[0]) for p in P]; out = []
    for i, ((_, w, f, t), p) in enumerate(zip(P, Q)):
        T = {"none": p.read(r, None, 0)}; t = t and (*t[:-1], t[-1] * p.z)
        for c in C:
            z = "" if len(C) == 1 else f"@{c}"; T["own" + z] = p.read(r, p.own, c)
            if len(C) == 1: T["other"] = p.read(r, Q[i - 1].own, c); T["each"] = p.read(r, p.each, c); T["move2"] = p.read(r, p.first, c); T["accurate none"] = p.read(acc, None, 0); T["accurate own"] = p.read(acc, p.own, c)
            if t: T["true" + z] = p.read(r, t, c)
        out.append(dict(set=s, i=lo + i, file=f, how=how, words=w, read=T, own=p.own, true=t))
    return out


def rival_job(a):
    import ctypes
    from field import engines
    E = engines(False); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << 20) - 1))
    return [dict(set=a[0], i=a[1] + i, how=a[2], read={n: e(im) for n, e in E.items()}) for i, (im, *_) in enumerate(pictures(*a))]


def ms():
    """Whole package reads, with and without the measuring and undoing, in turns. One pinned core, machine idle."""
    import cv2; cv2.setNumThreads(1)
    import page_exam as e
    from bench import sess
    from many_ocr import engine as E
    e.pin(); mv = sess("move3"); c = json.loads((ROOT / "move3_const.json").read_text()); P = {h: [p[0] for lo in range(128, 193, 8) for p in pictures("srd", lo, h)][::2] for h in ("", "hand")}
    def f(r, im, on):
        if on: p = Page(E, r.det, mv, None, im); return p.read(r, p.own, c)
        g = E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY)); return [r.line(g, b) for b in E.detect(r.det, g)]
    for m in ("fast", "accurate"):
        r = E.Reader(m); f(r, P[""][0], True)
        for h, V in P.items():
            t = {False: [], True: []}
            for i, im in enumerate(V):
                for on in (False, True)[::1 if i % 2 else -1]: q = time.perf_counter(); f(r, im, on); t[on].append(1000 * (time.perf_counter() - q))
            print(f"{m} {h or 'as it is'}: without {np.median(t[False]):.0f} ms, with {np.median(t[True]):.0f} ms, median of the difference {np.median(np.array(t[True]) - t[False]):+.0f}, pictures {len(V)}", flush=True)
    print("MOVE3MS")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "data":
        with Pool(8) as p: R = p.map(data_job, M2.sources(), chunksize=1)
        X, Y, C = (np.concatenate([r[k] for r in R]) for k in range(3)); np.savez(ROOT / "move3_data.npz", X=X, Y=Y, C=C); print("MOVE3DATA", X.shape)
    elif what == "train": train()
    elif what == "tune":
        from field import f1, score
        C = (.01, .02, .04)
        with Pool(8) as p: R = [x for v in p.map(job, [("wear", i, h, C) for h in ("hand", "focus") for i in range(0, 64, 8)], chunksize=1) for x in v]
        F = {k: f1(score([r["words"] for r in R], [r["read"][k] for r in R])) for k in R[0]["read"]}; print({k: round(float(v), 2) for k, v in F.items()}); b = max(C, key=lambda c: F[f"own@{c}"]); (ROOT / "move3_const.json").write_text(json.dumps(b)); print("MOVE3TUNE", b)
    elif what == "read":
        c = (json.loads((ROOT / "move3_const.json").read_text()),); J = [(*j, h, c) for h in ("hand", "focus") for j in HURT] + [("srd", i, "", c) for i in range(0, 193, 8)] + [("big", i, "", c) for i in range(0, 800, 20)] + [("val", i, "", c) for i in range(0, 160, 20)]
        with Pool(8) as p: R = [x for v in p.map(job, J, chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("MOVE3READ", len(R))
    elif what == "rivals":
        with Pool(8) as p: R = [x for v in p.map(rival_job, [(*j, h) for h in ("hand", "focus") for j in HURT], chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("MOVE3RIVALS", len(R))
    elif what == "ms": ms()
    else:
        from field import f1, score
        R = json.load(open(sys.argv[2], encoding="utf-8")); B = {(r["set"], r["i"], r["how"]): r["read"] for r in json.load(open(sys.argv[3], encoding="utf-8"))} if len(sys.argv) > 3 else {}
        for g, ok in {"HAND": lambda r: r["how"] == "hand", "FOCUS": lambda r: r["how"] == "focus", "srd": lambda r: r["set"] == "srd" and not r["how"], "cord800": lambda r: r["set"] == "big" and not r["how"], "sroie60": lambda r: r["set"] == "val" and r["i"] < 60}.items():
            P = [r for r in R if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x)
            for r in P: r["read"].update(B.get((r["set"], r["i"], r["how"]), {}))
            V = {k: score([u(r["words"]) for r in P], [u(r["read"][k]) for r in P]) for k in P[0]["read"]}; b = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
            d = lambda x, y: f"{x} - {y} {f1(V[x]) - f1(V[y]):+.2f}+-{(f1(V[x], b) - f1(V[y], b)).std():.2f}"; n = [v[0] if (v := r["own"]) else "still" for r in P]
            print(f"{g:8s}{len(P):4d}  " + "  ".join(f"{k} {f1(v):.2f}" for k, v in V.items())); print("      " + "  ".join(d(x, y) for x, y in (("own", "none"), ("own", "each"), ("own", "other"), ("own", "move2"), ("accurate own", "accurate none"), ("accurate own", "PP-OCRv6 small"), ("own", "PP-OCRv6 small"), ("true", "none")) if x in V and y in V) + "  called " + str({k: n.count(k) for k in ("still", "move", "focus")}))
        print("MOVE3SHOW")
