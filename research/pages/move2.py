"""H103, second and last try. move.py: with the movement measured right (39 of 64 pictures) undoing it gives +5.5 points; one step off in length or direction throws
it away. So the net now measures finer: 24 directions x 10 lengths instead of 12 x 5, and the answer is the average around the peak, not the peak.
  python tools/run.py move2 data | train | tune | read OUT | show OUT      (same steps as move.py; files move2_*)

Written before looking (24-12). Pictures that decide, none of them ever shaken by us before: "hand" on receipts 129-193 of srd and on the first 200 CORD validation
receipts of cordbig.py, together (265). wear2 hand is shown but was used to find the fault, so it does not decide.
Arms: none; own; other; each; true as in move.py; coarse = the first net on the same picture; pick = the first three peaks of the net, chosen by how sure the small
reader is on the eight longest lines.
DECIDES: own - each on hand at 2 standard errors: the page measures better than the line. ADOPT: own - none on hand at 3, and srd, CORD 800, SROIE validation none
below -0.3. pick replaces own only if it beats it by 2. If ADOPT fails, undoing the movement is closed."""
import io, json, math, sys
from multiprocessing import Pool

import numpy as np

import move as M
from move import NP, PH, PW, ROOT, camera, crop, hand, line_kernel, patches, scale, undo

A, S = 24, np.exp(np.linspace(math.log(3.2), math.log(18), 10)); STEP = float(np.log(S[1] / S[0])); STILL = 3.


def target(t, L):
    """Where the credit goes: a small hill around the true direction and length."""
    y = np.zeros(1 + A * len(S), np.float32)
    if L < STILL: y[0] = 1; return y
    a = (t % math.pi) / math.pi * A; d = np.abs(np.arange(A) - a); d = np.minimum(d, A - d); w = min(1., 6 / L) * 1.5       # the direction of a short path is less certain
    h = np.exp(-(np.log(S) - math.log(L)) ** 2 / (2 * (.6 * STEP) ** 2))[:, None] * np.exp(-d ** 2 / (2 * (.45 + .3 * w) ** 2))[None]; y[1:] = (h / h.sum()).ravel(); return y


def peaks(l, n=1):
    """log-probabilities of the page -> its n most likely movements, (direction, length) or None, each averaged around its peak"""
    p = np.exp(l - l.max()); p /= p.sum(); q = p[1:].reshape(len(S), A).copy(); o = []; still = p[0]
    if still > q.sum(): o.append(None)
    while len(o) < n:
        i, j = np.unravel_index(q.argmax(), q.shape); I = [k for k in (i - 1, i, i + 1) if 0 <= k < len(S)]; J = [(j + e) % A for e in (-1, 0, 1)]; w = q[np.ix_(I, J)]
        if w.sum() <= 0: break
        L = math.exp(float((w.sum(1) * np.log(S[I])).sum() / w.sum())); o.append((float((j + (w.sum(0) * [-1, 0, 1]).sum() / w.sum()) * math.pi / A), L)); q[np.ix_(I, J)] = 0
    if n > 1 and still <= p[1:].sum() and None not in o: o = o[:n - 1] + [None]
    return o[:n]


def sources():
    import zipfile
    import pyarrow.parquet as pq
    n = pq.ParquetFile(ROOT / "data/real/sroie/train.parquet").metadata.num_rows - 60; J = [("sroie", i) for i in range(0, n, 16)]
    z = ROOT.parent / "coru-raw/receipt_val.zip"; N = [x for x in sorted(zipfile.ZipFile(z).namelist()) if x.lower().endswith((".jpg", ".jpeg", ".png"))]; r = np.random.default_rng(1); N = [N[i] for i in sorted(r.permutation(len(N))[:1300])]
    return J + [("coru", N[i:i + 16]) for i in range(0, len(N), 16)]


def data_job(a):
    import cv2, zipfile, zlib; cv2.setNumThreads(1)
    from itertools import islice
    from PIL import Image, ImageOps
    from bench import sess
    from many_ocr.engine import detect
    from pages import rows
    s, what = a; d = sess("det2"); X, Y, C = [], [], []
    if s == "sroie": F = (io.BytesIO(r["image"]["bytes"]) for r in islice(rows("sroie/train.parquet", what), min(16, 566 - what))); r = np.random.default_rng(7000 + what)
    else: Z = zipfile.ZipFile(ROOT.parent / "coru-raw/receipt_val.zip"); F = (io.BytesIO(Z.read(n)) for n in what); r = np.random.default_rng(zlib.crc32(what[0].encode()) + 7)
    for f in F:
        try: im = ImageOps.exif_transpose(Image.open(f)).convert("L"); im.thumbnail((2600, 2600), Image.BILINEAR); g = np.asarray(im)
        except Exception: continue
        B = detect(d, g)
        if len(B) < 5: continue
        z = scale(B)
        for _ in range(8):
            t = L = 0.; u, v = r.random(), g.astype(np.float32); e = float(np.exp(r.normal(0, .12)))
            if u < .7: t, L = r.uniform(0, math.pi), math.exp(r.uniform(math.log(2.2), math.log(19))); v = cv2.filter2D(v, -1, line_kernel(t, max(L / z, .5), r.uniform(-.15, .15), r.uniform(.4, 1.6, 5)))
            elif u < .82: v = cv2.GaussianBlur(v, (0, 0), r.uniform(.5, 4) / z)
            elif u < .9: k = r.uniform(.3, .8); v = cv2.resize(cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)
            v = camera(v, r, r.uniform(0, 5), r.uniform(60, 97)) if r.random() < .85 else np.clip(v, 0, 255).astype(np.uint8)
            w = cv2.resize(v, None, fx=z * e, fy=z * e, interpolation=cv2.INTER_AREA if z * e < 1 else cv2.INTER_LINEAR); X.append(np.clip(patches(w, B * z * e, r) * 32, -127, 127).astype(np.int8)); Y.append((t, L * e)); C.append(s == "coru")
    return np.array(X, np.int8).reshape(-1, NP, PH, PW), np.array(Y, np.float32).reshape(-1, 2), np.array(C, bool)


def net():
    import torch.nn as nn
    c = lambda i, o, k, s: nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())
    return nn.Sequential(c(1, 24, 9, 1), c(24, 40, 5, 2), c(40, 64, 3, 1), c(64, 64, 3, 2), c(64, 96, 3, 2), c(96, 128, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 1 + A * len(S)))


def train(minutes=13.):
    import time, torch
    import torch.nn.functional as F
    torch.manual_seed(1); z = np.load(ROOT / "move2_data.npz"); X, Y = torch.from_numpy(z["X"]), z["Y"]; T = torch.from_numpy(np.stack([target(t, l) for t, l in Y])); U = torch.from_numpy(np.stack([target(-t, l) for t, l in Y]))
    hold = np.arange(len(Y)) // 8 % 12 == 0; tr, va = torch.from_numpy(np.flatnonzero(~hold)), np.flatnonzero(hold); m = net().cuda(); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); t0 = time.time(); step = 0; print("pages", len(tr), len(va), "parameters", sum(p.numel() for p in m.parameters()), flush=True)
    while (e := (time.time() - t0) / (60 * minutes)) < 1:
        for g in o.param_groups: g["lr"] = 2e-3 * min(1, step / 300) * (.02 + .98 * .5 * (1 + math.cos(math.pi * e)))
        i = tr[torch.randint(len(tr), (40,))]; k = [1, 2, 4, 8, 12][torch.randint(5, (1,)).item()]; x = X[i][:, torch.randperm(NP)[:k]].cuda().float() / 32; y = (U if step % 2 else T)[i].cuda()
        if step % 2: x = x.flip(-1)
        if step % 4 > 1: x = x.flip(-1, -2)
        with torch.autocast("cuda"): l = m(x.reshape(-1, 1, PH, PW))
        l = l.float().reshape(len(i), k, -1).mean(1); loss = -(y * F.log_softmax(l, -1)).sum(-1).mean(); o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); step += 1
        if step % 2000 == 0: print(step, round(float(loss), 3), flush=True)
    m.eval()
    with torch.inference_mode(): P = torch.cat([m(X[j].cuda().float().reshape(-1, 1, PH, PW) / 32).reshape(len(j), NP, -1).cpu() for j in torch.from_numpy(va).split(32)]).numpy()
    for n, Q in (("one patch", P[:, 0]), ("twelve patches", P.mean(1))):
        g = [peaks(q)[0] for q in Q]; mv = Y[va, 1] >= STILL; no = np.array([v is None for v in g]); E = np.array([(abs((v[0] - t + math.pi / 2) % math.pi - math.pi / 2) * 180 / math.pi, abs(math.log(v[1] / l))) for v, (t, l), y in zip(g, Y[va], mv) if y and v])
        print(f"{n}: still called moved {100 * (~no)[~mv].mean():.1f}%  moved missed {100 * no[mv].mean():.1f}%  direction error median {np.median(E[:, 0]):.1f} p90 {np.quantile(E[:, 0], .9):.1f} degrees  length error median {100 * np.median(E[:, 1]):.0f}% p90 {100 * np.quantile(E[:, 1], .9):.0f}%")
    torch.save(m.state_dict(), ROOT / "ckpt/move2.pt"); torch.onnx.export(m.cpu(), torch.zeros(2, 1, PH, PW), str(ROOT / "onnx/move2.onnx"), input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, dynamo=False); print("MOVE2TRAIN", step)


class Page:
    def __init__(s, E, det, mv, old, im):
        import cv2
        s.E = E; s.g = E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY)); s.B = E.detect(det, s.g); s.z = scale(s.B) if len(s.B) else 1.; s.done = {}; s.own = s.coarse = None; s.each, s.top = [], [None]
        if not len(s.B): return
        s.w = cv2.resize(s.g, None, fx=s.z, fy=s.z, interpolation=cv2.INTER_AREA if s.z < 1 else cv2.INTER_LINEAR)
        x = np.stack([crop(s.w, int(b[:, 0].mean() - PW / 2), int(b[:, 1].mean() - PH / 2)) for b in s.B * s.z])[:, None].astype(np.float32); l = mv.run(None, {"x": x})[0]
        s.own = peaks(l.mean(0))[0]; s.top = peaks(l.mean(0), 3); s.each = [peaks(v)[0] for v in l]; s.coarse = M.meaning(int(old.run(None, {"x": x})[0].mean(0).argmax()))

    def lines(s, c, const, only=None):
        o = []
        for i in range(len(s.B)) if only is None else only:
            k = c[i] if isinstance(c, list) else c
            if k is None: o.append(s.E.cut(s.g, s.B[i], *s.E.CUTS[0])); continue
            if (k, const) not in s.done: s.done[k, const] = undo(s.w, line_kernel(*k), const)
            o.append(s.E.cut(s.done[k, const], s.B[i] * s.z, *s.E.CUTS[0]))
        return [x for x in o if x is not None]

    def pick(s, r, const):
        """The movement whose undoing leaves the small reader surest on the longest lines."""
        if s.own is None or not len(s.B): return s.own
        I = sorted(range(len(s.B)), key=lambda i: -np.linalg.norm(s.B[i][1] - s.B[i][0]))[:8]; v = lambda c: np.mean([s.E.soft(r.run(None, {"x": x})[1][0])[1][2] for x in s.lines(c, const, I)] or [-9]); return max(s.top, key=v)


def job(a):
    import cv2; cv2.setNumThreads(1)
    from bench import sess
    from many_ocr import engine as E
    s, lo, how, C = a; r = E.Reader("fast"); m = r.m[0]; mv, old = sess("move2"), sess("move")
    if s in ("srd", "wear", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f) for f, _, im in pictures(s, lo, "as it is")]
    elif s == "big": import cordbig; P = [(im, w, str(lo + i)) for i, (im, w, _) in enumerate(cordbig.chunk(lo))]
    else:
        from pages import pages; P = [(im, y["words"], str(lo + i)) for i, (_, im, y) in enumerate(pages("val")[lo:lo + 20])]
    Q = []
    for i, (im, _, _) in enumerate(P): v, t, L = hand(im, lo + i + 5000 * (s != "wear2")) if how else (im, None, None); Q.append((Page(E, r.det, mv, old, v), t, L))
    out = []; say = lambda X: [t for t, q, *_ in (m(x) for x in X) if q > E.DROP]
    for i, ((_, w, f), (p, t, L)) in enumerate(zip(P, Q)):
        T = {"none": say(p.lines(None, 0))}
        for c in C:
            z = "" if len(C) == 1 else f"@{c}"; T["own" + z] = say(p.lines(p.own, c))
            if len(C) == 1: T["other"] = say(p.lines(Q[i - 1][0].own, c)); T["each"] = say(p.lines(p.each, c)); T["coarse"] = say(p.lines(p.coarse, c)); T["pick"] = say(p.lines(p.pick(m.r, c), c))
            if t is not None: T["true" + z] = say(p.lines((t, L * p.z), c))
        out.append(dict(set=s, i=lo + i, file=f, how=how, words=w, read=T, own=p.own, true=None if t is None else (t, L * p.z)))
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "data":
        with Pool(8) as p: R = p.map(data_job, sources(), chunksize=1)
        X, Y, C = (np.concatenate([r[k] for r in R]) for k in range(3)); np.savez(ROOT / "move2_data.npz", X=X, Y=Y, C=C); print("MOVE2DATA", X.shape, "photographs", int(C.sum()))
    elif what == "train": train()
    elif what == "tune":
        from field import f1, score
        C = (.01, .02, .03, .05)
        with Pool(8) as p: R = [x for v in p.map(job, [("wear", i, "hand", C) for i in range(0, 64, 8)], chunksize=1) for x in v]
        F = {k: f1(score([r["words"] for r in R], [r["read"][k] for r in R])) for k in R[0]["read"]}; print({k: round(float(v), 2) for k, v in F.items()}); b = max(C, key=lambda c: F[f"own@{c}"]); (ROOT / "move2_const.json").write_text(json.dumps(b)); print("MOVE2TUNE", b)
    elif what == "read":
        c = (json.loads((ROOT / "move2_const.json").read_text()),); J = [("srd", i, "hand", c) for i in range(128, 193, 8)] + [("big", i, "hand", c) for i in range(0, 200, 20)] + [("wear2", i, "hand", c) for i in range(0, 64, 8)] + [("srd", i, "", c) for i in range(0, 193, 8)] + [("big", i, "", c) for i in range(0, 800, 20)] + [("val", i, "", c) for i in range(0, 160, 20)]
        with Pool(8) as p: R = [x for v in p.map(job, J, chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("MOVE2READ", len(R))
    else:
        from field import f1, score
        R = json.load(open(sys.argv[2], encoding="utf-8")); H = lambda s: (lambda r: r["how"] == "hand" and r["set"] in s)
        for g, ok in {"HAND": H(("srd", "big")), "hand srd": H(("srd",)), "hand cord": H(("big",)), "(wear2)": H(("wear2",)), "srd": lambda r: r["set"] == "srd" and not r["how"], "cord800": lambda r: r["set"] == "big" and not r["how"], "sroie60": lambda r: r["set"] == "val" and r["i"] < 60}.items():
            P = [r for r in R if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); V = {k: score([u(r["words"]) for r in P], [u(r["read"][k]) for r in P]) for k in P[0]["read"]}; b = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
            d = lambda x, y: f"{f1(V[x]) - f1(V[y]):+.2f}+-{(f1(V[x], b) - f1(V[y], b)).std():.2f}"
            print(f"{g:10s}{len(P):4d}  none {f1(V['none']):.2f}  " + "  ".join(f"{k} {d(k, 'none')}" for k in V if k != "none") + "  | " + "  ".join(f"{x} - {y} {d(x, y)}" for x, y in (("own", "each"), ("own", "other"), ("own", "coarse"), ("pick", "own"))) + f"  | called moved {100 * np.mean([bool(r['own']) for r in P]):.0f}%")
        print("MOVE2SHOW")
