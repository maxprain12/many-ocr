"""H74: how a line is squeezed to 32 px before reading. Our gap to OCRia on CORD sits in tall crops (res_look.py), and prep() shrinks with a triangle
filter (PIL BILINEAR) while the training crops were shrunk by area (cv2). Nothing is trained; validation lines, many-ocr-09.   python tools/run.py prep_look"""
import json
from multiprocessing import Pool

import numpy as np

V = ("bilinear", "area", "box", "lanczos", "area sharp", "area trim .04", "area trim .08", "area ink", "area stretch")


def shrink(a, how):
    import cv2
    from PIL import Image
    if "trim" in how: k = int(round(float(how.split()[-1]) * a.shape[0])); a = a[k:a.shape[0] - k] if k else a
    if "ink" in how:                                                       # cut to the rows that carry ink, plus a small margin
        f = a.astype(np.float32); bg = np.median(f); r = np.abs(f - bg).mean(1); on = np.flatnonzero(r > .25 * np.quantile(r, .9)); m = max(1, round(.08 * a.shape[0])); a = a[max(0, on[0] - m):on[-1] + 1 + m] if len(on) else a
    a = np.ascontiguousarray(a); w = int(np.clip(round(a.shape[1] * 32 / a.shape[0]), 8, 936))
    if how.startswith("area"): x = cv2.resize(a, (w, 32), interpolation=cv2.INTER_AREA if a.shape[0] > 32 else cv2.INTER_LINEAR)
    else: x = np.asarray(Image.fromarray(a).resize((w, 32), {"bilinear": Image.BILINEAR, "box": Image.BOX, "lanczos": Image.LANCZOS}[how]))
    x = x.astype(np.float32)
    if "sharp" in how: x = np.clip(x + .6 * (x - cv2.GaussianBlur(x, (0, 0), 1.)), 0, 255)
    if "stretch" in how: x = (x - x.min()) / max(8., x.max() - x.min()) * 255
    x = x / 127.5 - 1; o = np.full((1, 1, 32, (w + 23) // 8 * 8), np.float32(np.median(x[:, [0, -1]])), np.float32); o[0, 0, :, :w] = x; return o


def job(lo):
    import torch; torch.set_num_threads(1)
    from bench import sess
    from correct import Correct
    from real import load
    X, T, S = load("real_val"); r = Correct(sess("pb_10"), sess("pb_b"), sess("pb_diff_s0"), 1); o = []
    for i in range(lo, min(lo + 200, len(X))): o.append([r(shrink(X[i], v)) for v in V])
    return o


if __name__ == "__main__":
    from data import ROOT
    from real import load
    with Pool(8) as p: R = [x for v in p.map(job, range(0, 3182, 200), chunksize=1) for x in v]
    X, T, S = load("real_val"); S = np.array([str(s) for s in S]); doc = np.load(ROOT / "data/real_val.npz")["doc"]; hh = np.array([a.shape[0] for a in X]); assert len(R) == len(X)
    for s in ("sroie", "cord"):
        k = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; g = np.unique(doc[k], return_inverse=True)[1]; m = np.bincount(g).astype(float); b = np.random.default_rng(0).integers(0, len(m), (4000, len(m))); H = 100 * np.array([[u(o.strip()) == u(str(T[i])) for o in R[i]] for i in k], float)
        for j, v in enumerate(V): d = H[:, j] - H[:, 0]; c = np.bincount(g, d); print(f"{s:5s} {v:14s} {H[:, j].mean():.2f}  {d.mean():+.2f}+-{(c[b].sum(1) / m[b].sum(1)).std():.2f}   tall (>= 48) {H[hh[k] >= 48, j].mean():.2f}")
    (ROOT / "results_prep_look.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("PREPDONE")
