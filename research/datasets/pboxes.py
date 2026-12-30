"""H53: teach the reader the cuts that OUR detector really makes, instead of the ideal ones of the labels.
  python tools/run.py pboxes build       data/pbox.npz (cuts of det2, margin -0.08) and data/pbox_ctrl.npz (THE SAME lines of the same pages, cut by the label)
  python tools/run.py pboxes sample      pbox_sample.png: left the detector's cut, right the control
PBOX_BEND=fold (H79): the two photographs are taken by the camera of fold.py, with creases, curl and shadows in three dimensions.
SROIE train pages 0-565 only (the validation pages are the last 60): each page once as scanned and twice bent into a photograph. No CORD."""
import os, random, sys
from multiprocessing import Pool

import numpy as np

from data import D, H, LMAX, ROOT, STOI, WMAX

PAGES, SHOTS = 566, 3
M, NAME = os.environ.get("PBOX_M", "-0.08"), os.environ.get("PBOX_NAME", "pbox")        # M = both sides or TOP:BOTTOM (cordbig.grow)
FOLD = os.environ.get("PBOX_BEND") == "fold"


def bend(r, n, im, Q):
    """Perspective, tilt, uneven light, blur, grain and JPEG on the whole page, at about the same letter size."""
    import cv2
    if FOLD: from fold import shoot; x, q = shoot(r, n, im, np.concatenate([Q.min(1), Q.max(1)], 1)); return x, q.astype(np.float32)
    h, w = im.shape; z = r.uniform(.65, 1.1); a = np.radians(r.gauss(0, 2.5)); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * z
    f = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); g = f @ R.T + n.uniform(-.045, .045, (4, 2)) * [w, min(h, 1.5 * w)] * z; g -= g.min(0) - n.uniform(5, 60, 2); W2, H2 = (int(v) + r.randint(5, 60) for v in g.max(0))
    T = cv2.getPerspectiveTransform(f, g.astype(np.float32)); src = cv2.GaussianBlur(im, (0, 0), .45 / z) if z < .8 else im; o = lambda v: cv2.warpPerspective(v, T, (W2, H2), flags=cv2.INTER_LINEAR).astype(np.float32)
    x, paper = o(src), o(np.full_like(im, 255)) / 255; s = lambda lo, hi, k: cv2.resize(n.uniform(lo, hi, (k, k)).astype(np.float32), (W2, H2), interpolation=cv2.INTER_CUBIC)
    x = 255 - (255 - x) * r.uniform(.55, 1); x = x * r.uniform(.65, 1) * s(.7, 1.05, r.choice([2, 3, 4])) * paper + s(20, 200, 3) * (1 - paper)
    if r.random() < .5: x = cv2.GaussianBlur(x, (0, 0), r.uniform(.3, 1.1))
    x = np.clip(x + n.normal(0, r.choice([1, 3, 6]), x.shape), 0, 255).astype(np.uint8)
    if r.random() < .5: x = cv2.imdecode(cv2.imencode(".jpg", x, [1, r.randint(35, 90)])[1], 0)
    return x, cv2.perspectiveTransform(Q.reshape(-1, 1, 2), T).reshape(-1, 4, 2)


def partner(q, B):
    """The only box of ours that covers the labelled line q and little else, or None."""
    u = q[1] - q[0]; w = np.linalg.norm(u); h = np.linalg.norm(q[3] - q[0])
    if w < 6 or h < 6: return None
    u = u / w; n = np.array([-u[1], u[0]]); hit = []
    for b in B:
        p = b - q[0]; x, y = p @ u, p @ n; l, r, t, d = x[[0, 3]].mean(), x[[1, 2]].mean(), y[[0, 1]].mean(), y[[2, 3]].mean()
        if min(r, w) - max(l, 0) > 0 and min(d, h) - max(t, 0) > .3 * min(h, d - t): hit.append((b, -l / h, (r - w) / h, -t / h, (d - h) / h))
    if len(hit) != 1: return None
    b, l, r, t, d = hit[0]
    return b if -.2 < l < .7 and -.2 < r < .7 and -.25 < t < .5 and -.25 < d < .5 else None


def strip(x):
    import cv2
    if x is None or x.shape[0] < 6: return None
    w = max(8, round(x.shape[1] * H / x.shape[0]))
    if w > WMAX - 8: return None
    o = np.full((H, WMAX), int(np.median(x[:, [0, -1]])), np.uint8); o[:, :w] = cv2.resize(x, (w, H), interpolation=cv2.INTER_AREA if x.shape[0] > H else cv2.INTER_LINEAR); return o, w


def job(a):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import pyarrow.parquet as pq
    from bench import sess
    from detect import Detect, cut, sroie_pages
    from cordbig import grow
    lo, hi = a; d = Detect(sess("det2")); O, cnt = [], [0, 0]; T = []
    i = -1
    for b in pq.ParquetFile(D / "real/sroie/train.parquet").iter_batches(16, columns=["words"]):
        for w in b.to_pylist():
            i += 1
            if lo <= i < hi: T.append(w["words"])
    if os.environ.get("PBOX_WHOLE"):                     # H146: the labels of the parquet are cut at the first comma
        from sroie_full import full
        K = pq.ParquetFile(D / "real/sroie/train.parquet").read(columns=["key"]).to_pylist(); F = full()["train"]; T = [F[r["key"]] for r in K[lo:hi]]
    for k, ((im, Q), t) in enumerate(zip(sroie_pages(lo, hi), T)):
        assert len(Q) == len(t); base = [strip(cut(im, q)) for q in Q]
        for s in range(SHOTS):
            z = (lo + k) * 10 + s; g, q = (im, Q) if not s else bend(random.Random(z), np.random.default_rng(z), im, Q); B = d(g)
            for j, v in enumerate(q):
                cnt[0] += 1; b = partner(v, B)
                if b is None or base[j] is None or not t[j].strip(): continue
                x, y = strip(cut(g, grow(b, M))), strip(cut(g, v))
                if x and y: cnt[1] += 1; O.append((x, y, base[j], t[j].strip()))
    return O, cnt


if __name__ == "__main__":
    step = 2 if sys.argv[1] == "sample" else 24; top = 8 if step == 2 else PAGES
    with Pool(8) as p: R = p.map(job, [(i, min(i + step, top)) for i in range(0, top, step)], chunksize=1)
    O = [o for r in R for o in r[0]]; print("lines", sum(r[1][0] for r in R), "with one box of ours", len(O), flush=True)
    if sys.argv[1] == "sample":
        import cv2
        k = np.random.default_rng(0).permutation(len(O))[:26]; cv2.imwrite(f"{NAME}_sample.png", np.vstack([np.hstack([np.pad(v[0], 3) for v in O[i][:2]]) for i in k])); [print(O[i][3]) for i in k]; sys.exit()
    # SROIE labels are all capitals: the same rule as real32.py, decided once per line on the label's cut of the scan
    import torch
    from bench import text
    from model import load_reader
    net = load_reader(ROOT / "ckpt/v8_long.pt").cuda().eval(); K, Y, c = [], [], dict(label=0, reader=0, drop=0, long=0)
    with torch.no_grad():
        for b in range(0, len(O), 500):
            x = torch.from_numpy(np.stack([o[2][0] for o in O[b:b + 500]])).cuda().float()[:, None]; lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True)
            for j, a in enumerate(net((x - lo) / (hi - lo).clamp(min=8) * 2 - 1)[1].argmax(-1).cpu().numpy()):
                t = O[b + j][3]; r = text(a).strip(); al = [v for v in r if v.isalpha()]
                if len(t) > LMAX or any(v not in STOI for v in t): c["long"] += 1; continue
                if not any(v.isalpha() for v in t) or (al and np.mean([v.isupper() for v in al]) >= .8): y = t; c["label"] += 1
                elif r.upper() == t.upper(): y = r; c["reader"] += 1
                else: c["drop"] += 1; continue
                K.append(b + j); Y.append([STOI[v] for v in y])
    A = np.zeros((len(K), LMAX), np.uint8)
    for i, y in enumerate(Y): A[i, :len(y)] = y
    for i, n in enumerate((NAME, "pbox_ctrl") if NAME == "pbox" else (NAME,)): np.savez(D / f"{n}.npz", X=np.stack([O[k][i][0] for k in K]), W=np.array([O[k][i][1] for k in K], np.int16), Y=A, L=np.array([len(y) for y in Y], np.uint8))
    print("PBOXDONE", len(K), c)
