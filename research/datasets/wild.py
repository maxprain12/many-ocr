"""H63: real photographs nobody has labelled for us. The jury of many-ocr-11 reads whole receipts of CORU / ReceiptSense (CC BY 4.0, photos, Arabic + English)
with OUR detector and its readings become labels for a single small reader. No CORD, no SROIE validation or test.
  python tools/run.py wild read LO HI       wild_raw/LO.npz: every box: its cut, the jury's text and certainty, the first reader's own text
  python tools/run.py wild sheet            wild_sheet.png: lines at several certainties, to look at
  python tools/run.py wild build CUT        data/wild.npz (jury's labels) and data/wild_self.npz (control: THE SAME lines, labelled by the first reader alone)
The archives are read in place, never unpacked. The dataset's own annotations are not used."""
import os, sys, zipfile
from multiprocessing import Pool
from pathlib import Path

os.environ["OCR_QUANT"] = "q8"
import cv2
import numpy as np

from data import D, H, LMAX, ROOT, STOI, WMAX
from pboxes import strip

RAW = ROOT.parent / "coru-raw"; OUT = ROOT / os.environ.get("WILD_RAW", "wild_raw"); TEAM, DET = os.environ.get("WILD_TEAM", "team"), os.environ.get("WILD_DET", "det2"); Z = ("receipt_val.zip", "receipt_test.zip")


def names():
    o = []
    for z in Z: o += [(z, n) for n in sorted(zipfile.ZipFile(RAW / z).namelist()) if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [o[i] for i in np.random.default_rng(0).permutation(len(o))]


def job(a):
    import torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    lo, hi = a; f = OUT / f"{lo}.npz"
    if f.exists(): return 0
    from bench import sess
    from bench_real import prep
    from cordbig import grow
    from detect import Detect, cut
    from team import MARGINS, make, settle
    R = make([TEAM])[TEAM]; d = Detect(sess(DET)); X, W, T = [], [], []; zs = {z: zipfile.ZipFile(RAW / z) for z in Z}
    for k, (z, n) in enumerate(names()[lo:hi], lo):
        g = cv2.imdecode(np.frombuffer(zs[z].read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None: continue
        s = 2000 / max(g.shape)
        if s < 1: g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for b in d(g):
            c = [cut(g, grow(b, m)) for m in MARGINS]
            if any(x is None or x.shape[0] < 8 for x in c): continue
            v = [prep(x) for x in c]; q = strip(c[0])
            if not q: continue
            r = lambda i: (lambda t: (t, float(R.m[i].conf)))(R.m[i](v[i % 2])); L = [r(0), r(1)]
            if L[0][0] != L[1][0]: L += [r(2), r(3)]
            t, conf = settle(L); X.append(q[0]); W.append(q[1]); T.append((k, t.strip(), conf, L[0][0].strip(), L[0][1], len(L)))
    OUT.mkdir(exist_ok=True); np.savez(f, X=np.stack(X), W=np.array(W, np.int16), T=np.array(T, dtype=object)); return len(X)


def load():
    F = [np.load(f, allow_pickle=True) for f in sorted(OUT.glob("*.npz"), key=lambda f: int(f.stem))]
    return np.concatenate([f["X"] for f in F]), np.concatenate([f["W"] for f in F]), [t for f in F for t in f["T"]]


def fine(t): return 0 < len(t) <= LMAX and all(c in STOI for c in t) and any(c.isalnum() for c in t)


if __name__ == "__main__":
    how = sys.argv[1]
    if how == "read":
        lo, hi = int(sys.argv[2]), min(int(sys.argv[3]), len(names())); print("photos in the archives", len(names()), flush=True)
        with Pool(8) as p: n = sum(p.imap_unordered(job, [(i, min(i + 20, hi)) for i in range(lo, hi, 20)]))
        print("WILDREAD", n)
    elif how == "sheet":
        from PIL import Image, ImageDraw, ImageFont
        X, W, T = load(); q = np.array([t[2] for t in T]); print("lines", len(T), "photos", len({t[0] for t in T}), "readings agree", round(float(np.mean([t[5] == 2 for t in T])), 3))
        f = ImageFont.truetype("arial.ttf", 16); o = Image.new("RGB", (1960, 24 * 36), "white"); d = ImageDraw.Draw(o); r = np.random.default_rng(2)
        for c, (a, b) in enumerate(((-.03, 1), (-.1, -.03), (-.2, -.1))):
            i = np.array([j for j in np.flatnonzero((q > a) & (q <= b)) if fine(T[j][1])]); print(f"certainty {a} to {b}: {len(i)} lines, jury differs from the first reader in {np.mean([T[j][1] != T[j][3] for j in i]):.3f}")
            for y, j in enumerate(r.choice(i, 24, False)): o.paste(Image.fromarray(X[j][:, :min(380, W[j])]), (650 * c, 36 * y)); d.text((650 * c + 386, 36 * y + 6), T[j][1][:30], fill="black", font=f)
        o.save("wild_sheet.png")
    else:
        X, W, T = load(); cutq = float(sys.argv[2]); K = [i for i, t in enumerate(T) if t[2] > cutq and fine(t[1]) and fine(t[3]) and W[i] >= 4 * max(len(t[1]), len(t[3]))]
        print("lines", len(T), "kept", len(K), "labels that differ", sum(T[i][1] != T[i][3] for i in K))
        for name, c in (("wild", 1), ("wild_self", 3)):
            Y = np.zeros((len(K), LMAX), np.uint8)
            for j, i in enumerate(K): Y[j, :len(T[i][c])] = [STOI[ch] for ch in T[i][c]]
            np.savez(D / f"{name}.npz", X=X[K], W=W[K], Y=Y, L=np.array([len(T[i][c]) for i in K], np.uint8))
        print("WILDDONE")
