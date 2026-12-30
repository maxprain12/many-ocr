"""H121 and H120: a new source of photographed letters, and wear for the newest lines, both on the attention reader of globalread.py (arch far2).

  python tools/run.py textocr build [N]        data/tocr.npz    lines cut from TextOCR (words of one row that touch are joined, up to 34 letters)
                                     data/gagain.npz  the control: the same number of lines of gface.npz, once more
  python tools/run.py textocr wear             data/gfacew.npz, data/wildw.npz: the same lines as gface and wild, 40 % of them shaken, blurred or with few pixels (shake.worn)
  python tools/run.py textocr sample           textocr_sample.png, to look at the lines before training on them
TextOCR: https://textvqa.org/textocr/ (annotations CC BY 4.0) on pictures of Open Images (listed as CC BY 2.0). Signs, packets, covers, screens: no receipts.
The archive is read in place, never unpacked. No line of it is published here.

Written before looking (29-12). Two seeds each, one pass, far2, the recipe of fr (comma, pbox, gface, wild).
  ft = fr + tocr      fc = fr + gagain      fw = fr with gfacew and wildw instead of gface and wild (same lines, same number)
H121 DECIDES: ft - fc, "found" on the 423 WildReceipt pictures (wildread.py), 2.5 standard errors. ADOPT also asks ft - fr at -0.3 or better on CORD 800, srd, SROIE and wear2.
H120 DECIDES: fw - fr on wear2 (blend.py, fast mode, big reader gx_b in both), 2.5 standard errors. ADOPT asks nothing below -0.3 against fr on srd, CORD 800 and SROIE.
Two questions, hence 2.5 and not 2. fc - fr only tells what more lines are worth."""
import io, json, random, sys, zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import D, H, LMAX, STOI, WMAX

RAW = Path(__file__).resolve().parents[3] / "textocr"; TOP = 34


def usable(a):
    """-> (text, 4 x 2 corners from the top left, clockwise) or None"""
    t = a["utf8_string"]; p = a["points"]
    if t == "." or not t or len(p) != 8 or any(c not in STOI for c in t): return None
    q = np.array(p, np.float32).reshape(4, 2); u = ((q[1] - q[0]) + (q[2] - q[3])) / 2; v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; w, h = np.linalg.norm(u), np.linalg.norm(v)
    if h < 16 or w < .25 * h * len(t) or w > 1.6 * h * len(t) or u[0] <= 0 or abs(u[1]) > .5 * u[0] or v[1] <= 0 or abs(float(u @ v)) > .35 * w * h: return None
    return t, q


def join(r, S):
    """Words of the same row, one after another, become one line; the length wanted is drawn at random so that short ones stay too."""
    S = sorted(S, key=lambda s: s[1][:, 0].min()); left = list(range(len(S))); O = []
    while left:
        i = left.pop(0); t, q = S[i]; want = r.choice([1, 2, 3, 4, 6])
        for _ in range(want - 1):
            h = np.linalg.norm(q[3] - q[0]) / 2 + np.linalg.norm(q[2] - q[1]) / 2; u = (q[1] - q[0]) + (q[2] - q[3]); u = u / np.linalg.norm(u); n = np.array([-u[1], u[0]]); m = (q[1] + q[2]) / 2; best = None
            for j in left:
                p = S[j][1]; g = p[[0, 3]].mean(0) - m; hh = np.linalg.norm(p[3] - p[0]); a = p[1] - p[0]
                if .1 * h < g @ u < .8 * h and abs(g @ n) < .2 * h and .75 < hh / h < 1.33 and abs(a @ n) < .12 * np.linalg.norm(a) and (best is None or g @ u < best[0]): best = (g @ u, j)
            if best is None or len(t) + 1 + len(S[best[1]][0]) > TOP: break
            j = best[1]; left.remove(j); p = S[j][1]; t += " " + S[j][0]; q = np.stack([q[0], p[1], p[2], q[3]])
        if len(t) <= TOP: O.append((t, q))
    return O


def job(a):
    import cv2; cv2.setNumThreads(1)
    seed, I = a; r = random.Random(seed); z = zipfile.ZipFile(RAW / "images.zip"); O = []; c = Counter()
    for f, w0, A in I:
        S = [s for s in map(usable, A) if s]; c["words"] += len(A); c["usable words"] += len(S)
        if not S: continue
        try: g = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_GRAYSCALE)
        except KeyError: c["no picture"] += 1; continue
        if g is None: c["bad picture"] += 1; continue
        k = g.shape[1] / w0
        for t, q in join(r, S):
            q = q * k; v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; u = ((q[1] - q[0]) + (q[2] - q[3])) / 2; e = u / np.linalg.norm(u) * np.linalg.norm(v); a_, b_, s = r.uniform(0, .14), r.uniform(0, .14), r.uniform(.03, .2)
            q = q + np.stack([-v * a_ - e * s, -v * a_ + e * s, v * b_ + e * s, v * b_ - e * s]); w = int(round(np.linalg.norm(q[1] - q[0]))); h = int(round((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2))
            if h < 14 or w < 6: c["small"] += 1; continue
            W = max(8, round(w * H / h))
            if W > WMAX - 8 or W < 4 * len(t): c["shape"] += 1; continue
            x = cv2.warpPerspective(g, cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if np.ptp(np.percentile(x, (3, 97))) < 35: c["flat"] += 1; continue
            y = cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_LINEAR); edge = np.concatenate([y[0], y[-1], y[:, 0], y[:, -1]])
            if np.median(edge) < y.mean() and r.random() < .7: y = 255 - y; c["turned to dark on light"] += 1        # signs are often light on dark, receipts never
            o = np.full((H, WMAX), int(np.median(y[:, [0, -1]])), np.uint8); o[:, :W] = y; O.append((o, W, t)); c["lines"] += 1; c["joined"] += " " in t
    return O, c


def save(name, X, W, T):
    Y = np.zeros((len(T), LMAX), np.uint8)
    for i, t in enumerate(T): Y[i, :len(t)] = [STOI[c] for c in t]
    np.savez(D / f"{name}.npz", X=X, W=np.array(W, np.int16), Y=Y, L=np.array([len(t) for t in T], np.uint8)); print(name, len(T), flush=True)


def main():
    what = sys.argv[1]
    if what == "build":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000; j = json.load(open(RAW / "train.json", encoding="utf-8")); A = {}
        for a in j["anns"].values(): A.setdefault(a["image_id"], []).append(dict(utf8_string=a["utf8_string"], points=a["points"]))
        I = [(f"train_images/{k}.jpg", v["width"], A[k]) for k, v in sorted(j["imgs"].items()) if k in A]; del j; random.Random(4).shuffle(I); R, c = [], Counter()
        with Pool(12) as p:
            for o, k in p.imap(job, [(i, I[i:i + 40]) for i in range(0, len(I), 40)]): R += o; c += k
        print(dict(c), "letters per line", np.mean([len(r[2]) for r in R]).round(1)); pick = np.random.default_rng(5).permutation(len(R))[:n]; R = [R[i] for i in pick]
        save("tocr", np.stack([r[0] for r in R]), [r[1] for r in R], [r[2] for r in R]); z = np.load(D / "gface.npz"); m = len(z["L"]); k = np.random.default_rng(6).permutation(m)[:len(R)]; assert len(k) == len(R)
        np.savez(D / "gagain.npz", **{q: z[q][k] for q in "XWYL"}); print("gagain", len(k), "TOCRDONE")
    elif what == "wear":
        import torch
        from shake import worn
        torch.manual_seed(29)
        for a, b in (("gface", "gfacew"), ("wild", "wildw")):
            z = np.load(D / f"{a}.npz"); X = z["X"]; Z = np.empty_like(X); i = np.random.default_rng(7).permutation(len(X))      # worn() draws one size per batch: small, mixed batches
            for k in range(0, len(X), 128): v = i[k:k + 128]; Z[v] = worn(torch.from_numpy(X[v]).cuda()).cpu().numpy()
            np.savez(D / f"{b}.npz", X=Z, W=z["W"], Y=z["Y"], L=z["L"]); print(b, len(X), "lines changed", round(float((Z != X).any((1, 2)).mean()), 3), flush=True)
        print("WEARDONE")
    else:
        from coru import sheet
        from data import CHARS
        z = np.load(D / "tocr.npz"); i = np.random.default_rng(1).permutation(len(z["L"]))[:60]; X, W, Y, L = (z[q][i] for q in "XWYL"); sheet([(0, X[k], W[k], "".join(CHARS[c - 1] for c in Y[k, :L[k]])) for k in range(60)], "textocr_sample.png"); print("SAMPLE")


if __name__ == "__main__": main()
