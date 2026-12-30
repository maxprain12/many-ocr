"""H126, queue v47: a fourth source of real receipts. Turkish Receipt Dataset (github.com/SCU-CENG/Receipt-Dataset, MIT by its readme): 21,315 pieces of 1,068 receipts photographed
with phones, each with its text. Decimal commas and stars before amounts, the way CORD does not have them and Spain does.

  python tools/run.py turk look          how many pieces our alphabet can write, and turk_sample.png to look at them
  python tools/run.py turk build         data/turk.npz (training), turk_test.json (names and texts of the last 3,000 pieces, never trained on), data/tagain.npz (the control)
  python tools/run.py turk prep          export, whole numbers and packs of the fast mode, all with the big reader gx_b
  python tools/run.py turk read OUT NAME...     the 3,000 pieces kept apart, read by whole fast modes (models_x/NAME), without their detector: the pieces are already cut
  python tools/run.py turk show BASE NAME...    lines read exactly, and amounts with a comma; NAME stands for its two seeds NAME_10 and NAME_11 if they exist
The archive is read in place, never unpacked, and none of its pictures is published here.
Pieces with letters we do not have (one in four, nearly all for the Turkish dotted capital I, S and G with their marks) are left out, in training and in the test.
The pieces are numbered receipt by receipt, so the last 3,000 come from other receipts than the training ones (60 pieces in between are thrown away). The same shop can be in both.

Written before looking (29-12). Two seeds each, one pass, the attention reader far2 with the recipe of fr (comma, pbox, gface, wild), plus four copies of
  tk = turk      tc = tagain, the control: as many lines, once more from the real receipts we already had (SROIE)
DECIDES: tk - tc, "found" on the 423 WildReceipt pictures (wildread.py), 2.5 standard errors: do Turkish receipts teach to read OTHER receipts?
ADOPT also asks tk - fr at 2 there, and not below -0.3 on CORD 800, srd, SROIE and wear2 (blend.py, fast mode).
On the 3,000 pieces tk is at home: that number only says what is learnt of that source. For many-ocr-12 (now), 17 (fr) and the engines of others these pieces are new, nobody chose
anything with them: their order there is a fair check of the published versions, reported whatever it says. Limit: single lines, one country, letters of ours only.
"""
import io, json, os, random, re, shutil, sys, zipfile
from multiprocessing import Pool
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from data import D, H, LMAX, STOI, WMAX, clean

RAW = Path(__file__).resolve().parents[3] / "turk" / "repo.zip"


def lines(c):
    z = zipfile.ZipFile(RAW); N = {n for n in z.namelist() if "/OCR Dataset/" in n}
    key = lambda n: [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", n.rsplit("/", 1)[1])]
    for n in sorted((n for n in N if n.endswith(".tif")), key=key):
        t = n[:-4] + ".gt.txt"; c["pieces"] += 1
        if t not in N: c["no text"] += 1; continue
        s = z.read(t).decode("utf-8-sig", "replace").strip()
        if not s: c["empty"] += 1; continue
        if "\n" in s: c["two rows"] += 1; continue
        if clean(s) != s:
            c["letters we do not have"] += 1; c.update("no: " + v for v in set(s) if v not in STOI); continue
        if len(s) > LMAX: c["long"] += 1; continue
        try: im = Image.open(io.BytesIO(z.read(n))).convert("L")
        except Exception: c["bad picture"] += 1; continue
        w = max(8, round(im.width * H / im.height))
        if im.height < 8 or w > WMAX - 8 or w < 4 * len(s): c["shape"] += 1; continue
        a = np.asarray(im, np.uint8); o = np.full((H, WMAX), int(np.median(a[:, [0, -1]])), np.uint8)
        o[:, :w] = np.asarray(im.resize((w, H), Image.BILINEAR)); c["usable"] += 1
        yield n.rsplit("/", 1)[1], o, w, s, im.height


ROOT = Path(__file__).resolve().parents[2]; TEST, GAP = 3000, 60; SEEDS = [int(v) for v in os.environ.get("TURKSEEDS", "10,11,12,13").split(",")]; SET = os.environ.get("TURKSET", "turk_test.json"); TAG = "_val" if "val" in SET else ""; COMMA = re.compile(r"^\*?\d{1,3}(?:\.?\d{3})*,\d\d$")


def job(a):
    lo, names = a; import cv2; cv2.setNumThreads(1)
    from bench_real import prep
    from many_ocr import Reader
    T = json.load(open(ROOT / SET, encoding="utf-8"))[lo:lo + 100]; z = zipfile.ZipFile(RAW); d = "Receipt-Dataset-main/OCR Dataset/"
    X = [prep(np.asarray(Image.open(io.BytesIO(z.read(d + n))).convert("L"), np.uint8)) for n, _ in T]; out = {}
    for n in names: m = Reader("fast", models=ROOT / f"models_x/{n}").m[0]; out[n] = [m(x)[0] for x in X]
    return out


def show(F, names):
    T = [t for _, t in json.load(open(ROOT / SET, encoding="utf-8"))]; R = {}
    for f in F: R.update(json.load(open(ROOT / f, encoding="utf-8")))
    n = len(T); g = np.arange(n) // 20; k = g.max() + 1; b = np.random.default_rng(0).integers(0, k, (4000, k))                 # a receipt is about twenty pieces: blocks, not lines, are drawn
    for what, ok in (("all lines", np.ones(n, bool)), ("amounts with a comma", np.array([bool(COMMA.match(t)) for t in T]))):
        m = np.bincount(g, ok, k); V = {}
        for a in names:
            s = [q for q in (a, *(f"{a}_{v}" for v in SEEDS)) if q in R] or [q for q in (f"{a}_{v}" for v in (10, 11, 12, 13)) if q in R]; h = np.mean([[x.strip() == t for x, t in zip(R[q], T)] for q in s], 0) * ok; c = np.bincount(g, h, k); V[a] = (100 * c.sum() / m.sum(), 100 * c[b].sum(1) / m[b].sum(1), len(s))
        for a, v in V.items(): print(f"{what:22s}{int(ok.sum()):5d}  {a:22s} {v[0]:.2f}  {v[0] - V[names[0]][0]:+.2f}+-{(v[1] - V[names[0]][1]).std():.2f}  readers {v[2]}")
    print("TURKSHOW")


def main():
    if sys.argv[1] == "prep":
        from bench import OUT
        from bench_real import export
        from int8 import make
        from v36_prep import folder
        for s in (10, 11):
            for k in ("tk", "tc"): n = f"{k}_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); folder(n, dict(read_a=n, big_a="gx_b"))
        print("TURKPREP"); return
    if sys.argv[1] == "read":
        with Pool(8) as p: Q = p.map(job, [(i, sys.argv[3:]) for i in range(0, TEST, 100)], chunksize=1)
        json.dump({n: [x for q in Q for x in q[n]] for n in sys.argv[3:]}, open(ROOT / sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("TURKREAD"); return
    if sys.argv[1] == "show": show([f for f in (f"results_turk{TAG}.json", f"results_turk_ref{TAG}.json") if (ROOT / f).exists()], sys.argv[2:]); return
    c = Counter(); R = list(lines(c)); print(dict(c.most_common(40)))
    print("median height", np.median([r[4] for r in R]), "different texts", len({r[3] for r in R}), "with letters", sum(any(v.isalpha() for v in r[3]) for r in R),
          "comma between digits", sum(bool(re.search(r"\d,\d", r[3])) for r in R), "point between digits", sum(bool(re.search(r"\d\.\d", r[3])) for r in R))
    if sys.argv[1] == "look":
        from coru import sheet
        sheet(random.Random(0).sample(R, 60), "turk_sample.png")
        print("in order:", [r[3] for r in R[:40]]); print("in the middle:", [r[3] for r in R[len(R) // 2:len(R) // 2 + 40]])
    if sys.argv[1] == "build":
        def save(name, X, W, Y, L): np.savez(D / f"{name}.npz", X=X, W=W, Y=Y, L=L); print(name, len(L), flush=True)
        json.dump([(r[0], r[3]) for r in R[-TEST:]], open(ROOT / "turk_test.json", "w", encoding="utf-8"), ensure_ascii=False); K = R[:-TEST - GAP]; Y = np.zeros((len(K), LMAX), np.uint8)
        for i, r in enumerate(K): Y[i, :len(r[3])] = [STOI[v] for v in r[3]]
        save("turk", np.stack([r[1] for r in K]), np.array([r[2] for r in K], np.int16), Y, np.array([len(r[3]) for r in K], np.uint8))
        z = np.load(D / "real_train32.npz"); k = np.random.default_rng(8).permutation(len(z["L"]))[:len(K)]; assert len(k) == len(K); save("tagain", *(z[q][k] for q in "XWYL")); print("TURKDONE")


if __name__ == "__main__": main()
