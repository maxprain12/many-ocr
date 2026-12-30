"""H93: a second opinion on the photographs nobody labelled (wild.py). Our jury taught them to our reader and passed on its own mistakes; PP-OCRv6 small (Apache 2.0)
never saw our data and fails elsewhere. It is used only to name training lines, never to read for us. Photos of CORU / ReceiptSense (CC BY 4.0). No CORD, no SROIE.
  python tools/run.py outside read     (.venv-ref)  outside.json: its text and score for every strip of wild_raw
  python tools/run.py outside build    (.venv)      data/wild_out.npz   the SAME lines as wild.npz; where it is sure (>= .95) and differs from the jury, its letters (spaces stay the jury's)
                                          data/wild_hard.npz  as wild_out, but the easiest lines leave and as many come in that the jury had thrown away as doubtful
  python tools/run.py outside show OUT              wo_* (wild_out), wh_* (wild_hard) against wj_* (wild), 3 seeds, 800 CORD validation receipts"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; SURE = .95


def job(f):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    e = RapidOCR(params={"Rec.ocr_version": OCRVersion["PPOCRV6"], "Rec.model_type": ModelType["SMALL"], "Rec.lang_type": LangRec["CH"], "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                         "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error", "Global.text_score": 0.0})
    z = np.load(f, allow_pickle=True); X, W = z["X"], z["W"]; o = []
    for x, w in zip(X, W):
        r = e(np.repeat(x[:, :max(8, w)][..., None], 3, 2), use_det=False, use_cls=False, use_rec=True); o.append((r.txts[0], round(float(r.scores[0]), 4)) if r.txts else ("", 0.))
    return o


def blend(jury, out):
    """the letters of out with the spaces of the jury"""
    from rapidfuzz.distance import Levenshtein as Lv
    t = ""
    for o in Lv.opcodes(jury, out):
        a, b = jury[o.src_start:o.src_end], out[o.dest_start:o.dest_end]
        t += a if o.tag == "equal" or (not b and not a.strip()) else "" if (not a and not b.strip()) else b
    return " ".join(t.split())


def build():
    from collections import Counter
    from rapidfuzz.distance import Levenshtein as Lv
    from data import D, LMAX, STOI, clean
    from wild import fine, load
    X, W, T = load(); R = json.loads((ROOT / "outside.json").read_text(encoding="utf-8")); assert len(R) == len(T); z = np.load(D / "wild.npz"); n = len(z["L"])
    ok = lambda i, cut: T[i][2] > cut and fine(T[i][1]) and fine(T[i][3]) and W[i] >= 4 * max(len(T[i][1]), len(T[i][3]))
    cut = next(c for c in (-.03, -.05, -.08, -.1, -.12, -.15, -.2) if sum(ok(i, c) for i in range(len(T))) == n); K = [i for i in range(len(T)) if ok(i, cut)]; assert (W[K] == z["W"]).all(); bare = lambda t: t.replace(" ", "")
    lab, c = {}, Counter(); kinds = Counter()
    for i in K:
        j, (p, s) = T[i][1], R[i]; p = clean(p); u = blend(j, p); lab[i] = j
        if bare(p) == bare(j): c["same"] += 1
        elif s >= SURE and fine(u) and W[i] >= 4 * len(u) and Lv.normalized_distance(j, u) <= .5: lab[i] = u; c["renamed"] += 1; kinds.update((j[o.src_start:o.src_end], u[o.dest_start:o.dest_end]) for o in Lv.opcodes(j, u) if o.tag != "equal")
        else: c["differ, not sure: jury stays"] += 1
    keep = set(K); hard = {}
    for i in range(len(T)):
        if i in keep or not fine(T[i][1]): continue
        p, s = clean(R[i][0]), R[i][1]; u = blend(T[i][1], p)
        if s >= SURE and fine(u) and W[i] >= 4 * len(u) and Lv.normalized_distance(T[i][1], u) <= .5: hard[i] = u
    easy = sorted((i for i in K if bare(clean(R[i][0])) == bare(T[i][1])), key=lambda i: -T[i][2])[:len(hard)]; m = min(len(easy), len(hard)); out = set(easy[:m]); H = [i for i in K if i not in out] + list(hard)[:m]
    print("cut", cut, "lines", n, dict(c), "rescued", len(hard), "in", m); print("most common renamings", kinds.most_common(25))
    for name, k, g in (("wild_out", K, lab), ("wild_hard", H, lab | hard)):
        Y = np.zeros((len(k), LMAX), np.uint8)
        for a, i in enumerate(k): Y[a, :len(g[i])] = [STOI[ch] for ch in g[i]]
        np.savez(D / f"{name}.npz", X=X[k], W=W[k], Y=Y, L=np.array([len(g[i]) for i in k], np.uint8)); print(name, len(k))
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype("arial.ttf", 15); im = Image.new("RGB", (1500, 24 * 36), "white"); d = ImageDraw.Draw(im); r = np.random.default_rng(3)
    for x0, L in ((0, [i for i in K if lab[i] != T[i][1]]), (750, list(hard))):
        for y, i in enumerate(r.choice(L, min(24, len(L)), False)): im.paste(Image.fromarray(X[i][:, :min(330, W[i])]), (x0, 36 * y)); d.text((x0 + 336, 36 * y), T[i][1][:44], fill="gray", font=f); d.text((x0 + 336, 36 * y + 16), (lab | hard)[i][:44], fill="black", font=f)
    im.save("outside_sheet.png"); print("OUTBUILD")


def show(f):
    from cordbig import load
    from foil_look import swapped
    R, W = load(f); P = json.loads((ROOT / f).read_text(encoding="utf-8")); n = len(W); i = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n)[None]; S = ("b10", "b11", "b13")
    f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); key = lambda s: next(c for c in R if c.startswith(f"det2,{s},pb_b,")); G = {p: [key(f"{p}_{s}") for s in S] for p in ("wj", "wo", "wh")}; m = lambda p, i: np.mean([f1(R[c], i) for c in G[p]], 0)
    for p in G: q = np.mean([swapped(P, c).sum(0) for c in G[p]], 0); print(f"{p} F1 {m(p, al)[0]:.2f}  commas as dots {q[0]:.0f}  dots as commas {q[1]:.0f}")
    for t, a, b in (("DECIDES names from outside - from the jury, same lines", "wo", "wj"), ("RESCUE   doubtful lines come in - same lines", "wh", "wo"), ("ADOPT    both - the jury", "wh", "wj")):
        print(f"{t:56s} {m(a, al)[0] - m(b, al)[0]:+.3f}+-{(m(a, i) - m(b, i)).std():.3f}   seeds {' '.join('%+.2f' % (f1(R[u], al)[0] - f1(R[v], al)[0]) for u, v in zip(G[a], G[b]))}")
    print("OUTSHOW")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        F = sorted((ROOT / "wild_raw").glob("*.npz"), key=lambda f: int(f.stem))
        with Pool(8) as p: R = [t for o in p.imap(job, F) for t in o]
        (ROOT / "outside.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("lines", len(R), "OUTREAD")
    elif sys.argv[1] == "build": build()
    else: show(sys.argv[2])
