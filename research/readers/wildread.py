"""Single readers on WildReceipt pictures (training list, every third one: the 423 of gapwhy.py), on the boxes of our own detector. No second look, no corrector.
  python tools/run.py wildread read OUT NAME[:big] ...      onnx/NAME_q8.onnx if it exists, else onnx/NAME.onnx; big = read wide, as in the package
  python tools/run.py wildread show OUT A1+A2 B1+B2 ...     "found" and triples (realshake.py), seeds averaged, every group against the first; bootstrap over pictures
Only to measure and to choose: these pictures state no licence, nothing is trained on them or published."""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; DROP = -.2


def job(a):
    lo, names = a
    import cv2, onnxruntime as ort; cv2.setNumThreads(1)
    from many_ocr import engine as E
    from data import CHARS
    from realshake import files, picture
    P = json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8"))[lo:lo + 12]; F = files("train")[::3]; o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; S = {}; out = []
    for n in names: k = n.partition(":")[0]; f = ROOT / f"onnx/{k}_q8.onnx"; S[n] = ort.InferenceSession(str(f if f.exists() else ROOT / f"onnx/{k}.onnx"), o, providers=["CPUExecutionProvider"])
    for r in P:
        f, w = F[r["i"]]; assert w == r["words"]; g = E.lamp(cv2.cvtColor(np.ascontiguousarray(picture(f)), cv2.COLOR_RGB2GRAY)); X = [E.cut(g, np.array(q, np.float32), *E.CUTS[0]) for q in r["boxes"]["ours"]]; d = {}
        for n, s in S.items():
            v = []
            for x in X:
                if x is None: v.append(None); continue
                _, (t, _, c) = E.soft(s.run(["lg"], {"x": E.wider(x) if n.endswith(":big") else x})[0][0]); v.append(["".join(CHARS[k - 1] for k, _, _ in E.runs(t)).strip(), round(c, 4)])
            d[n] = v
        out.append(dict(i=r["i"], words=w, rows=r["rows"]["ours"], x=[min(p[0] for p in q) for q in r["boxes"]["ours"]], read=d))
    return out


def main():
    what, f = sys.argv[1:3]; f = ROOT / f
    if what == "read":
        n = len(json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8")))
        with Pool(10) as p: R = [x for v in p.imap(job, [(i, sys.argv[3:]) for i in range(0, n, 12)]) for x in v]
        json.dump(R, open(f, "w", encoding="utf-8"), ensure_ascii=False); print("WILDREAD", len(R)); return
    from realshake import found, printed, score, trip
    R = json.load(open(f, encoding="utf-8")); G = [g.split("+") for g in sys.argv[3:]]; n = len(R); al = np.arange(n); b = np.random.default_rng(0).integers(0, n, (4000, n))
    V = {k: score(R, lambda r, k=k: printed(r, r["read"][k])) for g in G for k in g}; m = lambda fn, g, i: np.mean([fn(V[k], i) for k in g], 0); print(n, "pictures; found, triples; difference with the first")
    for g in G: print(f"{'+'.join(g):34s} {m(found, g, al):.2f} {m(trip, g, al):.2f}   " + "   ".join(f"{m(fn, g, al) - m(fn, G[0], al):+.2f}+-{(m(fn, g, b) - m(fn, G[0], b)).std():.2f}" for fn in (found, trip)) + "   seeds " + " ".join(f"{found(V[k]):.2f}" for k in g))
    print("WILDSHOW")


if __name__ == "__main__": main()
