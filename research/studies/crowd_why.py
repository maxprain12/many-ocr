"""H160, looked at AFTER the answer (CLOSED), decides nothing: why do six readers together read worse than one? Each of the six alone on the same 210 pictures,
and on the lines of those pictures how often two readers put the same letter on the same frame."""
import json
from multiprocessing import Pool

import numpy as np

from crowd import EIGHT, SIX
from stack import ROOT


def nets():
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; return {n: ort.InferenceSession(str(ROOT / f"onnx/{n}_q8.onnx"), o, providers=["CPUExecutionProvider"]) for n in EIGHT}


def job(a):
    import cv2; cv2.setNumThreads(1)
    from enlarge import rows
    from many_ocr import Reader, engine as E
    from realshake import files, picture
    lo, n = a; L = files("train")[1::3][:210]; N = nets(); r = Reader("fast", models=ROOT / "models_x/v63_cm_11"); out = []; got = []

    class Spy:
        def run(s, o, x): got.append(x["x"]); return N["cm_11"].run(o, x)
    for i in range(lo, min(lo + n, len(L))):
        f, w = L[i]; im = picture(f); d = dict(i=i, words=w, read={})
        for k in SIX: r.m[0].r = N[k]; d["read"][k] = rows(r.read(im))
        got.clear(); r.m[0].r = Spy(); p = r.read(im); d["lines"] = [len(p.lines), len(p.doubtful)]; c = np.zeros(4)
        for x in got[::5]:
            A = {k: N[k].run(["lg"], {"x": x})[0][0].argmax(-1) for k in SIX}; T = {k: [q[0] for q in E.runs(v)] for k, v in A.items()}
            for k in SIX[1:]:
                if T[k] == T[SIX[0]]: u = (A[k] > 0) | (A[SIX[0]] > 0); c += [1, u.sum(), (u & (A[k] == A[SIX[0]])).sum(), sum(abs(p[1] - q[1]) > 0 for p, q in zip(E.runs(A[k]), E.runs(A[SIX[0]])))/max(1, len(T[k]))]
        d["same"] = c.tolist(); out.append(d)
    return out


if __name__ == "__main__":
    import realshake as S
    with Pool(8) as p: P = [x for v in p.imap(job, [(i, 7) for i in range(0, 210, 7)]) for x in v]
    for k in SIX: print(f"  {k} alone {float(S.found(S.score(P, lambda r, k=k: r['read'][k]))):.2f}")
    c = np.sum([r["same"] for r in P], 0); print(f"  pairs of readings with the SAME text {int(c[0])}: of the frames where either writes a letter, the same letter on the same frame in {100 * c[2] / c[1]:.1f} %; letters that start on another frame {100 * c[3] / c[0]:.1f} %")
    Q = json.load(open(ROOT / "results_crowd.json", encoding="utf-8")); print("  rows printed by page:", {k: round(float(np.mean([len(r["read"][k]) for r in Q])), 2) for k in Q[0]["read"]}); print("WHYDONE")
