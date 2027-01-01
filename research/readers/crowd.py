"""H160. Can what several readers know together fit in ONE small reader, at no cost when reading? First part: is there anything to win?
  python tools/run.py crowd soup      the averaged weights, with the statistics of the normalisation taken again on training lines
  python tools/run.py crowd look      the ceiling, on the 210 pictures. Ends with LOOKDONE

WHY     many-ocr has six readers of the same shape and birth (v8_long), 16 million lines each, that differ only in the seed or in how easy lines were dropped: lfo_11 lfo_12 bl_11 bl_12 sl_11 sl_12.
        Alone they tie. The accurate mode shows that readings put together win (+1.68) but it costs 1.59 times the time.
ARMS    cm_11, cm_12   the small reader of many-ocr-19 and its twin. CONTROL = their mean
        crowd6  the mean of the probabilities of the six, frame by frame (same birth, so the letters should fall on the same frames). Six times the work: a CEILING, never a candidate
        crowd8  the same with cm_11 and cm_12 too
        soup6, soup8  ONE network whose weights are the mean of the six / the eight. Costs nothing at all, neither training nor time
        All inside the fast mode of the package: the same detector, big reader and corrector.

Written on 1-1-2027 before reading anything with them. Pictures: the 210 of the training part of WildReceipt that chose T in v63 (every third from the second), at their size. Not the 423 that decide.
TRAIN   crowd6 - control >= +1.0 and >= 3 errors: then a student learns from the six together (distill.py, its own criterion, written before training)
SOUP    a soup goes into that final reading as one more arm if it beats the control here by +0.5 and 2 errors
otherwise this way is closed and something else goes in the queue.
Limits to say: one birth; the 210 have been looked at once."""
import json, shutil, sys
from multiprocessing import Pool

import numpy as np

from stack import ROOT

SIX = ("lfo_11", "lfo_12", "bl_11", "bl_12", "sl_11", "sl_12"); EIGHT = SIX + ("cm_11", "cm_12"); SOUPS = dict(soup6=SIX, soup8=EIGHT); ARMS = ("cm_11", "cm_12", "crowd6", "crowd8", "soup6", "soup8")


def soup():
    import torch
    import comma_train as C, long
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    from model import READERS, Reader
    from nearby import around
    from train import augment
    from train2 import CK, dev
    S = long.Store(f"{C.SRC},cma", {"coru"}); B = S.B[S.at]; rng = np.random.default_rng(160); J = []
    for _ in range(600): b = B[rng.integers(len(B))]; J.append((int(b), rng.choice(np.flatnonzero(B == b), 256)))
    for name, parts in SOUPS.items():
        W = [torch.load(CK / f"{n}.pt", map_location="cpu") for n in parts]; w = {k: sum(x[k].float() for x in W) / len(W) if W[0][k].is_floating_point() else W[0][k] for k in W[0]}
        net = Reader(**READERS["far2"]).to(dev); net.load_state_dict(w); net.train(); torch.manual_seed(160)
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None
        with torch.no_grad():
            for b, i in J: net(augment(around(S.batch(b, S.at[i]).to(dev), True)))
        torch.save(net.state_dict(), CK / f"{name}.pt"); export(name, "far2"); make(name, False, "minmax", "q8m"); shutil.copy(O / f"{name}_q8m.onnx", O / f"{name}_q8.onnx"); print("SOUP", name, flush=True)
    print("SOUPDONE")


class Crowd:
    """several readers that answer as one: the mean of their probabilities; the features for the corrector are those of the first"""
    def __init__(s, first, nets): s.first, s.nets = first, nets

    def run(s, o, x):
        P = 0
        for n in s.nets: l = n.run(["lg"], x)[0]; p = np.exp(l - l.max(-1, keepdims=True)); P = P + p / p.sum(-1, keepdims=True)
        h, lg = s.first.run(["h", "lg"], x); d = dict(h=h, lg=np.log(np.maximum(P / len(s.nets), 1e-9)).astype(lg.dtype)); return [d[k] for k in (o or ("h", "lg"))]


def readers():
    from many_ocr import Reader
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; N = {n: ort.InferenceSession(str(ROOT / f"onnx/{n}_q8.onnx"), o, providers=["CPUExecutionProvider"]) for n in EIGHT + tuple(SOUPS)}
    R = {k: Reader("fast", models=ROOT / "models_x/v63_cm_11") for k in ARMS}
    for k, r in R.items(): r.m[0].r = Crowd(N["cm_11"], [N[n] for n in (SIX if k == "crowd6" else EIGHT)]) if k[:5] == "crowd" else N[k]
    return R


def job(a):
    import cv2; cv2.setNumThreads(1)
    from enlarge import rows
    from realshake import files, picture
    lo, n = a; L = files("train")[1::3][:210]; R = readers(); out = []
    for i in range(lo, min(lo + n, len(L))): f, w = L[i]; im = picture(f); out.append(dict(i=i, words=w, read={k: rows(r.read(im)) for k, r in R.items()}))
    return out


def look():
    import realshake as S
    with Pool(8) as p: P = [x for v in p.imap(job, [(i, 7) for i in range(0, 210, 7)]) for x in v]
    assert len(P) == 210; json.dump(P, open(ROOT / "results_crowd.json", "w", encoding="utf-8"), ensure_ascii=False)
    b = np.random.default_rng(0).integers(0, 210, (4000, 210)); V = {k: S.score(P, lambda r, k=k: r["read"][k]) for k in ARMS}; F = {k: (float(S.found(v)), S.found(v, b)) for k, v in V.items()}; c = [np.mean([F[k][j] for k in ("cm_11", "cm_12")], 0) for j in (0, 1)]
    for k in ARMS: print(f"  {k:7s} {F[k][0]:.2f}   less the control {F[k][0] - c[0]:+.2f}+-{(F[k][1] - c[1]).std():.2f}")
    old = {r["i"]: r["read"]["11|1.0|0"] for r in json.load(open(ROOT / "results_v63pick.json", encoding="utf-8"))}; print("  cm_11 as it was read in v63:", sum(r["read"]["cm_11"] == old[r["i"]] for r in P), "of 210")
    d, e = F["crowd6"][0] - c[0], (F["crowd6"][1] - c[1]).std(); print("ANSWER", "TRAIN" if d >= 1 and d >= 3 * e else "CLOSED", *(k for k in SOUPS if F[k][0] - c[0] >= max(.5, 2 * (F[k][1] - c[1]).std()))); print("LOOKDONE")


if __name__ == "__main__": dict(soup=soup, look=look)[sys.argv[1]]()
