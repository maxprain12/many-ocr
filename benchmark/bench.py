"""Accuracy and one-core latency, ONNX Runtime, batch 1. Operating points are chosen on validation, reported on test."""
import json, os, sys, time

import numpy as np
import onnxruntime as ort
import torch
from rapidfuzz.distance import Levenshtein

from data import CHARS, D, NCLS, ROOT
from model import MASK, READERS, Reader, Refiner, doubt, nparams
from symbols import TOK
from train import NVAL, augment

OUT = ROOT / "onnx"
TAUS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02)          # refine when doubt > tau


def export():
    OUT.mkdir(exist_ok=True)
    info = {}
    for n in ("small", "big"):
        m = Reader(**READERS[n]).eval(); m.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt", map_location="cpu"))
        torch.onnx.export(m, (torch.zeros(1, 1, 32, 256),), str(OUT / f"{n}.onnx"), input_names=["x"], output_names=["h", "lg"],
                          dynamic_axes={"x": {3: "w"}, "h": {1: "t"}, "lg": {1: "t"}}, opset_version=17, dynamo=False)
        info[n] = nparams(m)
        if n == "small": d = m.d
    for n in ("plain2", "diffusion2"):
        m = Refiner(d).eval(); m.load_state_dict(torch.load(ROOT / f"ckpt/{n}.pt", map_location="cpu"))
        torch.onnx.export(m, (torch.zeros(1, 64, d), torch.zeros(1, 64, dtype=torch.long)), str(OUT / f"{n}.onnx"),
                          input_names=["h", "s"], output_names=["lg"],
                          dynamic_axes={"h": {1: "t"}, "s": {1: "t"}, "lg": {1: "t"}}, opset_version=17, dynamo=False)
        info[n] = nparams(m)
    return info


def sess(n):
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; q = f"{n}_{os.environ.get('OCR_QUANT', '')}"      # int8.py: whole-number copies, when asked for
    if os.environ.get("OCR_QUANT") and (OUT / f"{q}.onnx").exists(): n = q
    return ort.InferenceSession(str(OUT / f"{n}.onnx"), o, providers=["CPUExecutionProvider"])


def soft(l):
    e = np.exp(l - l.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def text(a):
    k = np.r_[True, a[1:] != a[:-1]] & (a > 0)
    return "".join(TOK[i] for i in a[k])


class Sys:
    def __init__(s, reader, ref=None, mode=None, tau=0., K=1, splice=True):
        s.r, s.f, s.mode, s.tau, s.K, s.splice = reader, ref, mode, tau, K, splice
        s.calls = 0

    def __call__(s, x):
        h, lg = s.r.run(None, {"x": x})
        if s.f is None:
            return text(lg[0].argmax(-1))
        q0, a = (v[0].numpy() for v in doubt(torch.from_numpy(soft(lg))))
        low = q0 > s.tau
        if not low.any():                       # every frame is sure: no refinement
            return text(a)
        T = len(a)
        if s.mode == "plain":                      # same refiner size, no diffusion state
            s.calls += 1
            b = s.f.run(None, {"h": h, "s": np.full((1, T), MASK, np.int64)})[0][0].argmax(-1)
            return text(np.where(s.win(low), b, a) if s.splice else b)
        m = s.win(low); st = np.where(m, MASK, a)
        for k in range(s.K):
            Q = soft(s.f.run(None, {"h": h, "s": st[None].astype(np.int64)})[0][0]); s.calls += 1
            b, q = Q.argmax(-1), Q.max(-1)
            if s.splice: b = np.where(m, b, a); q = np.where(m, q, 1.)
            if k == s.K - 1:
                return text(b)
            keep = int(m.sum() * (1 - (k + 1) / s.K))            # re-mask the least certain frames
            st = b.copy()
            if keep: st[np.argsort(q)[:keep]] = MASK

    @staticmethod
    def win(low):
        m = low.copy(); m[1:] |= low[:-1]; m[:-1] |= low[1:]
        return m


def load(split, n):
    z = np.load(D / ("test.npz" if split == "test" else "train.npz"))
    s = slice(0, n) if split == "test" else slice(len(z["W"]) - NVAL, len(z["W"]) - NVAL + n)
    X, W, Y, L = (z[k][s] for k in "XWYL")
    A = augment(torch.from_numpy(X), torch.Generator().manual_seed(5)).numpy()
    xs = [A[i:i + 1, :, :, :min(384, (int(W[i]) + 16 + 7) // 8 * 8)].copy() for i in range(len(W))]
    return xs, ["".join(CHARS[c - 1] for c in Y[i, :L[i]]) for i in range(len(W))]


def score(sy, xs, ys):
    sy.calls = 0
    out = [sy(x) for x in xs]
    ed = np.array([Levenshtein.distance(o, y) for o, y in zip(out, ys)])
    return ed, dict(cer=100 * ed.sum() / sum(map(len, ys)), line_acc=100 * float((ed == 0).mean()), ref_calls=sy.calls / len(xs)), out


def main():
    import ctypes
    k32 = ctypes.windll.kernel32; k32.GetCurrentProcess.restype = ctypes.c_void_p
    ok = k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.c_size_t(1 << 4))
    print("pinned to one logical core:", bool(ok), flush=True)
    torch.set_num_threads(1)
    par = export()
    S = {n: sess(n) for n in ("small", "big", "plain2", "diffusion2")}
    vx, vy = load("val", 2000)
    cand = {}
    for mode in ("plain", "diffusion"):
        for tau, sp in [(t, True) for t in TAUS] + [(0.1, False), (-1., False)]:
            for K in ((1,) if mode == "plain" or tau < 0 else (1, 2)):
                m = score(Sys(S["small"], S[mode + "2"], mode, tau, K, sp), vx, vy)[1]
                cand[mode, tau, K, sp] = m; print("val", mode, tau, K, sp, m, flush=True)
    pick = lambda f: min((k for k in cand if f(k)), key=lambda k: (round(cand[k]["cer"], 2), cand[k]["ref_calls"]))
    sel = {"reader-small": Sys(S["small"]), "reader-big": Sys(S["big"])}
    for lab, f in {"plain (always)": lambda k: k[0] == "plain" and k[1] < 0, "plain (gated)": lambda k: k[0] == "plain" and k[1] > 0,
                   "diffusion (gated, K=1)": lambda k: k[0] == "diffusion" and k[1] > 0 and k[2] == 1,
                   "diffusion (gated, K>1)": lambda k: k[0] == "diffusion" and k[1] > 0 and k[2] > 1}.items():
        k = pick(f); sel[f"{lab} tau={k[1]} K={k[2]}"] = Sys(S["small"], S[k[0] + "2"], *k)
    tx, ty = load("test", 4000)
    res, eds = {}, {}
    for n, sy in sel.items():
        eds[n], res[n], _ = score(sy, tx, ty)
    lat = {n: [] for n in sel}                                     # interleaved so drift hits every system alike
    for n, sy in sel.items(): [sy(x) for x in tx[:50]]
    for rep in range(3):
        for x in tx[:1000]:
            for n, sy in sel.items():
                t = time.perf_counter(); sy(x); lat[n].append(time.perf_counter() - t)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(ty), (2000, len(ty)))
    ln = np.array(list(map(len, ty))); base = eds["reader-small"]
    for n in sel:
        a = 1000 * np.array(lat[n]).reshape(3, -1).min(0)
        d = 100 * (eds[n] - base)[idx].sum(1) / ln[idx].sum(1)
        res[n].update(ms_mean=float(a.mean()), ms_p90=float(np.quantile(a, .9)), dcer_ci=[float(q) for q in np.quantile(d, [.025, .975])],
                      params=par["small"] + (par["plain2"] if "tau" in n else 0) if n != "reader-big" else par["big"])
        print("TEST", n, json.dumps(res[n]), flush=True)
    dn = [n for n in sel if n.startswith("diffusion")]
    for n in dn:
        for o in ("reader-big", next(q for q in sel if q.startswith("plain (always)")), next(q for q in sel if q.startswith("plain (gated)"))):
            d = 100 * (eds[n] - eds[o])[idx].sum(1) / ln[idx].sum(1)
            print("PAIRED", n, "minus", o, [round(float(q), 3) for q in np.quantile(d, [.025, .5, .975])])
            res[n]["vs " + o] = [float(q) for q in np.quantile(d, [.025, .5, .975])]
    (ROOT / "results.json").write_text(json.dumps(res, indent=1))
    print("DONE")


def dump(n=4000):
    xs, ys = load("test", n)
    X = np.zeros((n, 32, 384), np.float32)
    for i, x in enumerate(xs): X[i, :, :x.shape[3]] = x[0, 0]
    np.savez(ROOT / "ref_test.npz", X=X, W=[x.shape[3] for x in xs], T=np.array(ys))


if __name__ == "__main__":
    dump() if "--dump" in sys.argv else main()
