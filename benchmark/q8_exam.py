"""THE EXAM of many-ocr-12 = many-ocr-09 with its two readers in whole numbers of 8 bits. Lines (SROIE, CORD, synthetic) and times; the original weights
read each line and page in turns with it, so the times compare. One pinned core, machine idle.   python tools/run.py q8_exam
Pages are scored apart:  OCR_QUANT=q8 python tools/run.py team test results_q8_exam.json solo"""
import json, os, time

import cv2, numpy as np, torch
cv2.setNumThreads(1); torch.set_num_threads(1)
from rapidfuzz.distance import Levenshtein

import page_exam as e
from bench import sess
from bench_real import prep
from data import ROOT
from detect import Detect
from q8_lines import make
from real import load
from team import make as pages_make, read

KEY = "pb_10@pb_b~pb_diff_s0:1#q8"


def turns(xs, R, f):
    out, ms = {n: [] for n in R}, {n: [] for n in R}
    for i, x in enumerate(xs):
        for n in list(R)[::1 if i % 2 else -1]: t = time.perf_counter(); o = f(R[n], x); ms[n].append(1000 * (time.perf_counter() - t)); out[n].append(o)
    return out, ms


def row(o, T, ms, u=str):
    ed = np.array([Levenshtein.distance(u(a.strip()), u(b)) for a, b in zip(o, T)]); return dict(line_acc=100 * float((ed == 0).mean()), cer=100 * float(ed.sum()) / sum(map(len, T)), n=len(T), ms_mean=float(np.mean(ms)))


def paired(o, T, u=str):
    a, b = (np.array([u(x.strip()) == u(t) for x, t in zip(o[n], T)], float) for n in ("q8", "fp32")); d = 100 * (a - b); return f"q8 - fp32 {d.mean():+.2f}+-{d.std() / len(d) ** .5:.2f}"


if __name__ == "__main__":
    e.pin(); R = {"fp32": make(""), "q8": make("q8")}; X, T, S = load("real_test"); T = [str(t) for t in T]; S = np.array([str(s) for s in S])
    for r in R.values(): [r(prep(a)) for a in X[:60]]
    out, ms = turns(X, R, lambda r, a: r(prep(a))); res = {}
    for s in ("sroie", "cord"):
        i = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; g = lambda v: [v[j] for j in i]
        for n in R: r = row(g(out[n]), g(T), g(ms[n]), u); print(s, n, {k: round(v, 2) for k, v in r.items()}, flush=True); res.setdefault(n, {})[s] = r
        print("  ", s, paired({n: g(out[n]) for n in R}, g(T), u), flush=True)
    f = ROOT / "results_real_test.json"; d = json.loads(f.read_text(encoding="utf-8")); d[KEY] = dict(res["q8"], ms_mean=float(np.mean(ms["q8"])), ms_p90=float(np.quantile(ms["q8"], .9)), out=out["q8"]); f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print("real lines, mean ms", {n: round(float(np.mean(v)), 2) for n, v in ms.items()}, flush=True)
    z = np.load(ROOT / "ref_test.npz"); T = [str(t) for t in z["T"]]; xs = [z["X"][i][None, None, :, :w].copy() for i, w in enumerate(z["W"])] if len(z["W"]) < 50 else (lambda A: [A[i][None, None, :, :w].copy() for i, w in enumerate(z["W"])])(z["X"])
    out, ms = turns(xs, R, lambda r, x: r(x))
    for n in R: r = row(out[n], T, ms[n]); print("synthetic", n, {k: round(v, 2) for k, v in r.items()}, flush=True)
    print("  ", paired(out, T)); f = ROOT / "results_synth.json"; d = json.loads(f.read_text()); d[KEY] = dict(r, ms_p90=float(np.quantile(ms["q8"], .9))); f.write_text(json.dumps(d, indent=1))
    P = [p[0] for p in e.chunk(0, e.N, 8)]; D = Detect(sess("det2")); Q = {}
    for q in ("", "q8"): os.environ["OCR_QUANT"] = q; Q[q or "fp32"] = pages_make(["solo"])
    os.environ["OCR_QUANT"] = ""; [read(P[0], D, r) for r in Q.values()]; _, ms = turns(P, Q, lambda r, p: read(p, D, r)); e.keep({"solo fp32": ms["fp32"], "solo q8": ms["q8"]})
    print("pages", len(P), {n: f"median {np.median(v):.0f} mean {np.mean(v):.0f} ms" for n, v in ms.items()}); print("Q8EXAMDONE")
