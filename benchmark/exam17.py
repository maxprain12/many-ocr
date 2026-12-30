"""THE EXAM of many-ocr-17 = the fast mode with a small reader that sees the whole line (globalread.py, fr_10) and a bigger one that knows more fonts (gfonts.py, gx_b).
Detector and corrector are those of many-ocr-12.   python tools/run.py exam17      lines (SROIE, CORD, synthetic) and times, in turns with many-ocr-12. One pinned core, machine idle
Pages:  OCR_QUANT=q8 python tools/run.py team test results_17_exam.json solo far17

Written before looking (29-12). Only run if confirm17.py passes. What the exam must say for 17 to REPLACE 12 in the fast mode: pages of CORD (never trained on) better by 2 standard
errors, pages of SROIE not below -0.3. If not, it is published as measured and 12 stays."""
import json, os

import cv2, numpy as np, torch
cv2.setNumThreads(1); torch.set_num_threads(1)

import page_exam as e
from bench import sess
from bench_real import prep
from data import ROOT
from detect import Detect
from q8_exam import row, turns
from real import load
from team import make, read

KEY = "far17#q8"

if __name__ == "__main__":
    e.pin(); os.environ["OCR_QUANT"] = "q8"; Q = {n: make([k]) for n, k in (("12", "solo"), ("17", "far17"))}; os.environ["OCR_QUANT"] = ""; R = {n: next(iter(q.values())) for n, q in Q.items()}

    def paired(o, T, u=str): a, b = (np.array([u(x.strip()) == u(t) for x, t in zip(o[n], T)], float) for n in ("17", "12")); d = 100 * (a - b); return f"17 - 12 {d.mean():+.2f}+-{d.std() / len(d) ** .5:.2f}"
    X, T, S = load("real_test"); T = [str(t) for t in T]; S = np.array([str(s) for s in S])
    for r in R.values(): [r(prep(a)) for a in X[:60]]
    out, ms = turns(X, R, lambda r, a: r(prep(a))); res = {n: {} for n in R}
    for s in ("sroie", "cord"):
        i = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; g = lambda v: [v[j] for j in i]
        for n in R: res[n][s] = row(g(out[n]), g(T), g(ms[n]), u); print(s, n, {k: round(v, 2) for k, v in res[n][s].items()}, flush=True)
        print("  ", s, paired({n: g(out[n]) for n in R}, g(T), u), flush=True)
    f = ROOT / "results_real_test.json"; d = json.loads(f.read_text(encoding="utf-8")); d[KEY] = dict(res["17"], ms_mean=float(np.mean(ms["17"])), ms_p90=float(np.quantile(ms["17"], .9)), out=out["17"]); f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print("real lines, mean ms", {n: round(float(np.mean(v)), 2) for n, v in ms.items()}, flush=True)
    z = np.load(ROOT / "ref_test.npz"); T = [str(t) for t in z["T"]]; A = z["X"]; xs = [A[i][None, None, :, :w].copy() for i, w in enumerate(z["W"])]
    out, ms = turns(xs, R, lambda r, x: r(x))
    for n in R: res[n]["synthetic"] = r = row(out[n], T, ms[n]); print("synthetic", n, {k: round(v, 2) for k, v in r.items()}, flush=True)
    print("  ", paired(out, T)); f = ROOT / "results_synth.json"; d = json.loads(f.read_text()); d[KEY] = dict(res["17"]["synthetic"], ms_p90=float(np.quantile(ms["17"], .9))); f.write_text(json.dumps(d, indent=1))
    P = [p[0] for p in e.chunk(0, e.N, 8)]; D = Detect(sess("det2")); [read(P[0], D, r) for r in Q.values()]; _, ms = turns(P, Q, lambda r, p: read(p, D, r)); e.keep({"far17 q8": ms["17"], "solo q8 beside 17": ms["12"]})
    print("pages", len(P), {n: f"median {np.median(v):.0f} mean {np.mean(v):.0f} ms" for n, v in ms.items()}); print("EXAM17DONE")
