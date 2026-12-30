"""THE EXAM of many-ocr-13 = the net of many-ocr-12 whose readers also studied folded receipts and real photographs labelled by our own jury (wild.py).
Lines (SROIE, CORD, synthetic) and times, in turns with many-ocr-12. One pinned core, machine idle.   python tools/run.py exam13
Pages are scored apart:  OCR_QUANT=q8 python tools/run.py team test results_13_exam.json wsolo"""
import json, os

import cv2, numpy as np, torch
cv2.setNumThreads(1); torch.set_num_threads(1)

import page_exam as e
import q8_lines
from bench import sess
from bench_real import prep
from data import ROOT
from detect import Detect
from q8_exam import row, turns
from real import load
from team import make as pages_make, read

OLD, NEW = ("pb_10", "pb_b", "pb_diff_s0"), ("wj_b10", "wj_bb", "fd_diff_s0"); KEY = "wj_b10@wj_bb~fd_diff_s0:1#q8"


def mk(n): q8_lines.N = n; return q8_lines.make("q8")


def paired(o, T, u=str):
    a, b = (np.array([u(x.strip()) == u(t) for x, t in zip(o[n], T)], float) for n in ("13", "12")); d = 100 * (a - b); return f"13 - 12 {d.mean():+.2f}+-{d.std() / len(d) ** .5:.2f}"


if __name__ == "__main__":
    e.pin(); R = {"12": mk(OLD), "13": mk(NEW)}; X, T, S = load("real_test"); T = [str(t) for t in T]; S = np.array([str(s) for s in S])
    for r in R.values(): [r(prep(a)) for a in X[:60]]
    out, ms = turns(X, R, lambda r, a: r(prep(a))); res = {}
    for s in ("sroie", "cord"):
        i = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; g = lambda v: [v[j] for j in i]
        for n in R: r = row(g(out[n]), g(T), g(ms[n]), u); print(s, n, {k: round(v, 2) for k, v in r.items()}, flush=True); res.setdefault(n, {})[s] = r
        print("  ", s, paired({n: g(out[n]) for n in R}, g(T), u), flush=True)
    f = ROOT / "results_real_test.json"; d = json.loads(f.read_text(encoding="utf-8")); d[KEY] = dict(res["13"], ms_mean=float(np.mean(ms["13"])), ms_p90=float(np.quantile(ms["13"], .9)), out=out["13"]); f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print("real lines, mean ms", {n: round(float(np.mean(v)), 2) for n, v in ms.items()}, flush=True)
    z = np.load(ROOT / "ref_test.npz"); T = [str(t) for t in z["T"]]; A = z["X"]; xs = [A[i][None, None, :, :w].copy() for i, w in enumerate(z["W"])]
    out, ms = turns(xs, R, lambda r, x: r(x)); q = {n: row(out[n], T, ms[n]) for n in R}
    for n in R: print("synthetic", n, {k: round(v, 2) for k, v in q[n].items()}, flush=True)
    print("  ", paired(out, T)); f = ROOT / "results_synth.json"; d = json.loads(f.read_text()); d[KEY] = dict(q["13"], ms_p90=float(np.quantile(ms["13"], .9))); f.write_text(json.dumps(d, indent=1))
    P = [p[0] for p in e.chunk(0, e.N, 8)]; D = Detect(sess("det2")); Q = {}; os.environ["OCR_QUANT"] = "q8"
    for n, k in (("12", "solo"), ("13", "wsolo")): Q[n] = pages_make([k])
    os.environ["OCR_QUANT"] = ""; [read(P[0], D, r) for r in Q.values()]; _, ms = turns(P, Q, lambda r, p: read(p, D, r)); e.keep({"wsolo q8": ms["13"]})
    print("pages", len(P), {n: f"median {np.median(v):.0f} mean {np.mean(v):.0f} ms" for n, v in ms.items()}); print("EXAM13DONE")
