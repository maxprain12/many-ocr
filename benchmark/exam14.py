"""THE EXAM of many-ocr-14 = many-ocr-12 plus the eye (eye.py) that looks again at every comma or dot between digits. The readers and the corrector are untouched.
many-ocr-15 = many-ocr-11 (the jury, whole pages only) plus the same eye and the sums of the receipt (balance.py): here, only its time per page.
Lines (SROIE, CORD, synthetic) and times, in turns with many-ocr-12. One pinned core, machine idle.   python tools/run.py exam14
Pages are scored apart:  OCR_QUANT=q8 python tools/run.py team test results_14_exam.json solo esolo lsolo esoloplain team+ eteam+$"""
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

KEY = "pb_10@pb_b~pb_diff_s0:1+eye#q8"; NAMES = {"12": "solo", "14": "esolo"}


def get(k): os.environ["OCR_QUANT"] = "q8"; r = make([k]); os.environ["OCR_QUANT"] = ""; return r


def paired(o, T, u=str):
    a, b = (np.array([u(x.strip()) == u(t) for x, t in zip(o[n], T)], float) for n in ("14", "12")); d = 100 * (a - b); return f"14 - 12 {d.mean():+.2f}+-{d.std() / len(d) ** .5:.2f}   lines the eye changed {sum(x != y for x, y in zip(o['14'], o['12']))}"


if __name__ == "__main__":
    e.pin(); Q = {n: get(k) for n, k in NAMES.items()}; R = {n: Q[n][k] for n, k in NAMES.items()}; X, T, S = load("real_test"); T = [str(t) for t in T]; S = np.array([str(s) for s in S])
    for r in R.values(): [r(prep(a)) for a in X[:60]]
    out, ms = turns(X, R, lambda r, a: r(prep(a))); res = {}
    for s in ("sroie", "cord"):
        i = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; g = lambda v: [v[j] for j in i]
        for n in R: r = row(g(out[n]), g(T), g(ms[n]), u); print(s, n, {k: round(v, 2) for k, v in r.items()}, flush=True); res.setdefault(n, {})[s] = r
        print("  ", s, paired({n: g(out[n]) for n in R}, g(T), u), flush=True)
    f = ROOT / "results_real_test.json"; d = json.loads(f.read_text(encoding="utf-8")); d[KEY] = dict(res["14"], ms_mean=float(np.mean(ms["14"])), ms_p90=float(np.quantile(ms["14"], .9)), out=out["14"]); f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print("real lines, mean ms", {n: round(float(np.mean(v)), 2) for n, v in ms.items()}, flush=True)
    z = np.load(ROOT / "ref_test.npz"); T = [str(t) for t in z["T"]]; A = z["X"]; xs = [A[i][None, None, :, :w].copy() for i, w in enumerate(z["W"])]
    out, ms = turns(xs, R, lambda r, x: r(x)); q = {n: row(out[n], T, ms[n]) for n in R}
    for n in R: print("synthetic", n, {k: round(v, 2) for k, v in q[n].items()}, flush=True)
    print("  ", paired(out, T)); f = ROOT / "results_synth.json"; d = json.loads(f.read_text()); d[KEY] = dict(q["14"], ms_p90=float(np.quantile(ms["14"], .9))); f.write_text(json.dumps(d, indent=1))
    P = [p[0] for p in e.chunk(0, e.N, 8)]; D = Detect(sess("det2")); Q |= {"11": get("team+"), "15": get("eteam+$")}; [read(P[0], D, r) for r in Q.values()]; _, ms = turns(P, Q, lambda r, p: read(p, D, r)); e.keep({"esolo q8": ms["14"], "eteam+$ q8": ms["15"]})
    print("pages", len(P), {n: f"median {np.median(v):.0f} mean {np.mean(v):.0f} ms" for n, v in ms.items()}); print("EXAM14DONE")
