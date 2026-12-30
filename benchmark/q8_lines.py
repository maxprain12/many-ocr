"""H69: many-ocr-09 in whole numbers of 8 bits, on LINES. Same weights; both versions read every line one after the other, one pinned core.   python tools/run.py q8_lines"""
import json, os, time

import numpy as np
import torch

from bench import sess
from bench_real import prep
from correct import Correct
from data import ROOT
from page_exam import pin
from real import load

N = ("pb_10", "pb_b", "pb_diff_s0")


def make(tag):
    os.environ["OCR_QUANT"] = tag; r = Correct(*(sess(n) for n in N), 1); os.environ["OCR_QUANT"] = ""; return r


if __name__ == "__main__":
    pin(); torch.set_num_threads(1); X, T, S = load("real_val"); S = np.array([str(s) for s in S]); R = {"fp32": make(""), "q8": make("q8")}; out = {n: [] for n in R}; ms = {n: [] for n in R}
    for r in R.values(): [r(prep(a)) for a in X[:60]]
    for i, a in enumerate(X):
        for n in list(R)[::1 if i % 2 else -1]: t = time.perf_counter(); o = R[n](prep(a)); ms[n].append(1000 * (time.perf_counter() - t)); out[n].append(o)
    doc = np.load(ROOT / "data/real_val.npz")["doc"]; res = {}
    for s in ("sroie", "cord"):
        k = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; H = {n: np.array([u(out[n][i].strip()) == u(str(T[i])) for i in k], float) for n in R}; d = 100 * (H["q8"] - H["fp32"])
        g = np.unique(doc[k], return_inverse=True)[1]; c = np.bincount(g, d); m = np.bincount(g).astype(float); b = np.random.default_rng(0).integers(0, len(m), (4000, len(m))); se = (c[b].sum(1) / m[b].sum(1)).std()
        print(s, len(k), {n: round(100 * H[n].mean(), 2) for n in R}, f"q8 - fp32 {d.mean():+.2f}+-{se:.2f}", {n: round(float(np.mean(np.array(ms[n])[k])), 2) for n in R}, flush=True)
    print("all lines, mean ms", {n: round(float(np.mean(v)), 2) for n, v in ms.items()}); (ROOT / "results_q8_lines.json").write_text(json.dumps(dict(out=out, ms=ms), ensure_ascii=False), encoding="utf-8"); print("Q8DONE")
