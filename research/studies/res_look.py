"""H73: how much of the distance to OCRia on CORD is resolution? It reads lines 48 px high, we read them 32 px high.
On VALIDATION lines the rival reads the line as it is, and again after squeezing it to 32 px like ours. Nothing is trained.   python tools/run.py res_look"""
import json

import cv2
import numpy as np

from data import ROOT
from engine_ocria import read

z = np.load(ROOT / "data/real_val.npz"); sh = z["shape"].astype(np.int64); f = np.r_[0, np.cumsum(sh.prod(1))]; p = z["pix"]; T = [str(t) for t in z["text"]]; S = np.array([str(s) for s in z["src"]]); doc = z["doc"]
G = [p[f[i]:f[i + 1]].reshape(sh[i]) for i in range(len(sh))]; out = {"native": [read(g) for g in G]}
for h in (32, 24): out[f"via {h} px"] = [read(g if g.shape[0] <= h else cv2.resize(g, (max(8, round(g.shape[1] * h / g.shape[0])), h), interpolation=cv2.INTER_AREA)) for g in G]
q = json.loads((ROOT / "results_q8_lines.json").read_text(encoding="utf-8"))["out"]["fp32"]; out["many-ocr-09"] = q
for s in ("sroie", "cord"):
    k = np.flatnonzero(S == s); u = str.upper if s == "sroie" else str; hh = sh[k, 0]; print(s, "native height, quantiles 10/50/90:", np.quantile(hh, [.1, .5, .9]))
    H = {n: np.array([u(o[i].strip()) == u(T[i]) for i in k], float) * 100 for n, o in out.items()}; g = np.unique(doc[k], return_inverse=True)[1]; m = np.bincount(g).astype(float); b = np.random.default_rng(0).integers(0, len(m), (4000, len(m)))
    for n, v in H.items():
        c = np.bincount(g, v - H["native"]); print(f"  {n:12s} {v.mean():.2f}   minus OCRia native {(v - H['native']).mean():+.2f}+-{(c[b].sum(1) / m[b].sum(1)).std():.2f}   " + "  ".join(f"h {lo}-{hi}: {v[(hh >= lo) & (hh < hi)].mean():.1f} (n {((hh >= lo) & (hh < hi)).sum()})" for lo, hi in ((0, 24), (24, 32), (32, 48), (48, 999)) if ((hh >= lo) & (hh < hi)).any()))
    a, r = H["many-ocr-09"] > 0, H["native"] > 0; print("  both right %.1f  only ours %.1f  only OCRia %.1f  none %.1f" % tuple(100 * x.mean() for x in (a & r, a & ~r, r & ~a, ~a & ~r)))
    if s == "cord":
        import collections, re
        C = collections.Counter(); ex = collections.defaultdict(list)
        for j, i in enumerate(k):
            if r[j] and not a[j]:
                o, t = q[i].strip(), T[i]; al = lambda v: re.sub(r"[^\w]", "", v)
                w = "spaces" if o.replace(" ", "") == t.replace(" ", "") else "case" if o.lower() == t.lower() else "signs" if al(o) == al(t) else "digits" if re.sub(r"\D", "", o) != re.sub(r"\D", "", t) else "letters"
                C[w] += 1; ex[w].append((o, t))
        print("  only OCRia right, what we get wrong:", dict(C)); [print("   ", w, v[:7]) for w, v in ex.items()]
print("RESDONE")
