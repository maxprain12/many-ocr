"""many-ocr-09 on whole VALIDATION pages, original weights and INT8, page by page in turns. One pinned core, times only.   python tools/run.py solo_ms"""
import os, time

import cv2, numpy as np, torch
cv2.setNumThreads(1); torch.set_num_threads(1)
import page_exam as e
from bench import sess
from detect import Detect
from pages import pages
from team import make, read

e.pin(); P = pages("val"); P = [p[1] for p in P if p[0] == "sroie"][::3] + [p[1] for p in P if p[0] == "cord"][::5]; d = Detect(sess("det2")); R = {}
for q in ("", "q8"): os.environ["OCR_QUANT"] = q; R[q or "fp32"] = make(["solo"])
[read(P[0], d, r) for r in R.values()]; T = {n: [] for n in R}
for i, p in enumerate(P):
    for n in list(R)[::1 if i % 2 else -1]: t = time.perf_counter(); read(p, d, R[n]); T[n].append(1000 * (time.perf_counter() - t))
print("pages", len(P), {n: f"median {np.median(v):.0f} mean {np.mean(v):.0f} ms" for n, v in T.items()}); print("MSDONE")
