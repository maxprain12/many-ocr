"""Where do the milliseconds of a page go? One pinned core, validation pages.   python tools/run.py where_ms"""
import cProfile, pstats, time

import cv2, numpy as np, torch
cv2.setNumThreads(1); torch.set_num_threads(1)
import onnxruntime as ort
import page_exam as e
from bench import sess
from detect import Detect
from page_eval import grey
from pages import pages
from team import make, read

e.pin(); P = pages("val"); P = [p[1] for p in P if p[0] == "sroie"][::4] + [p[1] for p in P if p[0] == "cord"][::20]
d, R = Detect(sess("det2")), make(["team"]); read(P[0], d, R); t = time.perf_counter(); [read(p, d, R) for p in P]; print("ms per page", round(1000 * (time.perf_counter() - t) / len(P)), "pages", len(P))
t = time.perf_counter(); n = sum(len(d(grey(p))) for p in P); print("detector alone", round(1000 * (time.perf_counter() - t) / len(P)), "boxes per page", n / len(P))
q = cProfile.Profile(); q.enable(); [read(p, d, R) for p in P]; q.disable(); pstats.Stats(q).sort_stats("tottime").print_stats(22)
