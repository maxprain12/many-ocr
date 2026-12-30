"""Share of the page time spent inside ONNX Runtime (C++) and outside it, packaged engine, one core, validation pages. No profiler overhead."""
import sys, time, inspect
sys.path.insert(0, r".")
import numpy as np, cv2, onnxruntime as ort
cv2.setNumThreads(1)
import page_exam as e
from pages import pages
from many_ocr import engine as E
print([n for n, o in vars(E).items() if inspect.isclass(o) and o.__module__ == E.__name__])
P = pages("val"); P = [p[1] for p in P if p[0] == "sroie"][::4] + [p[1] for p in P if p[0] == "cord"][::20]
e.pin(); T = {"t": 0., "n": 0}
class S:
    def __init__(s, r): s.r = r
    def __getattr__(s, k): return getattr(s.r, k)
    def run(s, *a, **k):
        t = time.perf_counter(); o = s.r.run(*a, **k); T["t"] += time.perf_counter() - t; T["n"] += 1; return o
real = ort.InferenceSession; ort.InferenceSession = lambda *a, **k: S(real(*a, **k))
C = E.Reader
print(C, inspect.signature(C))
for m in ("fast", "accurate"):
    r = C(m); f = r.read if hasattr(r, "read") else r; f(P[0]); 
    for rep in range(2):
        T.update(t=0., n=0); t = time.perf_counter(); [f(p) for p in P]; a = time.perf_counter() - t
        print(m, "ms/page", round(1000 * a / len(P), 1), "onnx", round(1000 * T["t"] / len(P), 1), "outside %", round(100 * (1 - T["t"] / a), 1), "calls/page", T["n"] / len(P))

