"""Time per photograph of the fast mode, 12 (many_ocr of that moment) and 18 (many_ocr18) in turns, and 16. One pinned core, machine idle, every 6th picture of srd."""
import ctypes, json, time
import cv2, numpy as np
from PIL import Image, ImageOps
cv2.setNumThreads(1)
import many_ocr, many_ocr18
from field import files
k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; assert k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))
P = [np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in files("srd")[::6]]
R = {"many-ocr-12": many_ocr.Reader("fast"), "many-ocr-18": many_ocr18.Reader("fast"), "many-ocr-16": many_ocr18.Reader("accurate")}; T = {n: [] for n in R}
from many_ocr.engine import FAST; assert FAST[0] == "read_a", "many_ocr must still be the 12"
for r in R.values(): r.read(P[0])
for j in range(3):
    for im in P:
        for n, r in R.items(): t = time.perf_counter(); r.read(im); T[n].append(1000 * (time.perf_counter() - t))
for n, t in T.items(): print(n, "median ms", round(float(np.median(t))), "p90", round(float(np.quantile(t, .9))), "readings", len(t))
json.dump(T, open("results_pack18_ms.json", "w")); print("MS18DONE")
