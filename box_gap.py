"""How far are our detector's boxes from the labelled ones? Offsets in line heights. SROIE pages 0-565 = seen by the detector; val = the rest + CORD validation."""
import sys
from multiprocessing import Pool
import numpy as np


def offs(q, B):
    """q true quad, B boxes -> (left, right, top, bottom) of the single box that covers it, positive = box is larger; None if split or missed."""
    u = q[1] - q[0]; w = np.linalg.norm(u); v = q[3] - q[0]; h = np.linalg.norm(v)
    if w < 1 or h < 4: return None
    u = u / w; n = np.array([-u[1], u[0]]); hit = []
    for b in B:
        p = b - q[0]; x, y = p @ u, p @ n; l, r, t, d = x[[0, 3]].mean(), x[[1, 2]].mean(), y[[0, 1]].mean(), y[[2, 3]].mean()
        if min(r, w) - max(l, 0) > .3 * min(w, r - l) and min(d, h) - max(t, 0) > .5 * min(h, d - t): hit.append((-l / h, (r - w) / h, -t / h, (d - h) / h))
    return hit[0] if len(hit) == 1 else len(hit)


def job(a):
    import cv2; cv2.setNumThreads(1)
    from bench import sess
    from detect import Detect, sroie_pages
    from page_eval import grey
    from pages import pages
    k, i, n = a; d = Detect(sess("det2")); o = []
    src = [("sroie seen", im, Q) for im, Q in sroie_pages(0, 120)] if k else [(p[0] + " val", grey(p[1]), np.array(p[2]["quads"], np.float32)) for p in pages("val")]
    for s, g, Q in src[i::n]:
        B = d(g); o += [(s, offs(q, B)) for q in Q]
    return o


if __name__ == "__main__":
    with Pool(8) as p: R = sum(p.map(job, [(k, i, 4) for k in (0, 1) for i in range(4)]), [])
    for s in sorted({r[0] for r in R}):
        T = [r[1] for r in R if r[0] == s]; V = np.array([t for t in T if isinstance(t, tuple)]); m = [t for t in T if t is not None and not isinstance(t, tuple)]
        print(s, "lines", len(T), "one box", len(V), "missed", m.count(0), "split", len(m) - m.count(0))
        for j, n in enumerate(("left", "right", "top", "bottom")): print(f"   {n:7s} p5 p25 p50 p75 p95", np.percentile(V[:, j], [5, 25, 50, 75, 95]).round(2))
