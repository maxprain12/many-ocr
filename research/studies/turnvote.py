"""The rule that passed in turnrule.py, written as the package would have it. The package itself is NOT changed: this is a Reader with another upright().
  python tools/run.py turnvote same     40 pages from their four sides: same turn as in turnrule.py, for the published fast mode; ends with SAMETURN
  python tools/run.py turnvote ms       today and vote on one pinned core, in turns; ONLY with no training running"""
import json, math, sys, time

import cv2
import numpy as np

from many_ocr import engine as E


class Voter(E.Reader):
    def worth(s, g, q):
        x = E.cut(g, q, *E.CUTS[0])
        if x is None: return None
        _, (t, _, c) = E.soft(s.m[0].r.run(None, {"x": x})[1][0]); return len(E.runs(t)), c

    def upright(s, g, B):
        """Quarter turns the picture needs. Eight sure readings of its longest boxes: as it is. If not, sixteen lines vote, each against itself upside down;
        a quarter turn has to read twice as much text as the page does either way up."""
        if len(B) < 3: return 0, B
        far = lambda b: sorted(b, key=lambda q: -np.linalg.norm(q[1] - q[0]))[:16]; one = lambda x: min(x[0], 12) * math.exp(6 * x[1]) if x else 0.
        L = far(B); u = [s.worth(g, q) for q in L[:8]]; v = [x for x in u if x]; n, c = np.median(v, 0) if v else (0, -9.)
        if n >= 6 and c > -.12: return 0, B
        u = [one(x) for x in u + [s.worth(g, q) for q in L[8:]]]; d = [one(s.worth(g, q[[2, 3, 0, 1]])) for q in L]; w = [b > a for a, b in zip(u, d) if max(a, b) >= 1 and max(a, b) >= 1.3 * min(a, b)]; T = []
        for k in (1, 3): a = np.ascontiguousarray(np.rot90(g, k)); b = E.detect(s.det, a); T.append((sum(one(s.worth(a, q)) for q in far(b)), k, b))
        t, k, b = max(T, key=lambda x: x[0])
        if t > 2 * max(sum(u), sum(d)): return k, b
        return (2, E.detect(s.det, np.ascontiguousarray(np.rot90(g, 2)))) if len(w) >= 3 and sum(w) >= .6 * len(w) else (0, B)


if __name__ == "__main__":
    import turnrule as T
    cv2.setNumThreads(1); new = Voter("fast", models="models_x/ws_10")
    if sys.argv[1] == "same":
        R = {(r["receipt"], r["how"]): r for r in json.load(open(T.OUT, encoding="utf-8"))}; f = T.RULES["vote 0.6"]; n = ok = moved = 0
        for a in (("wear2", 0, "third size"), ("wear2", 0, "shake"), ("big", 20, ""), ("srd", 0, "as it is")):
            for im, _, w, _ in T.load(*a)[:10]:
                g = E.lamp(E.picture(im)); S = R[w, a[2]]["arms"]["ws_10"]
                for k in range(4): v = np.ascontiguousarray(np.rot90(g, k)); x = new.upright(v, E.detect(new.det, v))[0]; y = f([S[(k + t) % 4] for t in range(4)])[0]; n += 1; ok += x == y; moved += y > 0
        print("SAMETURN", ok, "of", n, "turned", moved)
    else:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; assert k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))
        old = E.Reader("fast", models="models_x/ws_10"); P = [im for a in [("big", i, "") for i in range(20, 800, 160)] for im, *_ in T.load(*a)]; M = []
        for r in (old, new): r.read(P[0])
        for i, im in enumerate(P):
            m = {}
            for q in ((old, new) if i % 2 else (new, old)): t = time.perf_counter(); q.read(im); m[q is new] = 1000 * (time.perf_counter() - t)
            M.append((m[False], m[True]))
        M = np.array(M); print("MSDONE pages", len(M), "median today, vote:", np.median(M, 0).round(1), "mean:", M.mean(0).round(1), "p95:", np.percentile(M, 95, 0).round(1))
