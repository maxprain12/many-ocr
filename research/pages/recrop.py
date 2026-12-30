"""H37: the second look goes back to the PAGE and cuts the line again, instead of stretching the same 32 px strip.
  python tools/run.py recrop OUT CONFIG...    CONFIG = DET , SMALL , BIG , vote|CORRECTOR , MARGIN , SECOND , CONF        the first one is the reference
SECOND = same (the control: the second look of many-ocr-08) | a number (margin of the new cut) | fit (cut to the ink found in a looser strip)
The first look never changes, so every variant of the same readers calls the big reader on exactly the same lines. VALIDATION pages, accuracy only."""
import json, sys
from multiprocessing import Pool


def fit(g, q, cut, grow):
    """Cut loosely, find the band of ink that crosses the middle, and keep it with a little air."""
    import cv2, numpy as np
    x = cut(g, grow(q, .15))
    if x is None or x.shape[0] < 10: return None
    v = cv2.GaussianBlur(x.astype(np.float32).std(1)[:, None], (1, 3), 0)[:, 0]; h = len(v); a, b = int(.3 * h), int(.7 * h); c = a + int(v[a:b].argmax())
    t = v.min() + .25 * (v[c] - v.min()); lo = hi = c
    while lo > 0 and v[lo - 1] > t: lo -= 1
    while hi < h - 1 and v[hi + 1] > t: hi += 1
    air = max(1, round(.08 * (hi - lo + 1))); lo, hi = max(0, lo - air), min(h, hi + 1 + air)
    return x[lo:hi] if hi - lo >= .4 * h else None                                          # an unlikely band: keep the old cut


def job(c):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import numpy as np
    import correct
    from bench import sess, text
    from bench_real import prep
    from detect import Detect, cut
    from page_eval import grey, grow, tally
    from pages import pages
    from relook import SURE, vote, wider
    det, small, big, how, m, sec, conf = c.split(","); m, conf = float(m), float(conf); P = pages("val"); r1, r2 = sess(small), sess(big); d = Detect(sess(det)); now = {}; calls = [0, 0]

    def second(x):
        calls[0] += 1; g, q = now["g"], now["q"]
        if sec == "same": return wider(x)
        y = fit(g, q, cut, grow) if sec == "fit" else cut(g, grow(q, float(sec)))
        if y is None or y.shape[0] < 6: return wider(x)
        calls[1] += 1; return wider(prep(y))

    if how == "vote":
        def r(x):
            _, f = correct.soft(r1.run(None, {"x": x})[1][0]); r.conf = f[2]; a = f[0]
            if f[2] < SURE: _, g = correct.soft(r2.run(None, {"x": second(x)})[1][0]); r.conf = max(f[2], g[2]); q = lambda v: (v[0], v[1], (v[0] > 0) | (v[1] < np.log(.98)), v[2]); a = vote(q(f), q(g))
            return text(a).strip()
    else: correct.wider = second; r = correct.Correct(r1, r2, sess(how), 1)
    T, n = [], 0
    for _, a, _ in P:
        g = grey(a); o = []
        for q in d(g):
            x = cut(g, grow(q, m)); n += 1
            if x is not None and x.shape[0] >= 6:
                now.update(g=g, q=q); t = r(prep(x))
                if r.conf > conf: o.append(t)
        T.append(o)
    return c, {k: v.tolist() for k, v in tally(P, T).items()}, n, calls


if __name__ == "__main__":
    import numpy as np
    import bench_real, correct
    from data import ROOT
    from page_eval import paired, show
    out, C = sys.argv[1], sys.argv[2:]
    for c in C:                                                                            # export once, before the workers start
        _, s, b, h, *_ = c.split(",")
        for n, arch in ((s, "small"), (b, "big")):
            if not (ROOT / f"onnx/{n}.onnx").exists(): bench_real.export(n, arch)
        if h != "vote" and not (ROOT / f"onnx/{h}.onnx").exists(): correct.export(h)
    with Pool(6) as p: R = {c: ({k: np.array(v) for k, v in t.items()}, n, k) for c, t, n, k in p.imap(job, C)}
    for c in C: show(c, R[c][0]); print("     boxes, second looks, cut again:", R[c][1], *R[c][2], "| minus first:", paired(R[c][0], R[C[0]][0]), flush=True)
    (ROOT / out).write_text(json.dumps({c: {k: v.tolist() for k, v in t[0].items()} for c, t in R.items()})); print("RECROPDONE")
