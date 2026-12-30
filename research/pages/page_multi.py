"""Many page readers at once on VALIDATION pages (accuracy only: several run in parallel, so no times here).
  python tools/run.py page_multi OUT CONFIG...     CONFIG = DET|true , SMALL , BIG , vote|CORRECTOR , MARGIN , CONF       the first one is the reference
Difference: bootstrap over receipts, paired with the reference and with PP-OCRv6 small."""
import json, sys
from multiprocessing import Pool


def job(c):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import numpy as np
    from bench import sess, text
    from bench_real import prep
    from correct import Correct, soft
    from detect import Detect, cut
    from cordbig import grow                       # MARGIN may be TOP:BOTTOM
    from page_eval import grey, tally
    from pages import pages
    from relook import SURE, vote, wider
    det, small, big, how, m, conf = c.split(","); conf = float(conf); P = pages("val"); r1, r2 = sess(small), sess(big); d = None if det == "true" else Detect(sess(det))
    if how == "vote":
        def r(x):
            l = r1.run(None, {"x": x})[1][0]; _, f = soft(l); r.conf = f[2]; a = f[0]
            if f[2] < SURE: _, g = soft(r2.run(None, {"x": wider(x)})[1][0]); r.conf = max(f[2], g[2]); q = lambda v: (v[0], v[1], (v[0] > 0) | (v[1] < np.log(.98)), v[2]); a = vote(q(f), q(g))
            return text(a).strip()
    else: r = Correct(r1, r2, sess(how), 1)
    T, n = [], 0
    for _, a, y in P:
        g = grey(a); o = []
        for q in (y["quads"] if d is None else d(g)):
            x = cut(g, grow(q, m)); n += 1
            if x is not None and x.shape[0] >= 6:
                t = r(prep(x))
                if r.conf > conf: o.append(t)
        T.append(o)
    return c, {k: v.tolist() for k, v in tally(P, T).items()}, n


if __name__ == "__main__":
    import numpy as np, torch
    from data import ROOT
    from page_eval import paired, show, tally
    from pages import pages
    out, C = sys.argv[1], sys.argv[2:]
    import bench_real, correct
    for c in C:                                                                            # export once, before the workers start
        _, s, b, h, *_ = c.split(",")
        for n, arch in ((s, "small"), (b, "big")):
            if not (ROOT / f"onnx/{n}.onnx").exists(): bench_real.export(n, arch)
        if h != "vote" and not (ROOT / f"onnx/{h}.onnx").exists(): correct.export(h)
    with Pool(6) as p: R = {c: ({k: np.array(v) for k, v in t.items()}, n) for c, t, n in p.imap(job, C)}
    ref = json.loads((ROOT / "results_page_ref_val.json").read_text(encoding="utf-8")); pp = tally(pages("val"), ref["PP-OCRv6 small"]["text"]); show("PP-OCRv6 small", pp)
    for c in C: show(c, R[c][0]); print("     boxes", R[c][1], "| minus first:", paired(R[c][0], R[C[0]][0]), "| minus PP:", paired(R[c][0], pp), flush=True)
    (ROOT / out).write_text(json.dumps({c: {k: v.tolist() for k, v in t.items()} for c, (t, _) in R.items()})); print("PMULTIDONE")
