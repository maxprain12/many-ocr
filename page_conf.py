"""Drop detected lines the reader itself does not believe in (illegible or not text). Threshold chosen on validation. page_conf.py DET MARGIN"""
import sys, time, json
import numpy as np
from bench import sess
from bench_real import prep
from data import ROOT
from detect import Detect, cut
from page_eval import grey, grow, paired, reader, show, tally
from pages import pages
if __name__ == "__main__":
    det, m = sys.argv[1], float(sys.argv[2]); P = pages("val"); r = reader(); d = Detect(sess(det)); L = []; ms = []
    for i, (_, a, _) in enumerate(P):
        g = grey(a); t = time.perf_counter(); o = []
        for q in d(g):
            c = cut(g, grow(q, m))
            if c is not None and c.shape[0] >= 6: s = r(prep(c)); o.append((s, r.conf))
        L.append(o); ms.append(1000 * (time.perf_counter() - t))
    ref = json.loads((ROOT / "results_page_ref_val.json").read_text(encoding="utf-8")); out = {}
    for c in (-9, -1.2, -.9, -.7, -.55, -.45, -.35, -.25, -.2, -.15, -.1): out[c] = tally(P, [[s for s, k in o if k > c] for o in L]); show(f"keep conf > {c}", out[c], ms)
    R = tally(P, ref["PP-OCRv6 small"]["text"]); show("PP-OCRv6 small", R)
    for c in (-.9, -.7, -.55, -.45, -.35, -.25, -.2, -.15): print(c, "minus PP-OCRv6 small:", paired(out[c], R))
    k = np.arange(0, 160, 5); print("ms, every 5th page: median", round(np.median(np.array(ms)[k])), "mean", round(np.mean(np.array(ms)[k])))
