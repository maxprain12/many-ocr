"""many-ocr-18 on the exam receipts spoiled four ways (exam16.py: same pages, same damages; the rivals' readings are the stored ones). Scored with whole SROIE transcripts.
  python tools/run.py worn18        Written before looking (30-12, 5:45): nothing is chosen here. It answers point L2 of the delivery bar: a tie or better than PP-OCRv6 small (16 lost by 2.6)."""
import json
from multiprocessing import Pool

import numpy as np

from exam16 import KINDS, spoiled


def ours(a):
    import os, cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from detect import Detect
    from team import make, read
    D = Detect(sess("det2")); os.environ["OCR_QUANT"] = "q8"; R = make(["long18"]); os.environ["OCR_QUANT"] = ""
    return [dict(i=i, how=a[1], words=w, read=read(im, D, R)) for i, w, im in spoiled(*a)]


if __name__ == "__main__":
    with Pool(6) as p: R = [x for v in p.map(ours, [(lo, h) for h in KINDS for lo in range(0, 200, 20)], chunksize=1) for x in v]
    json.dump(R, open("results_18_worn.json", "w", encoding="utf-8"), ensure_ascii=False)
    from cordbig import tally
    from sroie_full import full
    from sroie_rescore import keys
    from team import f1
    J = lambda f: json.load(open(f, encoding="utf-8")); A, B = J("results_16_worn.json"), J("results_16_worn_ref.json"); K = keys("test"); F = full()["test"]; assert all((a["i"], a["how"]) == (b["i"], b["how"]) == (c["i"], c["how"]) for a, b, c in zip(A, B, R, strict=True))
    P = [dict(a, read=a["read"] | b["read"] | c["read"]) for a, b, c in zip(A, B, R)]; ids = sorted({p["i"] for p in P}); at = {i: n for n, i in enumerate(ids)}
    for g, ok in (("sroie", lambda p: p["i"] < 361), ("cord", lambda p: p["i"] >= 361), ("both", lambda p: True), *((h, lambda p, h=h: p["how"] == h) for h in KINDS)):
        V = {}
        for n in P[0]["read"]:
            o = np.zeros((len(ids), 3))
            for p in P:
                if ok(p):
                    s = p["i"] < 361; u = [x.upper() for x in " ".join(F[K[p["i"]]["key"]]).split()] if s else p["words"]; v = [w for t in p["read"][n] for w in (t if isinstance(t, str) else t[0]).split()]; o[at[p["i"]]] += tally([u], [[x.upper() for x in v] if s else v])[0]
            V[n] = o[o.sum(1) > 0]
        a = V["long18"]; m = len(a); b = np.random.default_rng(0).integers(0, m, (4000, m)); al = slice(None)
        print(f"{g:11s}receipts {m}  " + "  ".join(f"{n} {f1(v, al):.2f}" + ("" if n == "long18" else f" (18 - it {f1(a, al) - f1(v, al):+.2f}+-{(f1(a, b) - f1(v, b)).std():.2f})") for n, v in V.items()), flush=True)
    print("WORN18DONE")
