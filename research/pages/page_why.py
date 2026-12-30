"""Where do whole pages lose words? Reads every box once, keeps text, confidence and box, and then asks offline (VALIDATION only).
  python tools/run.py page_why read CONFIG...      CONFIG = DET|true , SMALL , BIG , CORRECTOR , MARGIN      -> results_page_why.json
  python tools/run.py page_why look"""
import json, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np
from data import ROOT

OUT = ROOT / "results_page_why.json"


def job(c):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    from bench import sess
    from bench_real import prep
    from correct import Correct
    from detect import Detect, cut
    from page_eval import grey, grow
    from pages import pages
    det, small, big, how, m = c.split(","); r = Correct(sess(small), sess(big), sess(how), 1); d = None if det == "true" else Detect(sess(det)); T = []
    for _, a, y in pages("val"):
        g = grey(a); o = []
        for q in (y["quads"] if d is None else d(g)):
            x = cut(g, grow(q, float(m)))
            if x is not None and x.shape[0] >= 6: t = r(prep(x)); o.append([t, float(r.conf), np.asarray(q).tolist()])
        T.append(o)
    return c, T


def kinds(P, T, conf):
    """Every lost word of a page, by what the detector did with its true line."""
    import cv2
    n = {}
    for (k, _, y), o in zip(P, T):
        f = (lambda w: w.upper()) if k == "sroie" else (lambda w: w); a = Counter(map(f, y["words"])); b = Counter(f(w) for t, c, _ in o if c > conf for w in t.split()); lost = a - b; extra = b - a
        s = n.setdefault(k, Counter()); s["words"] += sum(a.values()); s["lost"] += sum(lost.values()); s["extra"] += sum(extra.values())
        area = lambda q: abs(cv2.contourArea(np.float32(q))); inter = lambda p, q: cv2.intersectConvexConvex(np.float32(p), np.float32(q))[0]
        hit = [0.] * len(o)
        for q in y["quads"]:
            v = [inter(q, z) / max(area(q), 1) for _, _, z in o]; hit = [max(h, i * area(q) / max(area(z), 1)) for h, i, (_, _, z) in zip(hit, v, o)]
            kept = [i for i, e in enumerate(o) if e[1] > conf]; cov = sum(v[i] for i in kept); allc = sum(v)
            s["line " + ("not found" if allc < .3 else "found, thrown away" if cov < .3 else "partly covered" if cov < .7 else "split in several" if sum(v[i] > .15 for i in kept) > 1 else "one box")] += 1
        for (t, c, _), h in zip(o, hit):
            if c > conf:
                w = Counter(map(f, t.split())); s["extra, box on no true line" if h < .3 else "extra, box on a true line"] += sum((w & extra).values())
        # lost words that are there but for signs, spaces or case
        E = list(extra.elements()); strip = lambda w: "".join(ch for ch in w if ch.isalnum()).lower(); sx = Counter(strip(w) for w in E); page = "".join(strip(t) for t, c, _ in o if c > conf)
        for w in lost.elements():
            z = strip(w)
            if z and sx[z] > 0: sx[z] -= 1; s["lost: only signs or case"] += 1
            elif len(z) > 2 and z in page: s["lost: only spaces"] += 1
            elif not z: s["lost: a lone sign"] += 1
            else: s["lost: letters or line"] += 1
    return n


if __name__ == "__main__":
    if sys.argv[1] == "read":
        old = json.loads(OUT.read_text()) if OUT.exists() else {}
        with Pool(6) as p:
            for c, t in p.imap(job, [c for c in sys.argv[2:] if c not in old]): old[c] = t; print(c, sum(map(len, t)), flush=True)
        OUT.write_text(json.dumps(old)); print("READDONE")
    else:
        from page_eval import paired, tally
        from pages import pages
        P = pages("val"); R = json.loads(OUT.read_text()); C = [-9, -.5, -.4, -.3, -.25, -.2, -.15, -.1, -.07, -.05]
        F = lambda v: 200 * v[:, 0].sum() / (v[:, 1].sum() + v[:, 2].sum()); cutt = lambda T, k: [[t for t, c, _ in o if c > k] for o in T]
        print("F1 by confidence cut", C)
        for c, T in R.items():
            V = [tally(P, cutt(T, k)) for k in C]
            for s in ("sroie", "cord"): print(f"{c:58s} {s:6s}", " ".join(f"{F(v[s]):5.1f}" for v in V), "| recall", " ".join(f"{100 * v[s][:, 0].sum() / v[s][:, 1].sum():5.1f}" for v in V[::3]))
        for c, T in R.items():
            print("\n" + c)
            for k, s in kinds(P, T, -.2).items(): print("  ", k, dict(s))
        ref = json.loads((ROOT / "results_page_ref_val.json").read_text(encoding="utf-8"))["PP-OCRv6 small"]["text"]
        print("\nPP-OCRv6 small, text only"); T = [[[t, 0., [[0, 0], [1, 0], [1, 1], [0, 1]]] for t in o] for o in ref]
        for k, s in kinds(P, T, -.2).items(): print("  ", k, {a: b for a, b in s.items() if a.startswith("lost") or a in ("words", "extra")})
        print("LOOKDONE")
