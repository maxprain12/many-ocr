"""H153, after the verdict of H148 (explains, does not change it): how often does the package turn a picture that was already upright?
Every page of results_v57pack.json is read again; where the package turned it, it is read once more without turning. Validation only.
  python tools/run.py turned run     results_turned.json, ends with TURNREAD
  python tools/run.py turned show"""
import json, sys
from multiprocessing import Pool
import numpy as np
ARMS = ("ws_10", "wd_10", "ps_10", "ws_11", "wd_11", "ps_11")


def job(a):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    s, lo, how = a
    R = {n: (Reader("fast", models=f"models_x/{n}"), Reader("fast", models=f"models_x/{n}", turn=False)) for n in ARMS}
    if s in ("srd", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f, h) for f, h, im in pictures(s, lo, how)]
    elif s == "big":
        import cordbig; P = [(im, w, "", "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(im, y["words"], "", k) for k, im, y in pages("val")[lo:lo + 20]]
    out = []
    for i, (im, w, f, h) in enumerate(P):
        d = dict(set=s, lo=lo, i=i, file=f, how=h, words=w, arms={})
        for n, (on, off) in R.items():
            p = on.read(im); t = [l.text for l in p.lines]; d["arms"][n] = dict(turned=p.turned, on=t, off=[l.text for l in off.read(im).lines] if p.turned else t)
        out.append(d)
    return out


def show():
    from blend import by_receipt
    from field import f1, score
    Q = json.load(open("results_turned.json", encoding="utf-8")); O = json.load(open("results_v57pack.json", encoding="utf-8"))
    same = {n: sum(a["arms"][n]["on"] == b["read"][n + "|fast"] for a, b in zip(Q, O)) for n in ARMS}; print("pages", len(Q), "same text as v57:", same)
    G = dict(cord800=lambda r: r["how"] == "cord800", srd=lambda r: r["set"] == "srd", wear2=lambda r: r["set"] == "wear2", sroie60=lambda r: r["how"] == "sroie")
    for g, ok in G.items():
        P = [r for r in Q if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); W = [u(r["words"]) for r in P]; V = {}; print(f"\n{g} {len(P)} pages")
        for n in ARMS:
            on, off = (score(W, [u(r["arms"][n][k]) for r in P]) for k in ("on", "off")); t = [r["arms"][n]["turned"] for r in P]
            each = [(float(f1(on[i:i + 1])), float(f1(off[i:i + 1]))) for i, k in enumerate(t) if k]
            a, b = by_receipt(P, on), by_receipt(P, off); B = np.random.default_rng(0).integers(0, len(a), (4000, len(a))); V[n] = (float(f1(a)), float(f1(b)), f1(a, B), f1(b, B))
            print(f"  {n} as it is {V[n][0]:.2f}  never turned {V[n][1]:.2f} ({V[n][1] - V[n][0]:+.2f}+-{(V[n][3] - V[n][2]).std():.2f})  turned: " + " ".join(f"{k}:{t.count(k)}" for k in (90, 180, 270)) + f"  turning hurt {sum(x < y - 1 for x, y in each)}, helped {sum(x > y + 1 for x, y in each)}")
        for x, y, w in (("ps", "ws", "all four pieces"), ("wd", "ws", "detector alone")):
            for j, k in ((0, "as it is"), (1, "never turned")): print(f"  {w}, {k}: {np.mean([V[f'{x}_{s}'][j] - V[f'{y}_{s}'][j] for s in (10, 11)]):+.2f}+-{np.mean([V[f'{x}_{s}'][j + 2] - V[f'{y}_{s}'][j + 2] for s in (10, 11)], 0).std():.2f} (pictures only)")
    print("TURNSHOW")


if __name__ == "__main__":
    if sys.argv[1] == "show": show()
    else:
        from blend import KINDS
        J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
        with Pool(4) as p:
            R = []
            for k, v in enumerate(p.imap(job, J)): R += v; print(k + 1, "of", len(J), flush=True)
        json.dump(R, open("results_turned.json", "w", encoding="utf-8"), ensure_ascii=False); print("TURNREAD", len(R))
