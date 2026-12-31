"""H156. Small photographs: enlarge them more before looking for lines, instead of training another detector. Nothing is trained, the package is not changed.
  python tools/run.py enlarge read     results_enlargewild.json and results_enlargepack.json, ends with READDONE
  python tools/run.py enlarge ms       one pinned core, only with the machine idle, ends with MSDONE
  python tools/run.py enlarge show     ends with SHOWDONE

WHY  The page reader brings a picture to 1280 pixels on its long side, but never enlarges it more than twice: one of 420 pixels is looked at in 840, with lines of half the height the detector knows.
v60 (sizes.py) taught the detector smaller lines and won 3.7 of the 13.4 points that are missing at 0.35x. Here the limit of the enlargement goes from 2 to 4, so everything reaches 1280.
Pictures of 640 pixels or more are read exactly as today.

Written before looking (31-12). Validation only; the exam is not opened. One choice fixed beforehand: limit 4, published detector (det2).
PASSES  if finding at 0.35x (Hmean, 141 pictures of WildReceipt, as in ppbench.py) goes up 5 points or more and by 3 errors or more, and the mean of the five sets is not under -0.3
        and none of the five is under -0.5 (word score of the whole fast mode, wear2 counted by receipt).
Shown, not deciding: limit 3; the four detectors of v60 with limit 4; the text read at 0.35x; how many pages of each set are under 640 pixels; time on small pictures.
Second use of the same reading: the arms of v60 without the rule that turns pictures (H153), because that rule is wrong now and then and adds noise in CORD. It explains v60, it does not change its answer.
Limits to say: the same 141 pictures v60 was judged with; they are large pictures shrunk by us, not photographs born small; the errors know about pictures only."""
import inspect, json, sys, time
from multiprocessing import Pool

import cv2
import numpy as np

from sizes import ARMS as DET, SCALES, SETS
from stack import ROOT

OUT = "results_enlarge"; NOW = 2.; NEXT = 4.; LOW = (0, 1, 2)


def looker(limit):
    """detect() of the package with another limit"""
    from many_ocr import engine as E
    if not hasattr(E, "plain_detect"): E.plain_detect = inspect.getsource(E.detect)                 # detect itself is replaced further down, and a worker does several jobs
    t = E.plain_detect; a = "min(LONG / max(H, W), 2.)"; assert t.count(a) == 1
    g = dict(vars(E)); exec(t.replace(a, f"min(LONG / max(H, W), {limit})"), g); return g["detect"]


def readers():
    """name -> (reader, limit). The *_off ones never turn the picture"""
    from many_ocr import Reader
    R = {k: (Reader("fast", models=f"models_x/v60_{k}"), NOW) for k in DET}; R |= {f"{k}_off": (Reader("fast", models=f"models_x/v60_{k}", turn=False), NOW) for k in DET}
    return R | {"next": (R["det2"][0], NEXT)}


def all_read(R, L, im):
    """each arm once; what cannot differ is not read again"""
    from many_ocr import engine as E
    o, turned = {}, {}
    for k, (r, z) in R.items():
        if k.endswith("_off") and not turned[k[:-4]]: o[k] = o[k[:-4]]; continue
        if k == "next" and max(im.shape[:2]) >= 640: o[k] = o["det2"]; continue
        E.detect = L[z]; p = r.read(im); o[k] = p; turned[k] = p.turned
    E.detect = L[NOW]; return o, turned


def rows(p):
    d = {}
    for l in p.lines: d.setdefault(l.row, []).append("".join(l.text.split()))
    return ["".join(v) for _, v in sorted(d.items())]


def wild_job(a):
    cv2.setNumThreads(1)
    from gapwhy import quads
    from many_ocr import engine as E
    from ppbench import matched
    from realshake import files, picture
    lo, n = a; Q = quads(); W = files("train")[::3]; R = readers(); L = {z: looker(z) for z in (2., 3., 4.)}; out = []
    for i in range(lo, min(lo + n, len(Q))):
        f, w = W[i]; assert Q[i][0] == f; im = picture(f); P, t = all_read(R, L, im); o = dict(i=i, words=w, size=max(im.shape[:2]), turned=t, read={k: rows(p) for k, p in P.items()}, hit={}, low={})
        if i % 3 == 0:
            for x in LOW:
                b = cv2.resize(im, None, fx=SCALES[x], fy=SCALES[x], interpolation=cv2.INTER_AREA); g = E.lamp(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY))
                for k in DET:
                    for z in L: o["hit"][f"{k}|{z:.0f}|{x}"] = matched(Q[i][2], (L[z](R[k][0].det, g) / SCALES[x]).round(1).tolist())
                if x == 0:
                    for k, z in (("now", NOW), ("next", NEXT)): E.detect = L[z]; o["low"][k] = rows(R["det2"][0].read(b))
        out.append(o)
    return out


def page_job(a):
    cv2.setNumThreads(1)
    s, lo, how = a; R = readers(); L = {z: looker(z) for z in (NOW, NEXT)}
    if s in ("srd", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f, h) for f, h, im in pictures(s, lo, how)]
    elif s == "big":
        import cordbig; P = [(im, w, "", "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(im, y["words"], "", k) for k, im, y in pages("val")[lo:lo + 20]]
    out = []
    for im, w, f, h in P: o, t = all_read(R, L, im); out.append(dict(set=s, file=f, how=h, words=w, size=max(im.shape[:2]), turned=t, read={k: [l.text for l in p.lines] for k, p in o.items()}))
    return out


def read():
    from blend import KINDS
    J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as p:
        W = [x for v in p.imap(wild_job, [(i, 9) for i in range(0, 423, 9)]) for x in v]; json.dump(W, open(ROOT / f"{OUT}wild.json", "w", encoding="utf-8"), ensure_ascii=False); print("wild", len(W), flush=True)
        R = [x for v in p.imap(page_job, J) for x in v]; json.dump(R, open(ROOT / f"{OUT}pack.json", "w", encoding="utf-8"), ensure_ascii=False)
    assert len(W) == 423; print("READDONE", len(W), len(R))


def ms(turns=5):
    from gapwhy import quads
    from many_ocr import Reader, engine as E
    from realshake import picture
    from vlm import load, pin, quiet
    cv2.setNumThreads(1); L = {z: looker(z) for z in (NOW, NEXT)}; r = Reader("fast", models="models_x/v60_det2"); quiet(); pin(); T = {NOW: [], NEXT: []}
    P = [cv2.resize(picture(q[0]), None, fx=SCALES[0], fy=SCALES[0], interpolation=cv2.INTER_AREA) for q in quads()[:423:12]]; r.read(P[0])
    for t in range(turns):
        for im in P:
            for z in ((NOW, NEXT) if t % 2 else (NEXT, NOW)): E.detect = L[z]; a = time.perf_counter(); r.read(im); T[z].append(1000 * (time.perf_counter() - a))
    print("load after %.2f" % load(), "pictures", len(P), "long side", np.median([max(p.shape) for p in P]), {f"limit {z:.0f}": round(float(np.median(v)), 1) for z, v in T.items()}); print("MSDONE")


def show():
    import jury18, realshake as S
    W = json.load(open(ROOT / f"{OUT}wild.json", encoding="utf-8")); Q = json.load(open(ROOT / f"{OUT}pack.json", encoding="utf-8")); old = json.load(open(ROOT / "results_v60pack.json", encoding="utf-8")); oldw = json.load(open(ROOT / "results_v60wild.json", encoding="utf-8"))
    print("same text as v60:", {k: sum(a["read"][k] == b["read"][k] for A, B in ((Q, old), (W, oldw)) for a, b in zip(A, B)) for k in DET}, "of", len(Q) + len(W))
    P = [r for r in W if r["hit"]]; b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); hm = lambda v, i=slice(None): 200 * v[i][..., 0].sum(-1) / v[i][..., 1:].sum((-1, -2)); X = lambda k: np.array([r["hit"][k] for r in P], float)
    print("\nFIND,", len(P), "pictures; limit 2, 3, 4 (4 - 2)")
    for x in LOW:
        for k in DET: v = [X(f"{k}|{z}|{x}") for z in (2, 3, 4)]; print(f"  {SCALES[x]:.2f}x {k:5s}", " ".join(f"{hm(a):.1f}" for a in v), f"  {hm(v[2]) - hm(v[0]):+.2f}+-{(hm(v[2], b) - hm(v[0], b)).std():.2f}")
    a, c = X("det2|2|0"), X("det2|4|0"); d, e = float(hm(c) - hm(a)), float((hm(c, b) - hm(a, b)).std())
    v, u = (S.score(P, lambda r, k=k: r["low"][k]) for k in ("now", "next")); print(f"TEXT at 0.35x, found: {S.found(v):.2f} -> {S.found(u):.2f}  {S.found(u) - S.found(v):+.2f}+-{(S.found(u, b) - S.found(v, b)).std():.2f}")
    N = [*DET, *(f"{k}_off" for k in DET), "next"]; jury18.ARMS = dict.fromkeys(N); V = jury18.values(OUT); G = dict(wildreceipt=lambda r: True, cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie", srd=lambda r: r["set"] == "srd", wear2=lambda r: r["set"] == "wear2"); D, err, mean = jury18.minus(V, "next", "det2")[0], 0, 0
    print("\nFIVE SETS, limit 4 - limit 2")
    for g in SETS: R = [r for r in (W if g == "wildreceipt" else Q) if G[g](r)]; print(f"  {g:12s} {V[g]['det2'][0]:.2f} -> {V[g]['next'][0]:.2f}  {D[g][0]:+.2f}+-{D[g][1]:.2f}  amounts {V[g]['det2'][2]:.1f} -> {V[g]['next'][2]:.1f}  under 640 pixels: {sum(r['size'] < 640 for r in R)} of {len(R)}")
    _, mean, err = jury18.minus(V, "next", "det2"); print(f"  MEAN {mean:+.2f}+-{err:.2f}"); ok = d >= 5 and d >= 3 * e and mean >= -.3 and min(x for x, _ in D.values()) >= -.5
    print(f"\nH156 {'PASSES' if ok else 'DOES NOT PASS'}: at 0.35x {d:+.2f}+-{e:.2f}")
    print("\nv60 again, z - c, mean of two seeds")
    for t, w in (("", "as it is"), ("_off", "never turned")):
        q = {g: (np.mean([V[g][f"z{s}{t}"][0] - V[g][f"c{s}{t}"][0] for s in (10, 11)]), np.mean([V[g][f"z{s}{t}"][1] - V[g][f"c{s}{t}"][1] for s in (10, 11)], 0).std()) for g in SETS}; print(f"  {w:13s}", "  ".join(f"{g} {m:+.2f}+-{s:.2f}" for g, (m, s) in q.items()), f"  mean {np.mean([m for m, _ in q.values()]):+.2f}")
    print("  turned in CORD 800:", {k: sum(r["turned"].get(k, 0) > 0 for r in Q if r["how"] == "cord800") for k in DET})
    print("  CORD 800 one by one, never turned:", {k: round(V["cord800"][f"{k}_off"][0], 2) for k in DET}); print("SHOWDONE")


if __name__ == "__main__": dict(read=read, ms=ms, show=show)[sys.argv[1]]()
