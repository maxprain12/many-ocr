"""H106: does undoing the camera (move2.py, move3.py) help on photographs that people really took badly? Until now every shaken picture was shaken by us.
WildReceipt (Sun et al., arXiv 2103.14470): 1,765 photographs of receipts with their text. Never used here before, neither to train nor to look. Its authors state no
licence for the pictures, so they are only measured on: nothing of them is published, copied to the repo or trained on.
Its labels have no spaces, so the score is not words: a label of three letters or more counts as found if it stands, spaces removed, in one printed row of our reading.
Second score, to see invented text: F1 of letter triples per page, spaces removed.
  python tools/run.py realshake read OUT | rivals OUT (.venv-ref, the test pictures) | show OUT REF

Written before looking (24-12). Arms, fast mode: none; duo (move2, and if it says still, the focus of move3); other (the damage measured on another picture that was
also called damaged); safe = line by line the more certain of none and duo; safe other = the same with other, its control. Accurate mode: none, duo.
A picture called still is read once and is the same in every arm, so what counts is the pictures CALLED damaged.
DECIDES: duo - none on pictures called moved, and on pictures called out of focus, each at 2 standard errors of "found", bootstrap over pictures.
  Yes: that undoing goes into the package. No: it stays out, and is reported as working only on damage made by us. safe replaces duo only if it beats it by 2.
move3 alone did not pass its own bar (hand -1.36+-0.45 against move2; limit -1), hence duo."""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; WR = ROOT.parent / "wildreceipt-raw/wildreceipt"


def files(split):
    o = []
    for l in (WR / f"{split}.txt").read_text(encoding="utf-8").splitlines():
        if l.strip(): d = json.loads(l); o.append((d["file_name"], [a["text"] for a in d["annotations"] if a["text"].strip()]))
    return o


def picture(f):
    from PIL import Image, ImageOps
    return np.asarray(ImageOps.exif_transpose(Image.open(WR / f)).convert("RGB"))


def job(a):
    import cv2; cv2.setNumThreads(1)
    import move3 as M3
    from bench import sess
    from many_ocr import engine as E
    split, lo = a; r, acc = E.Reader("fast"), E.Reader("accurate"); mv, old = sess("move3"), sess("move2"); out, last = [], ("move", .6, 7.)

    def read(q, p, k, c):
        g, z = (p.g, 1.) if k is None else (p.at(k, c), p.z); return [(v[0], float(v[1])) if (v := q.line(g, b * z)) else None for b in p.B]
    for i, (f, w) in enumerate(files(split)[lo:lo + 20]):
        try: im = picture(f)
        except Exception as e: out.append(dict(split=split, i=lo + i, bad=str(e)[:80])); continue
        p = M3.Page(E, r.det, mv, old, im); o = dict(split=split, i=lo + i, words=w, size=max(im.shape), rows=[int(v) for v in E.rows(p.B)], x=[float(b[:, 0].min()) for b in p.B], h=float(np.median(np.linalg.norm(p.B[:, 3] - p.B[:, 0], axis=1))) if len(p.B) else 0.)
        foc = p.own if p.own and p.own[0] == "focus" else None; duo = p.first or foc; o.update(first=p.first, joint=p.own, duo=duo); T = {"none": read(r, p, None, 0)}
        if duo:
            c = .02 if p.first else .04; T["duo"] = read(r, p, duo, c); T["other"] = read(r, p, last, c); T["accurate none"] = read(acc, p, None, 0); T["accurate duo"] = read(acc, p, duo, c); last = duo
        o["read"] = T; out.append(o)
    return out


def rival_job(lo):
    import ctypes
    from field import engines
    e_ = engines(False); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << 20) - 1)); o = []
    for i, (f, _) in enumerate(files("test")[lo:lo + 12]): im = picture(f); o.append(dict(i=lo + i, read={n: list(e(im)) for n, e in e_.items()}))
    return o


bare = lambda t: "".join(t.split())


def printed(o, L, drop=-.2):
    """-> rows of the reading, spaces removed"""
    R = {}
    for l, n, x in zip(L, o["rows"], o["x"]):
        if l and l[0] and l[1] > drop: R.setdefault(n, []).append((x, bare(l[0])))
    return ["".join(t for _, t in sorted(v)) for _, v in sorted(R.items())]


def score(P, F):
    """per picture: labels found, labels; shared triples, triples of the label, triples of the reading"""
    from collections import Counter
    g = lambda S: Counter(s[i:i + 3] for s in S for i in range(len(s) - 2)); o = []
    for r in P:
        T = F(r); W = [w for w in map(bare, r["words"]) if len(w) > 2]; a, b = g(W), g(T); T = list(T); n = 0
        for w in sorted(W, key=len, reverse=True):
            for i, t in enumerate(T):
                if w in t: T[i] = t.replace(w, "\0", 1); n += 1; break
        o.append((n, len(W), sum((a & b).values()), sum(a.values()), sum(b.values())))
    return np.array(o, float).reshape(-1, 5)


def found(v, i=slice(None)): v = v[i]; return 100 * v[..., 0].sum(-1) / np.maximum(v[..., 1].sum(-1), 1)
def trip(v, i=slice(None)): v = v[i]; return 200 * v[..., 2].sum(-1) / np.maximum(v[..., 3].sum(-1) + v[..., 4].sum(-1), 1)


def table(name, V, pairs):
    n = len(next(iter(V.values()))); b = np.random.default_rng(0).integers(0, n, (4000, n)); print(f"{name} ({n} pictures; found / triples)  " + "  ".join(f"{k} {found(v):.2f}/{trip(v):.2f}" for k, v in V.items()))
    for x, y in pairs:
        if x in V and y in V: print(f"      {x} - {y}: found {found(V[x]) - found(V[y]):+.2f}+-{(found(V[x], b) - found(V[y], b)).std():.2f}   triples {trip(V[x]) - trip(V[y]):+.2f}+-{(trip(V[x], b) - trip(V[y], b)).std():.2f}")


def show(out, ref):
    R = json.load(open(out, encoding="utf-8")); print("unreadable files", sum("bad" in r for r in R)); R = [r for r in R if "bad" not in r]; Q = {r["i"]: r["read"] for r in json.load(open(ref, encoding="utf-8"))}
    best = lambda a, b: [y if x is None or (y is not None and y[1] > x[1]) else x for x, y in zip(a, b)]
    for r in R:
        t = r["read"]; n = t["none"]; t.setdefault("duo", n); t.setdefault("other", n); t["safe"], t["safe other"] = best(n, t["duo"]), best(n, t["other"])
    A = ["none", "duo", "other", "safe", "safe other"]; pairs = [("duo", "none"), ("duo", "other"), ("safe", "none"), ("safe", "duo"), ("safe", "safe other"), ("accurate duo", "accurate none")]
    mv = lambda r: r["first"] is not None; fo = lambda r: r["first"] is None and r["duo"] is not None
    for name, ok in {"MOVED": mv, "moved, long (over 6)": lambda r: mv(r) and r["first"][2] > 6, "FOCUS": fo, "either": lambda r: r["duo"] is not None, "all": lambda r: True}.items():
        P = [r for r in R if ok(r)]
        if len(P) < 5: print(name, len(P), "too few"); continue
        table(name, {k: score(P, lambda r, k=k: printed(r, r["read"][k])) for k in A + (["accurate none", "accurate duo"] if name != "all" else [])}, pairs)
    N = list(next(iter(Q.values()))); P = [r for r in R if r["split"] == "test" and r["i"] in Q]
    table("test, rivals (their lines as they print them)", {k: score(P, lambda r, k=k: printed(r, r["read"][k])) for k in ("none", "duo")} | {k: score(P, lambda r, k=k: [bare(t) for t in Q[r["i"]][k]]) for k in N}, [(a, k) for a in ("none", "duo") for k in N])
    print("height of the lines, quantiles", np.round(np.quantile([r["h"] for r in R], (.1, .25, .5, .75, .9)), 1)); print("REALSHOW")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "show": show(*sys.argv[2:4])
    else:
        n = {s: len(files(s)) for s in ("train", "test")}
        with Pool(8) as p: R = [x for v in (p.map(job, [(s, i) for s in n for i in range(0, n[s], 20)], chunksize=1) if what == "read" else p.map(rival_job, range(0, n["test"], 12), chunksize=1)) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("REALSHAKE", what, len(R))
