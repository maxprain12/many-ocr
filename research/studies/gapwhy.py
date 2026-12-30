"""H108: PP-OCRv6 small finds 6.9 points more labels than our fast mode on WildReceipt. Is that finding the lines or reading them?
Three sets of boxes (ours, small's, the ones drawn by the people who labelled) times two readers (ours, small's). Every third picture of the TRAINING list, never the test list.
WildReceipt states no licence: measured on, never trained on, never published.
  python tools/run.py gapwhy read OUT  (.venv-ref)     python tools/run.py gapwhy show OUT

Written before looking (24-12). Same score for all six: rows() puts the pieces of a printed row together, spaces removed, a label of three letters or more counts if it stands
in one row. Every pair is read with two or three cuts of the box, because each reader is used to the boxes of its own detector; the cut of a pair is chosen on the even
pictures and scored on the odd ones, and the other way round.
READER = mean over the box sets of (small reads - we read). FINDER = mean over the readers of (small's boxes - ours). The larger one, if it leads by 2 standard errors, is what the
next queues work on. Third look, without any rows: the labelled box alone, exact text; where small is right and we are not, which letters."""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; STEP = 12
CUT = {"ours": (0., -.08, -.16), "small": (0., -.08, .08)}          # reader -> margins tried, top and bottom, in heights of the box


def quads():
    from realshake import WR
    o = []
    for l in (WR / "train.txt").read_text(encoding="utf-8").splitlines()[::3]:
        d = json.loads(l); A = [a for a in d["annotations"] if a["text"].strip()]; o.append((d["file_name"], [a["text"] for a in A], [upright(a["box"]) for a in A]))
    return o


def upright(b):
    """eight numbers -> corners from top left, clockwise; reading direction = the long side, to the right"""
    q = np.array(b, np.float32).reshape(4, 2); c = q.mean(0); q = q[np.argsort(np.arctan2(*(q - c).T[::-1]))]; k = int(np.argmin(q.sum(1))); return np.roll(q, -k, 0)


def job(lo):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import engine as E
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    from realshake import picture
    P = {"Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": ModelType.SMALL, "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType.SMALL, "Rec.lang_type": LangRec.CH, "EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error"}
    e, one = RapidOCR(params=P), RapidOCR(params=P | {"Global.text_score": 0.}); r = E.Reader("fast"); out = []

    def small(im, q, m):
        v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; q = q + np.stack([-v * m, -v * m, v * m, v * m]); w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))); h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
        if w < 6 or h < 6: return None
        a = cv2.warpPerspective(im, cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        t = one(np.ascontiguousarray(a[..., ::-1]), use_det=False, use_cls=False, use_rec=True); return [t.txts[0], float(t.scores[0])] if t.txts else None

    def ours(g, q, m):
        x = E.cut(g, q, m, m)
        if x is None: return None
        t, c, _ = r.m[0](x); return [t, float(c)]
    for i, (f, w, Q) in enumerate(quads()[lo:lo + STEP]):
        try: im = picture(f)
        except Exception: continue
        g = E.lamp(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2GRAY)); t = e(np.ascontiguousarray(im[..., ::-1]), use_det=True, use_cls=False, use_rec=True)
        B = {"ours": E.detect(r.det, g), "small": np.zeros((0, 4, 2), np.float32) if t.boxes is None else np.asarray(t.boxes, np.float32), "label": np.array(Q, np.float32).reshape(-1, 4, 2)}
        out.append(dict(i=lo + i, words=w, whole=[] if t.txts is None else list(t.txts), boxes={k: b.round(1).tolist() for k, b in B.items()}, rows={k: [int(n) for n in E.rows(b)] for k, b in B.items()},
                        read={f"{k}|{who}|{m}": [fn(p, q, m) for q in b] for k, b in B.items() for who, fn, p in (("ours", ours, g), ("small", small, im)) for m in CUT[who]}))
    return out


def lines(r, key):
    b, who, _ = key.split("|"); R = {}; drop = -.2 if who == "ours" else .5
    for v, n, q in zip(r["read"][key], r["rows"][b], r["boxes"][b]):
        if v and v[0] and v[1] > drop: R.setdefault(n, []).append((min(p[0] for p in q), "".join(v[0].split())))
    return ["".join(t for _, t in sorted(v)) for _, v in sorted(R.items())]


def show(out):
    from realshake import bare, found, score, trip
    P = json.load(open(out, encoding="utf-8")); n = len(P); b = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n); odd = al % 2 == 1
    V = {k: score(P, lambda r, k=k: lines(r, k)) for k in P[0]["read"]}; whole = score(P, lambda r: [bare(t) for t in r["whole"]]); S = {}
    print(n, "pictures; found / triples by cut"); [print("  ", k, f"{found(v):.2f}/{trip(v):.2f}") for k, v in V.items()]
    for bx in ("ours", "small", "label"):
        for who in CUT:
            K = [f"{bx}|{who}|{m}" for m in CUT[who]]; best = [max(K, key=lambda k: found(V[k], h)) for h in (np.flatnonzero(~odd), np.flatnonzero(odd))]          # chosen on the other half
            S[bx, who] = np.where(odd[:, None], V[best[0]], V[best[1]]); print(f"boxes {bx:6s} reader {who:6s} found {found(S[bx, who]):.2f} triples {trip(S[bx, who]):.2f}   cuts {[k.split('|')[2] for k in best]}")
    print(f"small whole, as it prints: {found(whole):.2f}/{trip(whole):.2f}")

    def say(t, f): print(f"{t:46s} " + "  ".join(f"{nm} {f(fn, al):+.2f}+-{np.std(f(fn, b)):.2f}" for nm, fn in (("found", found), ("triples", trip))))
    for bx in ("ours", "small", "label"): say(f"reader, on the boxes of {bx}: small - ours", lambda fn, i, bx=bx: fn(S[bx, "small"], i) - fn(S[bx, "ours"], i))
    for who in CUT: say(f"finder, read by {who}: small's boxes - ours", lambda fn, i, who=who: fn(S["small", who], i) - fn(S["ours", who], i)); say(f"finder, read by {who}: labelled boxes - ours", lambda fn, i, who=who: fn(S["label", who], i) - fn(S["ours", who], i))
    rd = lambda fn, i: (sum(fn(S[bx, "small"], i) - fn(S[bx, "ours"], i) for bx in ("ours", "small"))) / 2; fi = lambda fn, i: (sum(fn(S["small", w], i) - fn(S["ours", w], i) for w in CUT)) / 2
    say("READER", rd); say("FINDER", fi); say("READER - FINDER", lambda fn, i: rd(fn, i) - fi(fn, i)); say("all: small small - ours ours", lambda fn, i: fn(S["small", "small"], i) - fn(S["ours", "ours"], i))
    alone(P, V, found)
    print("GAPSHOW")


def alone(P, V, found):
    """the labelled boxes, one by one"""
    from many_ocr.engine import STOI
    from rapidfuzz.distance import Levenshtein as Lv
    from realshake import bare
    a, s = (max((k for k in V if k.startswith(f"label|{w}|")), key=lambda k: found(V[k])) for w in ("ours", "small")); T = []
    for r in P:
        for w, x, y, q in zip(r["words"], r["read"][a], r["read"][s], r["boxes"]["label"]):
            q = np.array(q); h = np.linalg.norm(q[3] - q[0]); T.append((bare(w), bare(x[0]) if x else "", bare(y[0]) if y else "", x[1] if x else -9, h, np.linalg.norm(q[1] - q[0]) / max(h, 1), r["i"]))
    n = len(T); kind = {"right": lambda t, w: t == w, "but capitals": lambda t, w: t != w and t.lower() == w.lower(), "but signs": lambda t, w: t.lower() != w.lower() and only(t) == only(w)}; only = lambda t: "".join(c for c in t.lower() if c.isalnum())
    print(f"labelled boxes alone: {n}, with a letter we do not have {100 * np.mean([any(c not in STOI for c in t[0]) for t in T]):.2f} %")
    for name, f in kind.items(): print(f"   {name:13s} ours {100 * np.mean([f(t[1], t[0]) for t in T]):.2f}  small {100 * np.mean([f(t[2], t[0]) for t in T]):.2f}")
    print("   empty         ours", round(100 * np.mean([not t[1] for t in T]), 2), " small", round(100 * np.mean([not t[2] for t in T]), 2))
    for nm, k, e in (("letters in the label", lambda t: len(t[0]), (1, 3, 6, 10, 16, 99)), ("height in pixels", lambda t: t[4], (0, 12, 16, 22, 32, 999)), ("our certainty", lambda t: t[3], (-10, -.5, -.2, -.06, -.02, 1))):
        for lo, hi in zip(e, e[1:]):
            q = [t for t in T if lo <= k(t) < hi]
            if q: print(f"   {nm} {lo}-{hi}: {len(q)}  ours {100 * np.mean([t[1] == t[0] for t in q]):.1f}  small {100 * np.mean([t[2] == t[0] for t in q]):.1f}")
    L = [t for t in T if t[2] == t[0] != t[1]]; R = [t for t in T if t[1] == t[0] != t[2]]; print("small right and we wrong", len(L), " the other way", len(R)); c, typ = Counter(), Counter()
    for w, x, *_ in L:
        O = [(w[o.src_start:o.src_end], x[o.dest_start:o.dest_end]) for o in Lv.opcodes(w, x) if o.tag != "equal"]; c.update(O); d = Lv.distance(w, x); typ["empty" if not x else "one letter" if d == 1 else "two" if d == 2 else "half or more of it" if d > len(w) / 2 else "three or more"] += 1
        if d <= 2: [typ.update(["  sign lost" if not b and not a.isalnum() else "  letter lost" if not b else "  added" if not a else "  capital" if a.lower() == b.lower() else "  sign for sign" if not (a.isalnum() or b.isalnum()) else "  digit for digit" if a.isdigit() and b.isdigit() else "  other swap"]) for a, b in O]
    print(typ.most_common()); print("label -> ours", c.most_common(45)); r = np.random.default_rng(1)
    for i in r.permutation(len(L))[:60]: w, x, _, q, h, k, p = L[i]; print(f"   {w!r:40s} {x!r:40s} {q:.2f} h {h:.0f} wide {k:.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "show": show(sys.argv[2])
    else:
        with Pool(10) as p: R = [x for v in p.imap(job, range(0, len(quads()), STEP)) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("GAPREAD", len(R))
