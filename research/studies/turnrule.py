"""H153, second part (31-12): a better rule for deciding which way up a page is. Processor only; the exam is not opened, nothing is published, the package is not changed.
  python tools/run.py turnrule read       every page seen from its four sides by four fast modes -> results_turnrule.json, ends with SIDESDONE
  python tools/run.py turnrule choose     the rules on the CHOOSE half only; writes the winner in turnrule_pick.json (never written twice)
  python tools/run.py turnrule confirm    the winner against the rule of today on the CONFIRM half, once

np.rot90 loses nothing, so a page seen from its four sides once tells what any rule would do whichever way the page comes in: 4 starts, no new reading.
Seen from each side: the 16 longest boxes, each read as it stands and again with its corners turned half way round (same line, upside down; no new search for lines).

Written before looking at any of these numbers (31-12).
Models: ws_10 (= many-ocr-18, published), ws_11, ps_10, ps_11 (no Wikipedia; the ones that fail most). What is wanted is a rule that holds for readers still to come.
CHOOSE   CORD 800 pages in even blocks of 20, srd 0-95, wear2 receipts 0-31
CONFIRM  CORD 800 odd blocks, srd 96-192, wear2 receipts 32-63, SROIE 60 + CORD validation 100, and 422 WildReceipt pictures (training list, 1::3), never looked at for this
         CORD, srd and wear2 had already shown how often today's rule fails (turned.py), in both halves. WildReceipt is the part really unseen.
TRUTH    the side from which ws_10 finds most true words (three letters or more) in those 16 boxes; the side it came in if nothing beats it by two words. It uses the labels, not a rule.
HARM     a page that came in upright and is turned.   MISS   a page that came in turned by 90, 180 or 270 and does not end upright. Both in % of pages, mean of the four models.
RULES
  today        median letters (up to 12) x exp(6 x median certainty) of 8 boxes, upright gets x1.3; not tried if 6 letters and certainty over -0.12
  bonus b      the same with upright x b, b in 2, 3, 5
  wide b       the same, 16 boxes, b in 1.3, 2, 3
  sum b        sum over the 16 boxes in place of the median, b in 1.3, 2, 3
  vote p       half turn: every line of the page against ITSELF upside down; turned only if at least 3 lines decide and a share p of them prefers it, p in .6, .7, .8. Quarter turns: sum, x2
PICK     among the rules whose MISS on CHOOSE is not over today's + 0.2, the least HARM; then the least MISS; then the cheapest.
PASSES on CONFIRM, all three, error by receipts (bootstrap, 4 models together):
  1  HARM at most half of today's, and today - new >= 2 errors
  2  MISS not over today's + 0.3, and none of the three turns over + 0.5
  3  for ws_10 alone, neither HARM nor MISS is higher than today's by more than one page in a thousand
Cost is told as searches and readings per page; ms wait for an idle machine. Anything else: it does not pass, and is said so. No limit moves afterwards."""
import json, math, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; ARMS = ("ws_10", "ws_11", "ps_10", "ps_11"); OUT = ROOT / "results_turnrule.json"; PICK = ROOT / "turnrule_pick.json"


def load(s, lo, how):
    """[(picture, true words, receipt, half)]"""
    if s in ("srd", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}
        return [(im, W[f], f"srd {f}", "choose" if lo + i < (96 if s == "srd" else 32) else "confirm") for i, (f, h, im) in enumerate(pictures(s, lo, how))]
    if s == "big":
        import cordbig
        return [(im, w, f"big {lo + i}", "confirm" if lo // 20 % 2 else "choose") for i, (im, w, _) in enumerate(cordbig.chunk(lo))]
    if s == "val":
        from pages import pages
        return [(im, y["words"], f"val {lo + i}", "confirm") for i, (k, im, y) in enumerate(pages("val")[lo:lo + 20])]
    from realshake import files, picture
    o = []
    for i, (f, w) in list(enumerate(files("train")))[1::3][lo:lo + 12]:
        try: o.append((picture(f), " ".join(w).split(), f"wild {i}", "confirm"))
        except Exception as e: print("bad picture", i, str(e)[:60], flush=True)
    return o


def job(a):
    import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)     # below normal: the queue goes first
    import cv2; cv2.setNumThreads(1)
    from many_ocr import engine as E
    R = {n: E.Reader("fast", models=f"models_x/{n}") for n in ARMS}; out = []

    def look(r, g, q):
        x = E.cut(g, q, *E.CUTS[0])
        if x is None: return None
        _, (t, _, c) = E.soft(r.m[0].r.run(None, {"x": x})[1][0])
        return len(E.runs(t)), round(c, 4), "".join(E.CHARS[v - 1] for i, v in enumerate(t) if 0 < v <= len(E.CHARS) and (i == 0 or t[i - 1] != v))
    for im, w, f, half in load(*a):
        g = E.lamp(E.picture(im)); T = {x.upper() for x in w if sum(c.isalnum() for c in x) >= 3}; d = dict(set=a[0], how=a[2], receipt=f, half=half, arms={})
        for n, r in R.items():
            S = []
            for k in range(4):
                v = np.ascontiguousarray(np.rot90(g, k)); B = E.detect(r.det, v); L = []; seen = set()
                for q in sorted(B, key=lambda q: -np.linalg.norm(q[1] - q[0]))[:16]:
                    u = look(r, v, q); o = look(r, v, q[[2, 3, 0, 1]])
                    if u: seen |= {x for x in u[2].upper().split() if x in T}
                    L.append((u[:2] if u else None, o[:2] if o else None))
                S.append(dict(boxes=len(B), lines=L, hits=len(seen)))
            d["arms"][n] = S
        out.append(d)
    return out


# ---------------------------------------------------------------- the rules: sides seen from where the page came in -> quarter turns, searches, readings
def worth(L, m):
    v = [x[0] for x in L[:m] if x[0]]; return tuple(np.median(v, 0)) if v else (0, -9.)


def one(x): return min(x[0], 12) * math.exp(6 * x[1]) if x else 0.


def rule(kind, p):
    m = 16 if kind in ("wide", "sum", "vote") else 8

    def f(S):
        if S[0]["boxes"] < 3: return 0, 1, 0
        n, c = worth(S[0]["lines"], 8); r = min(8, S[0]["boxes"])
        if n >= 6 and c > -.12: return 0, 1, r
        if kind == "vote":
            L = S[0]["lines"]; r += 2 * len(L) - min(8, len(L)); D = [(one(a), one(b)) for a, b in L]; D = [b > a for a, b in D if max(a, b) >= 1 and max(a, b) >= 1.3 * min(a, b)]
            half = len(D) >= 3 and sum(D) >= p * len(D); V = {k: sum(one(a) for a, _ in S[k]["lines"]) for k in (1, 3)}; q = max(V, key=V.get); r += sum(len(S[k]["lines"]) for k in (1, 3))
            if V[q] > 2 * max(sum(one(a) for a, _ in L), sum(one(b) for _, b in L)): return q, 3, r
            return (2 if half else 0), 3 + half, r

        def total(k):
            if kind == "sum": return sum(one(a) for a, _ in S[k]["lines"])
            n, c = worth(S[k]["lines"], m); return min(n, 12) * math.exp(6 * c)
        return max((0, 2, 1, 3), key=lambda k: total(k) * (p if k == 0 else 1)), 4, sum(min(m, len(S[k]["lines"])) for k in range(4))
    return f


RULES = {"today": rule("today", 1.3)} | {f"bonus {b}": rule("bonus", b) for b in (2, 3, 5)} | {f"{k} {b}": rule(k, b) for k in ("wide", "sum") for b in (1.3, 2, 3)} | {f"vote {p}": rule("vote", p) for p in (.6, .7, .8)}


def upright(r):
    h = [s["hits"] for s in r["arms"]["ws_10"]]; k = int(np.argmax(h)); return k if h[k] >= h[0] + 2 else 0


def table(P, name):
    """page x model x turns the page still needs (0 = came in upright): failed or not; and the mean searches and readings of the upright ones"""
    f = RULES[name]; o = np.zeros((len(P), len(ARMS), 4)); c = np.zeros((len(P), len(ARMS), 2))
    for i, r in enumerate(P):
        up = upright(r)
        for j, n in enumerate(ARMS):
            S = r["arms"][n]
            for w in range(4):
                a = (up - w) % 4; k, d, l = f([S[(a + t) % 4] for t in range(4)]); o[i, j, w] = k != w
                if w == 0: c[i, j] = d, l
    return o, c.mean((0, 1))


def line(name, o, c):
    return f"{name:10s} harm {100 * o[:, :, 0].mean():5.2f}   miss {100 * o[:, :, 1:].mean():5.2f}  (90 {100 * o[:, :, 1].mean():.2f}, 180 {100 * o[:, :, 2].mean():.2f}, 270 {100 * o[:, :, 3].mean():.2f})   searches {c[0]:.2f} readings {c[1]:.1f}"


def half(h): return [r for r in json.load(open(OUT, encoding="utf-8")) if r["half"] == h]


def choose():
    assert not PICK.exists(), "already chosen"
    P = half("choose"); T = {n: table(P, n) for n in RULES}; print(len(P), "pages; not upright by the labels:", sum(upright(r) > 0 for r in P))
    for n, (o, c) in T.items(): print(line(n, o, c))
    miss = lambda n: 100 * T[n][0][:, :, 1:].mean(); ok = [n for n in RULES if n != "today" and miss(n) <= miss("today") + .2]
    w = min(ok, key=lambda n: (round(T[n][0][:, :, 0].mean(), 6), round(miss(n), 6), T[n][1][0] * 10 + T[n][1][1])) if ok else None
    PICK.write_text(json.dumps(dict(pick=w, allowed=ok))); print("PICK", w, "of", ok)


def confirm():
    w = json.loads(PICK.read_text())["pick"]; P = half("confirm"); A, B = table(P, "today"), table(P, w); print(len(P), "pages; not upright by the labels:", [(r["receipt"], upright(r)) for r in P if upright(r)])
    for s in ("all", "big", "srd", "wear2", "val", "wild"):
        i = [k for k, r in enumerate(P) if s in ("all", r["set"])]; print(f"\n{s}: {len(i)} pages")
        for n, (o, c) in (("today", A), (w, B)): print("  " + line(n, o[i], c))
    for j, a in enumerate(ARMS):
        print(f"\n{a}")
        for n, (o, c) in (("today", A), (w, B)): print("  " + line(n, o[:, j:j + 1], c))
    K = {}; g = np.array([K.setdefault(r["receipt"], len(K)) for r in P]); I = np.random.default_rng(0).integers(0, len(K), (4000, len(K))); z = np.bincount(g).astype(float)

    def diff(s):
        d = (A[0] - B[0])[:, :, s].mean((1, 2)); v = np.bincount(g, d); return 100 * d.mean(), 100 * (v[I].sum(1) / z[I].sum(1)).std()
    h, he = diff([0]); m, me = diff([1, 2, 3]); ha, hb = (100 * x[0][:, :, 0].mean() for x in (A, B)); each = [-diff([k])[0] for k in (1, 2, 3)]; a, b = (x[0][:, 0] for x in (A, B))
    r1 = hb <= ha / 2 and h >= 2 * he; r2 = -m <= .3 and max(each) <= .5; r3 = 100 * (b[:, 0].mean() - a[:, 0].mean()) <= .1 and 100 * (b[:, 1:].mean() - a[:, 1:].mean()) <= .1
    print(f"\nharm today - new {h:+.2f}+-{he:.2f}   miss today - new {m:+.2f}+-{me:.2f}   miss new - today by turn {[round(x, 2) for x in each]}\n1 {r1}  2 {r2}  3 {r3}  ->", "PASSES" if r1 and r2 and r3 else "DOES NOT PASS"); print("CONFIRMDONE")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        from blend import KINDS
        J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)] + [("wild", i, "") for i in range(0, 422, 12)]
        with Pool(6) as p:
            R = []
            for k, v in enumerate(p.imap(job, J)): R += v; print(k + 1, "of", len(J), flush=True)
        json.dump(R, open(OUT, "w", encoding="utf-8")); print("SIDESDONE", len(R))
    else: dict(choose=choose, confirm=confirm)[sys.argv[1]]()
