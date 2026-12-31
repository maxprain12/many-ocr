"""H60: a jury of small readers. The same box is read twice, with two cuts (one trims both edges, the other keeps the foot of the line, where commas hang),
each by its own pair of readers and corrector. If both texts agree, that is the answer. If not, two more readings are called and the text closest to all
of them wins (minimum risk). How far the readings are from the winner is also how much the line is doubted, and doubtful lines are not printed.
  python tools/run.py team big|val|test OUT NAME...     pages: 800 CORD validation receipts, the validation pages, the exam (once per version)
  python tools/run.py team lines OUT NAME...            line validation, both cuts are the same crop
  python tools/run.py team show OUT NAME-NAME...        F1 and paired bootstrap over receipts
  python tools/run.py team ms NAME...                   one pinned core, every 8th exam page (times only, nothing is scored)
NAMES: team (diffusion correctors), plain (the control, same jury), solo (many-ocr-09), solo15 (many-ocr-09, stricter drop); fold, foldplain, fsolo: the same with readers of folded receipts; team+, fold+... vote letter by letter where the four readings clash; team+$: and the sums of the receipt settle doubtful amounts (balance.py)"""
import json, sys, time
from multiprocessing import Pool

import numpy as np
from rapidfuzz.distance import Levenshtein as Lv

import balance
from cordbig import ROOT, grow, tally

MARGINS = ("-0.08", "-0.12:0"); CUT = {"solo15": -.15}                              # everything else drops below -.2
# small readers A, E, B, F; big readers of each cut; correctors of each cut. "fold": the four small and the two big also studied folded receipts (fold.py)
SETS = {"team": ("pb_10", "pf_10", "pb_11", "pf_11", "pb_b", "pf_b", "pb_diff_s0", "pf_diff_s0"), "fold": ("fd_b10", "ff_10", "fd_b11", "ff_11", "fd_bb", "ff_b", "fd_diff_s0", "ff_diff_s0")}
SETS["mix"] = ("fd_b10", "pf_10", "fd_b11", "pf_11", "fd_bb", "pf_b", "pb_diff_s0", "pf_diff_s0")      # half way: only the first cut, old correctors
# "wild": small readers of the first cut and its big one also studied real photographs labelled by the jury itself (wild.py)
SETS["wild"] = ("wj_b10", "pf_10", "wj_b11", "pf_11", "wj_bb", "pf_b", "fd_diff_s0", "pf_diff_s0")
# "foil": as "wild", trained so that the right separator must beat the wrong one (train3.py --foil sep)
SETS["foil"] = ("sc_b10", "pf_10", "sc_b11", "pf_11", "sc_bb", "pf_b", "fd_diff_s0", "pf_diff_s0")
# "shk": the second pair (B, F) also studied shaken and blurred lines (shake.py). many-ocr-16 is "shk+"
SETS["shk"] = ("pb_10", "pf_10", "hz_11", "hy_11", "pb_b", "pf_b", "pb_diff_s0", "pf_diff_s0")
# "far": the first member is many-ocr-17: its small reader sees the whole line (globalread.py), its big one knows more fonts (gfonts.py). Alone, "far17"
SETS["far"] = ("fr_10", "pf_10", "hz_11", "hy_11", "gx_b", "pf_b", "pb_diff_s0", "pf_diff_s0")
# "far18": many-ocr-18, the same with the small reader trained for 16 million lines on whole labels (long.py, whole.py). Alone, "long18"
SETS["far18"] = ("lfo_11",) + SETS["far"][1:]
# "far19": many-ocr-19, the 18 whose small reader also studied amounts with a decimal comma (comma_train.py). Alone, "long19"
SETS["far19"] = ("cm_11",) + SETS["far"][1:]
# "tp0", "tp1", "tw1": the jury of many-ocr-11 made again from nothing, one per stack (stack.py, H148)
for _k in ("p0", "p1", "w1"): SETS["t" + _k] = tuple(f"{_k}_{x}" for x in ("pb10", "pf10", "pb11", "pf11", "pbb", "pfb", "pbd", "pfd"))
SETS |= {a: tuple(x.replace("diff", "plain") for x in SETS[b]) for a, b in (("plain", "team"), ("foldplain", "fold"), ("wildplain", "wild"), ("foilplain", "foil"))}; ALONE = {"long19": "far19", "long18": "far18", "far17": "far", "solo": "team", "soloplain": "plain", "solo15": "team", "fsolo": "fold", "fsoloplain": "foldplain", "wsolo": "wild", "wsoloplain": "wildplain", "csolo": "foil", "csoloplain": "foilplain"}


# "e" before a name: the eye (eye.py) looks again at every comma or dot between digits. "lsolo", the control: the readers' own odds plus a constant (chosen on CORD validation)
LEAN = {"lsolo": 3.}


def eyed(get, m, name):
    """Puts the eye on one member of the jury: its readers are tapped, their network calls stay the same."""
    from eye import Eye, Tap
    m.r, m.r2 = Tap(m.r), Tap(m.r2); return Eye(get("eye"), m.r, m.r2, LEAN.get(name))


def settle(L):
    """[(text, certainty)] -> the text at least distance from all, weighted by certainty; its certainty minus the mean disagreement."""
    if len({t for t, _ in L}) == 1: return L[0][0], max(q for _, q in L)
    w = [np.exp(3 * q) for _, q in L]; t = min((sum(b * Lv.distance(t, u) for b, (u, _) in zip(w, L)), -q, t) for t, q in L)[2]
    return t, max(q for _, q in L) - float(np.mean([Lv.normalized_distance(t, u) for u, _ in L]))


class Once:
    """A session that remembers its last line: the big readers serve two members of the jury and run once."""
    def __init__(s, r): s.r, s.k, s.v = r, None, None

    def run(s, o, d):
        k = d["x"].tobytes()
        if k != s.k: s.v = s.r.run(o, d); s.k = k
        return s.v


class Team:
    def __init__(s, get, kind="team", letters=False, eye=False):
        from correct import Correct
        s.letters = letters; A, E, B, F, b, f, cb, cf = SETS[kind]; b, f = Once(get(b)), Once(get(f)); mk = lambda small, big, c: Correct(get(small), big, get(c), 1)
        s.m = [mk(A, b, cb), mk(E, f, cf), mk(B, b, cb), mk(F, f, cf)]; s.lines = s.more = 0; s.eye = eyed(get, s.m[0], "") if eye else None

    def __call__(s, x, x2):
        k = s.m[0].calls
        def r(i, v): t = s.m[i](v); return t, float(s.m[i].conf), s.m[i].pr
        L = [r(0, x)] + ([r(1, x2)] if x2 is not None else []); s.lines += 1
        if len(L) == 2 and L[0][0] != L[1][0]: s.more += 1; L += [r(2, x), r(3, x2)]
        t, s.conf = settle([(a, q) for a, q, _ in L]); s.alts = sorted({a for a, _, _ in L}) if len(L) == 4 else []
        if s.letters and len(L) == 4: from juror import columns; t = columns([L])[0]
        if s.eye: look = lambda u: s.eye(u, x, s.m[0].calls > k); t = look(t); s.alts = [look(a) for a in s.alts]
        return t


class Solo:
    def __init__(s, get, kind="team", eye=None):
        from correct import Correct
        k = SETS[kind]; s.m = Correct(get(k[0]), get(k[4]), get(k[6]), 1); s.eye = eyed(get, s.m, eye) if eye else None

    def __call__(s, x, x2=None):
        k = s.m.calls; t = s.m(x); s.conf = float(s.m.conf); return s.eye(t, x, s.m.calls > k) if s.eye else t


def make(names):
    from bench import sess
    S = {}

    def get(n):
        if n not in S: S[n] = sess(n)
        return S[n]
    def one(n):
        if n in ALONE: return Solo(get, ALONE[n])
        e = n[1:]
        if n[0] in "el" and e in ALONE: return Solo(get, ALONE[e], n)
        e = e.rstrip("+$")
        return Team(get, e, "+" in n, True) if n[0] == "e" and e in SETS else Team(get, n.rstrip("+$"), "+" in n)
    return {n: one(n) for n in names}


def read(im, d, R):
    from bench_real import prep
    from detect import cut
    from page_eval import grey
    g = grey(im); o = {n: [] for n in R}; two = any(isinstance(r, Team) for r in R.values())
    for b in d(g):
        X = [cut(g, grow(b, m)) for m in MARGINS[:1 + two]]; X = [prep(x) if x is not None and x.shape[0] >= 6 else None for x in X]
        if X[0] is None: continue
        for n, r in R.items():
            t = r(X[0], X[1] if two else None)
            if r.conf > CUT.get(n, -.2): o[n].append((t, r.alts) if n.endswith("$") else t)
    return {n: balance.page(v) if n.endswith("$") else v for n, v in o.items()}


def job(a):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    what, lo, hi, names = a
    from bench import sess
    from detect import Detect
    d = Detect(sess("det2")); R = make(names)
    if what == "big":
        import cordbig
        P = ((im, w, "cord") for im, w, _ in cordbig.chunk(lo))
    elif what == "test":
        import page_exam as e
        P = ((im, w, e.kind(lo + i)) for i, (im, w, _) in enumerate(e.chunk(lo, hi)))
    else:
        from pages import pages
        P = [(im, y["words"], k) for k, im, y in pages("val")[lo:hi]]
    return [dict(set=k, words=w, read=read(im, d, R)) for im, w, k in P], {n: (r.more, r.lines) for n, r in R.items() if isinstance(r, Team)}


def line_job(a):
    import torch; torch.set_num_threads(1)
    from bench_real import prep
    from real import load
    lo, hi, names = a; X, T, S = load("real_val"); R = make(names)
    return [dict(set=str(S[i]), t=T[i], read={n: r(*(prep(X[i]),) * 2) for n, r in R.items()}) for i in range(lo, min(hi, len(X)))]


def f1(v, i): return 200 * v[i, 0].sum(-1) / (v[i, 1].sum(-1) + v[i, 2].sum(-1))


if __name__ == "__main__":
    what, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    if what in ("big", "val", "test"):
        n, st = {"big": (800, 20), "val": (160, 20), "test": (461, 12)}[what]
        with Pool(8) as p: R = p.map(job, [(what, i, min(n, i + st), names) for i in range(0, n, st)], chunksize=1)
        P = [x for r, _ in R for x in r]; assert len(P) == n; (ROOT / out).write_text(json.dumps(P, ensure_ascii=False), encoding="utf-8")
        for m in R[0][1]: print(m, "lines that needed the whole jury: %.1f%%" % (100 * sum(c[m][0] for _, c in R) / sum(c[m][1] for _, c in R)))
        print("PAGESDONE")
    elif what == "lines":
        with Pool(8) as p: P = [x for r in p.map(line_job, [(i, i + 200, names) for i in range(0, 3200, 200)], chunksize=1) for x in r]
        for k in ("sroie", "cord"):
            u = (lambda s: s.upper()) if k == "sroie" else (lambda s: s); H = {n: np.array([u(x["read"][n].strip()) == u(x["t"]) for x in P if x["set"] == k], float) for n in names}
            for n in names: e = 100 * (H[n] - H[names[-1]]); print(f"{k:6s} {n:8s} {100 * H[n].mean():.2f}  minus {names[-1]} {e.mean():+.2f}+-{e.std() / len(e) ** .5:.2f}")
        print("LINESDONE")
    elif what == "show":
        P = None
        for f in out.split(","):                                   # A.json,B.json#q8: the same pages read by two runs, names of the second get "#q8"
            f, _, tag = f.partition("#"); R = json.loads((ROOT / f).read_text(encoding="utf-8")); R = [dict(p, read={n + ("#" + tag if tag else ""): t for n, t in p["read"].items()}) for p in R]
            assert P is None or [p["words"] for p in P] == [p["words"] for p in R]; P = R if P is None else [dict(p, read=p["read"] | r["read"]) for p, r in zip(P, R)]
        skip = set(json.loads((ROOT / "results/sroie_test_in_train.json").read_text())) if "exam" in out else set()
        for k in ("sroie", "cord"):
            Q = [p for i, p in enumerate(P) if p["set"] == k and i not in skip]
            if not Q: continue
            u = (lambda s: s.upper()) if k == "sroie" else (lambda s: s)
            V = {n: tally([[u(w) for w in p["words"]] for p in Q], [[u(t) for t in p["read"][n]] for p in Q]) for n in Q[0]["read"]}
            i = np.random.default_rng(0).integers(0, len(Q), (4000, len(Q)))
            for n, v in V.items(): h, a, b = v.sum(0); print(f"{k:6s} {n:8s} pages {len(Q)} recall {100 * h / a:.2f} precision {100 * h / b:.2f} F1 {200 * h / (a + b):.2f}")
            for q in names: a, b = q.split("-"); print(f"   {q}: {f1(V[a], slice(None)) - f1(V[b], slice(None)):+.2f}+-{(f1(V[a], i) - f1(V[b], i)).std():.2f}")
        print("SHOWDONE")
    else:
        import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
        from bench import sess
        from detect import Detect
        import page_exam as e
        e.pin(); d = Detect(sess("det2")); P = [p[0] for p in e.chunk(0, e.N, 8)]
        for n in sys.argv[2:]:
            R = make([n]); read(P[0], d, R); t = []
            for im in P: q = time.perf_counter(); read(im, d, R); t.append(1000 * (time.perf_counter() - q))
            e.keep({n: t}); print(n, "median ms", round(float(np.median(t))), "mean", round(float(np.mean(t))), "pages", len(t), flush=True)
        print("MSDONE")
