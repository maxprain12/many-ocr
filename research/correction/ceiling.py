"""H28, before training anything: how much could a corrector that sees the WHOLE RECEIPT fix?   python tools/run.py ceiling     VALIDATION only
Every line many-ocr-07 gets wrong is sorted by what a perfect corrector would need. Nothing here is a result of a model: it is an upper limit.
  pick      the right line can be built by choosing, clash by clash, between the two readings
  doubt     every wrong letter sits on a letter the readers doubt (a clash, or probability < TAU): replacing or deleting those is enough
  insert    the same, but some missing letter has to be added next to a doubtful one
  sure      at least one mistake where the readers are sure: a corrector of doubtful letters never sees it
  echo      the right text of the wrong word is READ somewhere else on the same receipt (what line-by-line correction cannot know)"""
import numpy as np
from rapidfuzz.distance import Levenshtein

from data import CHARS, D, ROOT
from model import load_reader
from vote import THR, TT, dom, look, right, runs, vote

TAU = .9
val = np.load(D / "real_val.npz"); doc = np.concatenate([np.full((dom == 0).sum(), -1), val["doc"]])
f = look(load_reader(ROOT / "ckpt/v8_long.pt").cuda(), False); g = look(load_reader(ROOT / "ckpt/v6_big.pt", "big").cuda(), True)
from bench import text
go = np.array([x[2] < THR for x in f]); out = [vote(x, y, "line-tilt") if q else text(x[0]).strip() for x, y, q in zip(f, g, go)]; ok = right(out) > 0
ch = lambda r: "".join(CHARS[x[0] - 1] for x in r)


def slots(i):
    """[(candidate a, candidate b, doubtful)] of a line."""
    A = runs(f[i][0]); p = [float(np.exp(f[i][1][s:e].max())) for _, s, e in A]
    if not go[i]: return [(c, c, q < TAU) for c, q in zip(ch(A), p)]
    B = runs(g[i][0]); pb = [float(np.exp(g[i][1][s:e].max())) for _, s, e in B]; a, b = ch(A), ch(B); S = []
    for o in Levenshtein.opcodes(a, b):
        m, n = o.src_end - o.src_start, o.dest_end - o.dest_start
        for k in range(max(m, n)):
            x = a[o.src_start + k] if k < m else ""; y = b[o.dest_start + k] if k < n else ""
            S.append((x, y, o.tag != "equal" or min(p[o.src_start + k], pb[o.dest_start + k]) < TAU))
    return S


def sort(S, t, fold):
    """Cheapest class that turns the slots into t: 0 pick, 1 doubt, 2 insert, 3 sure."""
    z = lambda c: c.upper() if fold else c
    for lvl in range(3):
        R = {0}
        def grow(R, near): return R if lvl < 2 or not near else {j + k for j in R for k in range(3) if j + k <= len(t)}
        R = grow(R, bool(S) and S[0][2])
        for q, (a, b, d) in enumerate(S):
            N = set()
            for j in R:
                for c in {a, b}:
                    if c == "": N.add(j)
                    elif j < len(t) and z(c) == z(t[j]): N.add(j + 1)
                if lvl and d: N.add(j); N.add(min(j + 1, len(t)))
            R = grow(N, d or (q + 1 < len(S) and S[q + 1][2]))
        if len(t) in R: return lvl
    return 3


for d, lab in ((1, "sroie"), (2, "cord")):
    ix = np.flatnonzero(dom == d); bad = [i for i in ix if not ok[i]]; words = {}
    for i in ix: words.setdefault(doc[i], []).append((i, out[i].upper().split()))
    C = np.zeros(4, int); E = np.zeros(4, int); nd = nt = 0; ex = []
    for i in ix:
        S = slots(i); nd += sum(s[2] for s in S); nt += len(S)
    for i in bad:
        k = sort(slots(i), TT[i], d == 1); C[k] += 1; here = out[i].upper().split(); need = [w for w in TT[i].upper().split() if w not in here]
        num = lambda w: w.strip(":.()RP$ ")
        seen = {num(w) for j, W in words[doc[i]] if j != i for w in W}; e = bool(need) and all(len(num(w)) > 2 and num(w) in seen for w in need); E[k] += e
        if e and k < 3: ex.append((out[i], TT[i]))
    n = len(ix); print(f"{lab}: {n} lines, right {100 * ok[ix].mean():.2f}%, wrong {len(bad)}; doubtful letters {100 * nd / nt:.1f}%, lines sent to the big reader {100 * go[ix].mean():.0f}%, receipts {len(words)}")
    for k, s in enumerate(("pick", "doubt", "insert", "sure")): print(f"   {s:7s} {C[k]:4d} lines ({100 * C[k] / n:5.2f} points)   with echo {E[k]:4d} ({100 * E[k] / n:.2f})")
    print("   examples of echo:", ex[:12])
print("CEILDONE")
