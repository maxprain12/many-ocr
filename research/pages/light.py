"""H64: the same jury with less work. From the readings kept by juror.py (nothing is read again): F1 on 800 CORD validation receipts and how many nets run per line.
  python tools/run.py light ms       time of each net on one pinned core, on real line widths (needs an idle machine)
  python tools/run.py light          policies.  FIRST / REST @T : if the two small readers alone give the same text, and the less sure is above T, nothing else runs"""
import json, sys, time

import numpy as np

from cordbig import ROOT, tally
from data import D
from team import f1, settle

NETS = ("small", "big", "corrector")
if sys.argv[1:] == ["ms"]:
    import torch; torch.set_num_threads(1)
    import page_exam as e
    from bench import sess
    from data import NCLS
    e.pin(); W = [(int(w) + 23) // 8 * 8 for w in np.random.default_rng(0).choice(np.load(D / "pbox.npz")["W"], 300)]; o = {}
    for n, m, k in (("small", "pb_10", 1), ("big", "pb_b", 1.25)):
        s = sess(m); X = [np.random.default_rng(1).normal(0, .5, (1, 1, 32, round(w * k / 8) * 8)).astype(np.float32) for w in W]; [s.run(None, {"x": x}) for x in X[:50]]; t = time.perf_counter(); [s.run(None, {"x": x}) for x in X]; o[n] = 1000 * (time.perf_counter() - t) / len(X)
    c = sess("pb_diff_s0"); df = c.get_inputs()[3].shape[2]; T = 20; v = dict(state=np.zeros((1, T), np.int64), abw=np.zeros((1, T, 3), np.int64), d=np.zeros((1, T), np.int64), feat=np.zeros((1, T, df), np.float32), prob=np.zeros((1, T, NCLS), np.float32), prior=np.zeros((1, T, NCLS), np.float32))
    [c.run(None, v) for _ in range(50)]; t = time.perf_counter(); [c.run(None, v) for _ in range(300)]; o["corrector"] = 1000 * (time.perf_counter() - t) / 300; print(o); (ROOT / "results_net_ms.json").write_text(json.dumps(o)); sys.exit()

ms = json.loads((ROOT / "results_net_ms.json").read_text()); P = json.loads((D / "jury_big.json").read_text(encoding="utf-8")); W = [p["words"] for p in P]; n = len(P); I = np.random.default_rng(0).integers(0, n, (3000, n)); ID = {c: i for i, c in enumerate("AEBFC")}
BIG = dict(A="b", B="b", E="f", F="f", C="c"); CUTS = (-.3, -.25, -.2, -.17, -.15); fold = np.arange(n) % 2


def run(first, rest, T=None):
    """-> F1 per page at each cut, ms of nets per page"""
    S, cost = [], np.zeros(n)
    for i, p in enumerate(P):
        o = []
        for L in p["read"]:
            sm, bg, co = set(), set(), 0

            def use(cs):
                nonlocal co
                for c in cs:
                    m = L[ID[c]]; sm.add(c)
                    if m[4] < -.06: bg.add(BIG[c])
                    co += m[4] < -.06 or min(m[2], default=1) < 1
            a = [L[ID[c]] for c in first]
            if T is not None and len({m[3] for m in a}) == 1 and min(m[4] for m in a) > T: sm |= set(first); r = (a[0][3], max(m[4] for m in a))
            else:
                use(first); v = [(m[0], m[1]) for m in a]
                if len({t for t, _ in v}) > 1: use(rest); v += [(L[ID[c]][0], L[ID[c]][1]) for c in rest]
                r = settle(v)
            cost[i] += ms["small"] * len(sm) + ms["big"] * len(bg) + ms["corrector"] * co; o.append(r)
        S.append(o)
    V = {c: tally(W, [[t for t, q in o if q > c] for o in S]) for c in CUTS}; v = np.zeros_like(V[-.2])
    for z in (0, 1): c = max(V, key=lambda c: f1(V[c][fold != z], slice(None))); v[fold == z] = V[c][fold == z]
    return v, cost


base, c0 = run("AE", "BF"); B = f1(base, I); print(f"AE/BF (many-ocr-10)  F1 {f1(base, slice(None)):.2f}  nets {np.mean(c0):.0f} ms per page")
for g in [("AE", "BF", T) for T in (-.3, -.2, -.15, -.1, -.06, -.04, -.02)] + [("AE", r, T) for r in ("", "B", "F", "C", "BFC") for T in (None, -.15, -.1, -.06)] + [("AC", "BF", None), ("EC", "AB", None), ("A", "", None)]:
    v, c = run(*g); print(f"{g[0]}/{g[1]:4s} @{g[2]}  F1 {f1(v, slice(None)):.2f} ({f1(v, slice(None)) - f1(base, slice(None)):+.2f}+-{(f1(v, I) - B).std():.2f})  nets {np.mean(c):.0f} ms ({100 * (np.mean(c) / np.mean(c0) - 1):+.0f}%)", flush=True)
print("LIGHTDONE")
