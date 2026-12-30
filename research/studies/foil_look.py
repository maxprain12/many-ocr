"""Commas read as dots, and the other way round, on the 800 CORD validation receipts; and the F1 that decides H52.
  python tools/run.py foil_look signs RESULTS.json [NAME...]      words with every letter right whose separators were swapped, per reader
  python tools/run.py foil_look decide RESULTS.json               train3.py --foil: sc_* (wrong separator), sd_* (control: wrong digit), wj_* (no such term), 3 seeds each"""
import json, sys
from collections import Counter

import numpy as np

from cordbig import ROOT, load

C = lambda T: Counter(" ".join(T).split()); strip = lambda w: "".join(c for c in w if c.isalnum()).lower(); seps = lambda w: "".join(c for c in w if c in ".,")


def swapped(P, n):
    """[comma -> dot, dot -> comma] per receipt, among the words missed with every letter and every other sign right."""
    o = np.zeros((len(P), 2)); cut = float(n.split(",")[5]) if n.count(",") > 4 else None
    for i, p in enumerate(P):
        T = [t for t, q, _ in p["read"][n] if q > cut] if cut is not None else p["read"][n]; w, a = Counter(p["words"]), C(T); E = list((a - w).elements())
        for x in (w - a).elements():
            y = next((e for e in E if strip(x) and strip(e) == strip(x) and e.replace(",", ".") == x.replace(",", ".")), None)
            if y is not None: E.remove(y); o[i, 0 if "," in [u for u, v in zip(seps(x), seps(y)) if u != v] else 1] += 1
    return o


if __name__ == "__main__":
    how, f = sys.argv[1:3]; P = json.loads((ROOT / f).read_text(encoding="utf-8")); names = list(P[0]["read"]); pick = lambda q: next(n for n in names if n.startswith(q)); D = {}
    for n in [pick(q) for q in sys.argv[3:]] or names: D[n] = swapped(P, n); print(f"{n:44s} comma read as dot {D[n][:, 0].sum():4.0f}   dot read as comma {D[n][:, 1].sum():4.0f}")
    if how == "decide":
        R, W = load(f); n = len(W); b = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n)[None]; f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1))
        G = {p: [pick(f"det2,{p}_{s},pb_b,") for s in ("b10", "b11", "b13")] for p in ("sc", "sd", "wj")}; m = lambda p, i: np.mean([f1(R[c], i) for c in G[p]], 0); s = lambda p: np.mean([D[c] for c in G[p]], 0)
        for t, x, y in (("DECIDES  wrong separator - wrong digit", "sc", "sd"), ("ADOPT    wrong separator - nothing", "sc", "wj"), ("wrong digit - nothing", "sd", "wj")):
            d = s(x) - s(y); e = d.sum(1); print(f"{t:42s} F1 {m(x, al)[0] - m(y, al)[0]:+.3f}+-{(m(x, b) - m(y, b)).std():.3f}   commas as dots {d[:, 0].sum():+.1f}   dots as commas {d[:, 1].sum():+.1f}   both {e.sum():+.1f}+-{e[b].sum(1).std():.1f}   seeds {' '.join('%+.2f' % (f1(R[u], al)[0] - f1(R[v], al)[0]) for u, v in zip(G[x], G[y]))}")
    print("FOILLOOKDONE")
