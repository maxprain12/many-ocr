"""H149, after the answer was known: where does j18 - f18 come from? Reads saved texts only, one core, seconds. Decides nothing.
  python tools/run.py jury18_why"""
import json
from pathlib import Path

import numpy as np

from field import MONEY, f1, score
from jury18 import OUT

ROOT = Path(__file__).resolve().parents[2]
Q = json.load(open(ROOT / f"{OUT}pack.json", encoding="utf-8"))
G = dict(cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie", srd=lambda r: r["set"] == "srd", wear2=lambda r: r["set"] == "wear2")
one = lambda w, t: float(f1(score([w], [t])))


def show(n, P, key):
    """pages better, same, worse; the gain without the pages where either side falls by 40 points or more (a receipt read upside down, mostly)"""
    a, b = np.array([one(r["words"], key(r["read"]["f18"])) for r in P]), np.array([one(r["words"], key(r["read"]["j18"])) for r in P]); d = b - a; big = np.abs(d) >= 40
    k = [r for r, x in zip(P, big) if not x]; V = lambda R, m: float(f1(score([r["words"] for r in R], [key(r["read"][m]) for r in R])))
    print(f"{n:10s} pages {len(P)}  better {np.mean(d > 0):.1%} same {np.mean(d == 0):.1%} worse {np.mean(d < 0):.1%}   by 40 or more: up {int((d >= 40).sum())} down {int((d <= -40).sum())}   j18 - f18 all {V(P, 'j18') - V(P, 'f18'):+.2f} without those {V(k, 'j18') - V(k, 'f18'):+.2f}")
    return d


if __name__ == "__main__":
    for n, ok in G.items():
        P = [r for r in Q if ok(r)]
        if n == "sroie60": P = [r | dict(words=[w.upper() for w in r["words"]], read={k: [w.upper() for w in v] for k, v in r["read"].items()}) for r in P]
        d = show(n, P, lambda t: t)
        if n in ("cord800", "srd"):
            for i in np.argsort(d)[:2]: r = P[i]; print("   WORST", round(float(d[i])), "\n     true", " ".join(map(str, r["words"]))[:160], "\n     f18 ", " ".join(r["read"]["f18"])[:160], "\n     j18 ", " ".join(r["read"]["j18"])[:160])
    B = json.load(open(ROOT / "results_cordbig_ref.json", encoding="utf-8")); P = [r for r in Q if G["cord800"](r)]; T = [r["words"] for r in P]; b = np.random.default_rng(0).integers(0, 800, (4000, 800))
    for m in ("f18", "j18"):
        for k in B[0]:
            v, j = score(T, [" ".join(r[k]).split() for r in B]), score(T, [r["read"][m] for r in P]); print(f"CORD 800  {m} - {k}: {f1(j) - f1(v):+.2f}+-{(f1(j, b) - f1(v, b)).std():.2f}   ({f1(v):.2f}; amounts {f1(score(T, [' '.join(r[k]).split() for r in B], MONEY)):.2f})")
    print("WHYDONE")
