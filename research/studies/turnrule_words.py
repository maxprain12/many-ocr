"""After turnrule.py confirm (H153): what the vote rule is worth in words, and why WildReceipt does not move. Explains, does not decide.
Readings of turned.py are used again: a page the new rule leaves alone has its reading there ("off"), one it turns like today too ("on")."""
import json
import numpy as np
import turnrule as T
from blend import by_receipt
from field import f1, score

R = json.load(open(T.OUT, encoding="utf-8")); new, old = T.RULES["vote 0.6"], T.RULES["today"]
print("WildReceipt pages where some rule fails as it comes in, or the labels say it is not upright: page, true words found from the four sides, turns today / new by model")
for r in R:
    if r["set"] != "wild": continue
    up = T.upright(r); a, b = ([f(r["arms"][n])[0] for n in T.ARMS] for f in (old, new))
    if up or any(a) or any(b): print(" ", r["receipt"], "truth", up, [s["hits"] for s in r["arms"]["ws_10"]], "boxes", [s["boxes"] for s in r["arms"]["ws_10"]], a, b)
Q = json.load(open("results_turned.json", encoding="utf-8")); P = [r for r in R if r["set"] != "wild"]; assert len(P) == len(Q)
S = {}; other = same = 0
for q in Q: S.setdefault((q["set"], q["lo"], q["how"] if q["set"] == "wear2" else ""), []).append(q)
Q = [q for v in S.values() for q in v]; assert all(p["set"] == q["set"] for p, q in zip(P, Q))
W = []
for p, q in zip(P, Q):
    t = {}
    for n in T.ARMS:
        a, k = old(p["arms"][n])[0], new(p["arms"][n])[0]; same += a * 90 == q["arms"][n]["turned"]; bad = k not in (0, a); other += bad
        t[n] = (q["arms"][n]["on"], q["arms"][n]["on" if k == a else "off"])
    W.append(dict(set=q["set"], how=q["how"], file=q["file"], half=p["half"], words=q["words"], t=t))
print(f"\ntoday's rule repeated from the four sides = the real package in {same} of {4 * len(P)}; turned some third way (counted as not turned): {other}")
for g, ok in dict(cord800=lambda r: r["how"] == "cord800", srd=lambda r: r["set"] == "srd", wear2=lambda r: r["set"] == "wear2", sroie60=lambda r: r["how"] == "sroie").items():
    for h in ("all", "confirm"):
        V = [r for r in W if ok(r) and h in ("all", r["half"])]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); w = [u(r["words"]) for r in V]; o = []
        for n in T.ARMS:
            a, b = (by_receipt(V, score(w, [u(r["t"][n][k]) for r in V])) for k in (0, 1)); B = np.random.default_rng(0).integers(0, len(a), (4000, len(a))); o.append(f"{n} {f1(a):.2f} -> {f1(b):.2f} ({f1(b) - f1(a):+.2f}+-{(f1(b, B) - f1(a, B)).std():.2f})")
        print(f"{g:8s} {h:8s} {len(V):4d}  " + "   ".join(o))
print("WORDSDONE")
