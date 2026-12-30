"""H137, after the result: why the two-looks reader finds 5 points less while its triples hardly move. Spaces written by each reader, WildReceipt validation, own boxes.  python tools/run.py twin_why FILE A B"""
import json, sys
from pathlib import Path
R = json.load(open(Path(__file__).resolve().parents[2] / sys.argv[1], encoding="utf-8")); N = sys.argv[2:]
T = {n: [v[0] if v else "" for r in R for v in r["read"][n]] for n in N}
for n in N:
    t = T[n]; print(f"{n:10s} lines {len(t)} letters {sum(len(x.replace(' ', '')) for x in t)} spaces {sum(x.count(' ') for x in t)} empty {sum(not x for x in t)}")
a, b = (T[n] for n in N[:2]); q = lambda x: x.replace(" ", "")
same = [(x, y) for x, y in zip(a, b) if q(x) == q(y)]
print("same letters", len(same), "of", len(a), "| only spaces differ", sum(x != y for x, y in same), "| second has fewer", sum(y.count(" ") < x.count(" ") for x, y in same), "more", sum(y.count(" ") > x.count(" ") for x, y in same))
for x, y in [p for p in same if p[0] != p[1]][:12]: print(repr(x), "|", repr(y))
# by length of what the first reader wrote
print("letters of A | lines | B empty | B shorter | B longer | same")
for lo, hi in ((1, 2), (3, 4), (5, 7), (8, 12), (13, 20), (21, 99)):
    P = [(q(x), q(y)) for x, y in zip(a, b) if lo <= len(q(x)) <= hi]; m = len(P)
    print(f"{lo}-{hi}", m, *(f"{100 * sum(f(x, y) for x, y in P) / m:.1f}%" for f in (lambda x, y: not y, lambda x, y: 0 < len(y) < len(x), lambda x, y: len(y) > len(x), lambda x, y: x == y)))
E = [x for x, y in zip(a, b) if x and not y]; print("A only:", len(E), "B only:", sum(bool(y) and not x for x, y in zip(a, b))); import random; random.seed(0); print(random.sample(E, 30))
# how much of the 5 points is in lines B left empty: give B the text of A only there
from realshake import found, printed, score, trip
import numpy as np
i = np.arange(len(R)); fill = lambda r, n, o: [u if u and u[0] else v for u, v in zip(r["read"][n], r["read"][o])]
for k, f in ((N[0], lambda r: printed(r, r["read"][N[0]])), (N[1], lambda r: printed(r, r["read"][N[1]])), ("B, empty filled by A", lambda r: printed(r, fill(r, N[1], N[0]))),
             ("B, no confidence cut", lambda r: printed(r, r["read"][N[1]], -99)), ("A, no confidence cut", lambda r: printed(r, r["read"][N[0]], -99))):
    v = score(R, f); print(f"{k:24s} found {found(v, i):.2f} triples {trip(v, i):.2f}")
for n in N[:2]: c = np.array([v[1] for r in R for v in r["read"][n] if v and v[0]]); print(n, "written lines under the confidence cut", int((c <= -.2).sum()), "of", len(c), "median", np.median(c))
