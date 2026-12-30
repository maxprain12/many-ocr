"""The words nobody gets although every letter is right: which sign is it, and does PP-OCRv6 small get it?   python tools/run.py sign_look
800 CORD validation receipts. Pairs (truth, ours) come from the jury of many-ocr-11; PP-OCRv6 small, that never saw our training data, is the outside opinion:
if it is right where all of ours fail, the picture does say it; if it prints the same as ours, the label is the odd one."""
import json, sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
P = json.load(open("results_jury.json", encoding="utf-8")); J = [p["read"]["team+"] for p in json.load(open("results_v26_big.json", encoding="utf-8"))]; Q = [p["PP-OCRv6 small"] for p in json.load(open("results_cordbig_ref.json", encoding="utf-8"))]
C = lambda t: Counter(" ".join(t).split()); strip = lambda w: "".join(c for c in w if c.isalnum()).lower()


def kind(x, y):
    if x.lower() == y.lower(): return "only case"
    a, b = ([c for c in w if not c.isalnum()] for w in (x, y)); a_, b_ = "".join(a), "".join(b)
    if len(a) == len(b) == sum(u != v for u, v in zip(a, b)) or len(a) == len(b): return f"sign changed {a_} -> {b_}"
    return "sign added " + "".join((Counter(b) - Counter(a)).elements()) if len(b) > len(a) else "sign lost " + "".join((Counter(a) - Counter(b)).elements())


K, S, N = Counter(), Counter(), Counter(); pages = {}
for i, (p, j, q) in enumerate(zip(P, J, Q)):
    w = Counter(p["words"]); a, r = C(j), C(q); L, E = list((w - a).elements()), list((a - w).elements())
    for x in L:
        z = [e for e in E if strip(x) and strip(e) == strip(x)]
        if not z: continue
        y = z[0]; E.remove(y); k = kind(x, y); K[k] += 1; pages.setdefault(k, set()).add(i)
        S[k] += r[x] > a[x]; N[k] += r[y] > 0 and not r[x] > a[x]
t = sum(K.values()); print(f"jury misses with every letter right: {t} words; PP-OCRv6 small gets {sum(S.values())}, prints exactly what the jury prints {sum(N.values())}")
for k, v in K.most_common(22): print(f"  {k:34s}{v:4d} in {len(pages[k]):3d} receipts   PP right {S[k]:4d}   PP same as ours {N[k]:4d}")
print("SIGNDONE")
