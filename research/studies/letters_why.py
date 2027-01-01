"""Looked at AFTER the verdict of v65 (letters.py); decides nothing. Which pounds are printed where the label has none, what many-ocr-19 writes in the place of a pound, and where the worn pages lose."""
import difflib, json, sys
from collections import Counter
from pathlib import Path

from letters import ARMS, MORE, OUT, POUND, TWIN, plain, pounds

R = Path(__file__).resolve().parents[2]; J = lambda n: json.loads((R / n).read_text(encoding="utf-8"))
W = J(f"{OUT}_wild.json"); M = J(f"{OUT}_more.json"); P = J(f"{OUT}_pack.json")
print("keys", list(W[0]), "|", list(P[0]))
for a in ARMS[1:]:
    if a[:2] != "al": continue
    print("\nFALSE POUNDS", a)
    for x in W:
        if pounds(x["words"]): continue
        for t, row, *_ in x["read"][a]:
            if pounds([t]): print("  picture", x["i"], "|", t, "| now:", [u for u, r, *_ in x["read"]["now"] if r == row][:6], "| label:", [w for w in map(str, x["words"]) if any(c.isdigit() for c in w)][:14], "| other signs", {c for w in x["words"] for c in str(w) if ord(c) > 127})
print("\nWHAT THE 19 WRITES FOR A POUND")
C = Counter()
for x in W + M:
    got = [w for t, *_ in x["read"]["now"] for w in t.split()]
    for w in pounds(x["words"]):
        n = w.replace("£", ""); k = [g for g in got if n in g]; C[k[0].replace(n, "#") if k else "not found"] += 1
print(C.most_common(25))
print("\nNEW LETTERS PRINTED IN THE FIVE SETS AND SPAIN, whole count by letter (none of them is in those labels but for £)")
for a in ("al_11", "al_12"):
    for g in sorted({x.get("set", x.get("g", "?")) for x in P}):
        c = Counter(q for x in P if x.get("set", x.get("g", "?")) == g for v in [x["read"][a] if "read" in x else x.get(a, [])] for l in v for q in str(l[0]) if q in TWIN); print(a, g, c.most_common(12))
    print(a, "wild", Counter(q for x in W for l in x["read"][a] for q in l[0] if q in TWIN).most_common(14))
