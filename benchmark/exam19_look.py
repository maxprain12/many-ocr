"""Looked at AFTER the verdict of exam19.py, decides nothing: where 19 prints a comma for a dot in the tickets of other countries (27 -> 56), and what is left in Spain."""
import json
import comma as C
from tickets_es import T
R = [r for r in C.J("results_19_exam.json") if r["what"] == "tick"]; W = json.loads((T / "truth.json").read_text(encoding="utf-8")); S = json.loads((T / "read_rivals.json").read_text(encoding="utf-8"))
for r in R:
    w = C.flat(W[r["i"]]["lines"]); a, b, c = (C.swaps(w, C.flat(t)) for t in (r["read"]["18"], r["read"]["19"], S[r["i"]]["PP-OCRv6 small"]))
    if a[1] != b[1] or b[1] > 2 or (b[0] and C.spanish(W[r["i"]]["country"])): print(r["i"][:28], W[r["i"]]["country"], "| true amounts", len(C.money(w)), "commas", a[2], "| dot as comma: 18", a[1], "19", b[1], "small", c[1], "| comma as dot: 18", a[0], "19", b[0], "small", c[0])
