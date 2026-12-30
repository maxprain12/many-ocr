"""Package 0.1.0 as first packed against the repaired one (turns, dark pictures, cents): same readings protocol as field.py.   python tools/run.py field_fix"""
import json, sys, csv
from collections import Counter
import numpy as np
from field import MONEY, ROOT, WEAR, f1, files, score, truth
rows = []
for s in ("srd", "es", "wear", "wear2"):
    A, B = (json.loads((ROOT / f"results_field_{s}_ours{t}.json").read_text(encoding="utf-8")) for t in ("_010", "")); W = {f.name: truth(f) for f in files(s)}
    for h in dict.fromkeys(r["how"] for r in A):
        P, Q = ([r for r in R if r["how"] == h] for R in (A, B)); assert [p["file"] for p in P] == [q["file"] for q in Q]; w = [W[r["file"]] for r in P]; i = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
        for n in P[0]["read"]:
            a, b = (score(w, [r["read"][n] for r in R]) for R in (P, Q)); am, bm = (score(w, [r["read"][n] for r in R], MONEY) for R in (P, Q)); rows.append(dict(set=s, photo=h, system=n, f1_before=round(float(f1(a)), 2), f1_after=round(float(f1(b)), 2), amounts_before=round(float(f1(am)), 2), amounts_after=round(float(f1(bm)), 2)))
            print(f"{s:6s}{h:11s}{n}  words {f1(a):.2f} -> {f1(b):.2f} ({f1(b) - f1(a):+.2f}+-{(f1(b, i) - f1(a, i)).std():.2f})  amounts {f1(am):.2f} -> {f1(bm):.2f}", dict(Counter(r["turned"] for r in P)) if n.endswith("12") else "", dict(Counter(r["turned"] for r in Q)) if n.endswith("12") else "")
with open(ROOT / "results/field_fix.csv", "w", newline="\n", encoding="utf-8") as f: w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
