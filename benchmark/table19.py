"""Rows of many-ocr-19 for the published tables, from the readings of exam19.py. Reads no picture.   python tools/run.py table19
results/lines.csv and results/pages.csv get its row (milliseconds: those of the 18, same shape of network; in 193 photographs 125 ms against 126); results/tickets_es.csv is new."""
import csv, json

import numpy as np

import comma as C
from exam19 import J, ROOT, T
from field import MONEY, f1, score
from sroie_full import full
from sroie_rescore import keys

NEW = "many-ocr-19"; R = ROOT / "results"; rd = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))


def wr(f, rows):
    with open(f, "w", newline="\n", encoding="utf-8") as h: w = csv.DictWriter(h, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)


def put(f, mine):
    rows = [r for r in rd(f) if r["system"] != NEW]
    for m in mine: i = next(i for i, r in enumerate(rows) if r["system"] == "many-ocr-18" and r["set"] == m["set"]); rows.insert(i, rows[i] | m | {"system": NEW})
    wr(f, rows)


def prf(v): h, t, p = v.sum(0); return dict(recall=round(100 * h / t, 2), precision=round(100 * h / p, 2), f1=round(200 * h / (t + p), 2))


L = J("results_19_lines.json"); put(R / "lines.csv", [dict(set=s, line_acc=round(L[s]["19"]["line_acc"], 2), cer=round(L[s]["19"]["cer"], 2)) for s in ("sroie", "cord", "synthetic")])
E = J("results_19_exam.json"); K = keys("test"); F = full()["test"]; skip = set(J("results/sroie_test_in_train.json")); O = J("results_18_exam.json"); up = lambda w: [x.upper() for x in w]; mine = []
for s, ok in (("sroie", lambda i: i < 361 and i not in skip), ("cord", lambda i: i >= 361)):
    P = [r for r in E if r["what"] == "page" and ok(r["i"])]; u = up if s == "sroie" else list
    mine.append(dict(set=s) | prf(score([u(" ".join(F[K[r["i"]]["key"]]).split()) if s == "sroie" else O[r["i"]]["words"] for r in P], [u(C.flat(r["read"]["19"])) for r in P])))
put(R / "pages.csv", mine); print(mine)
W = json.loads((T / "truth.json").read_text(encoding="utf-8")); B = json.loads((T / "read_rivals.json").read_text(encoding="utf-8")); N = {"many-ocr-19": "19", "many-ocr-18": "18"}; rows = []
for where in ("Spain", "other countries"):
    P = [r for r in E if r["what"] == "tick" and C.spanish(W[r["i"]]["country"]) == (where == "Spain")]; t = [C.flat(W[r["i"]]["lines"]) for r in P]; b = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
    V = {n: [C.flat(r["read"][k]) for r in P] for n, k in N.items()} | {n: [C.flat(B[r["i"]][n]) for r in P] for n in B[P[0]["i"]]}
    S = {n: [score(t, v, o) for o in (None, MONEY)] for n, v in V.items()}
    for n, v in V.items():
        w = np.array([C.swaps(a, c) for a, c in zip(t, v)]).sum(0); d = [f1(S[NEW][j], b) - f1(S[n][j], b) for j in (0, 1)]
        rows.append(dict(where=where, receipts=len(P), system=n, words_f1=round(float(f1(S[n][0])), 2), amounts_f1=round(float(f1(S[n][1])), 2), comma_as_dot=int(w[0]), dot_as_comma=int(w[1]), commas=int(w[2]), words_19_minus_it=f"{f1(S[NEW][0]) - f1(S[n][0]):+.2f}+-{d[0].std():.2f}", amounts_19_minus_it=f"{f1(S[NEW][1]) - f1(S[n][1]):+.2f}+-{d[1].std():.2f}"))
wr(R / "tickets_es.csv", rows); [print(r) for r in rows]; print("TABLEDONE")
