"""H146: the published tables again, with whole SROIE transcripts. Readings are the stored ones.  python tools/run.py whole_tables
results/lines.csv and results/pages.csv change only in their SROIE rows; the old ones stay as results/*_cut_key.csv. many-ocr-16 kept no line readings: its line row is removed."""
import csv, json, shutil
from pathlib import Path

import numpy as np

import collect
from cordbig import tally
from data import D
from rapidfuzz.distance import Levenshtein
from sroie_full import full
from sroie_rescore import J, U, keys
from team import f1
from whole import raw

R = Path(__file__).resolve().parents[1] / "results"
rd = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))


def wr(f, rows):
    with open(f, "w", newline="\n", encoding="utf-8") as h: w = csv.DictWriter(h, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)


def lines():
    shutil.copy(R / "lines.csv", R / "lines_cut_key.csv")                       # collect.py has just written it, on import
    _, S = raw("real_test"); T = json.load(open(D / "real_test_whole.json", encoding="utf-8")); I = np.flatnonzero(S == "sroie"); out = {}
    for k, r in J("results_real_ref.json").items(): out[k] = r["out"]
    for k, r in J("results_real_test.json").items():
        if "out" in r: out[collect.OURS.get(k, "many-ocr " + k)] = r["out"]
    out["OCRia-nano-1.5 latin"] = J("results_ocria.json")["real"]["out"]; new = []
    for r in rd(R / "lines_cut_key.csv"):
        if r["set"] == "sroie":
            if r["system"] not in out: print("removed, no readings:", r["system"]); continue
            e = np.array([Levenshtein.distance(out[r["system"]][i].strip().upper(), T[i].upper()) for i in I]); r = dict(r, line_acc=round(100 * float((e == 0).mean()), 2), cer=round(100 * float(e.sum()) / sum(len(T[i]) for i in I), 2)); print("lines", r["system"], r["line_acc"], r["cer"])
        new.append(r)
    wr(R / "lines.csv", new)


def pages():
    if not (R / "pages_cut_key.csv").exists(): shutil.copy(R / "pages.csv", R / "pages_cut_key.csv")
    K = keys("test"); F = full()["test"]; skip = set(J("results/sroie_test_in_train.json")); I = [i for i in range(len(K)) if i not in skip]; W = [U(" ".join(F[K[i]["key"]]).split()) for i in I]; Wc = [U(" ".join(K[i]["words"]).split()) for i in I]
    src = {"many-ocr-18": ("results_18_exam.json", "long18"), "many-ocr-17": ("results_17_exam.json", "far17"), "many-ocr-16": ("results_16_exam.json", "shk+"), "many-ocr-15": ("results_14_exam.json", "eteam+$"), "many-ocr-14": ("results_14_exam.json", "esolo"), "many-ocr-13": ("results_13_exam.json", "wsolo"), "many-ocr-12": ("results_q8_exam.json", "solo"),
           "many-ocr-11": ("results_team11_exam.json", "team+"), "many-ocr-10": ("results_team_exam.json", "team"), "many-ocr-09": ("results_team_exam.json", "solo"), "many-ocr-08": ("results_page_exam.json", "det2,v8_long,v6_big,rd_diffline_s0,-0.08,-0.2")}; new = []
    for r in rd(R / "pages_cut_key.csv"):
        if r["set"] == "sroie":
            n = r["system"]; Q = J(src[n][0]) if n in src else J("results_page_exam_ref.json"); g = (lambda i: Q[i]["read"][src[n][1]]) if n in src else (lambda i: Q[i][n]); V = [U(w for t in g(i) if isinstance(t, str) or t[1] > -.2 for w in (t if isinstance(t, str) else t[0]).split()) for i in I]
            old = f1(tally(Wc, V), slice(None)); assert abs(old - float(r["f1"])) < .12, (n, old, r["f1"])      # the same readings that were published
            h, t, p = tally(W, V).sum(0); r = dict(r, recall=round(100 * h / t, 2), precision=round(100 * h / p, 2), f1=round(200 * h / (t + p), 2)); print("pages", n, f"{old:.2f} -> {r['f1']}")
        new.append(r)
    wr(R / "pages.csv", new)


def worn():
    """the exam receipts spoiled four ways (exam16.py): the first 100 pages are SROIE"""
    A, B = J("results_16_worn.json"), J("results_16_worn_ref.json"); K = keys("test"); F = full()["test"]; P = [dict(p, read=p["read"] | q["read"]) for p, q in zip(A, B, strict=True)]; ids = sorted({p["i"] for p in P}); at = {i: n for n, i in enumerate(ids)}
    def score(sel, n, whole):
        o = np.zeros((len(ids), 3))
        for p in P:
            if sel(p):
                s = p["i"] < len(K); u = U if s else list; w = " ".join(F[K[p["i"]]["key"]]).split() if s and whole else p["words"]; o[at[p["i"]]] += tally([u(w)], [u(x for t in p["read"][n] for x in (t if isinstance(t, str) else t[0]).split())])[0]
        return o[o.sum(1) > 0]
    for g, sel in (("sroie", lambda p: p["i"] < len(K)), ("both", lambda p: True)):
        for whole in (False, True):
            V = {n: score(sel, n, whole) for n in P[0]["read"]}; m = len(V["shk+"]); b = np.random.default_rng(0).integers(0, m, (4000, m)); a = V["shk+"]
            print("worn", g, "whole key" if whole else "cut key", {n: round(float(f1(v, slice(None))), 2) for n, v in V.items()}, "| 16 - PP-OCRv6 small %+.2f+-%.2f" % (f1(a, slice(None)) - f1(V["PP-OCRv6 small"], slice(None)), (f1(a, b) - f1(V["PP-OCRv6 small"], b)).std()))


if __name__ == "__main__": lines(); pages(); worn(); print("TABLESDONE")
