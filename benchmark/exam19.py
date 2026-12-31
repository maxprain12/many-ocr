"""THE EXAM of many-ocr-19 = many-ocr-18 whose small reader also studied amounts with a decimal comma (comma_train.py, cm_11). Same size, same detector, corrector and bigger reader.
  python tools/run.py exam19 read      pages, spoiled pages and the 206 tickets, with 18 and 19 read side by side by the package -> results_19_exam.json. Refuses to run twice
  python tools/run.py exam19 lines     lines of SROIE, CORD and synthetic -> results_19_lines.json. Shown, does not decide
  python tools/run.py exam19 show      the comparison and the verdict -> results_19_table.json

Written on 31-12 before reading anything, after the owner said yes to the exam. One candidate, chosen on validation (H158): cm_11. The 87 Spanish receipts were never read by the 18 nor by cm_11.
Both arms are the installable package, fast mode, with its own rule for decimals; only read_e.onnx changes. SROIE is scored with whole transcripts (sroie_full.py).
REPLACES the 18 only if ALL of this holds:
  A  in the 87 Spanish receipts, commas printed as dots not more than half of those of the 18, and F1 of amounts better by 2 standard errors (paired bootstrap over receipts)
  B  words not below -0.3 in the clean pages of SROIE, in those of CORD and in the spoiled receipts; F1 of amounts not below -0.5 in SROIE and in the spoiled receipts
If not, it is published as measured and the 18 stays. The limits do not move afterwards.
Shown, not deciding: PP-OCRv6 small (readings stored before), the 119 tickets of other countries, amounts with thousands of CORD, lines.
Times are not measured here: a training is running. The network has the same shape; measured on 31-12 with the machine idle, 125 ms against 126 of the 18 in srd.
Nothing is published and the package is not changed: the owner decides."""
import json, os, re, sys, unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import comma as C

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results_19_exam.json"; K = {"18": None, "19": "models_x/comma_cm_11"}; T = ROOT.parent / "tickets_es"
THOUSANDS = re.compile(r"^\D{0,3}\d{1,3}(?:[.,]\d{3})+$")
J = lambda f: json.load(open(ROOT / f, encoding="utf-8"))


def job(a):
    import cv2; cv2.setNumThreads(1)
    what, lo, how = a; R = {n: C.reader(m) for n, m in K.items()}
    if what == "page":
        import page_exam as e; P = ((lo + i, im) for i, (im, _, _) in enumerate(e.chunk(lo)))
    elif what == "worn":
        from exam16 import spoiled; P = ((i, im) for i, _, im in spoiled(lo, how))
    else:
        from tickets_es import names, picture; P = ((f, picture(f)) for f in names()[lo::16])
    return [dict(what=what, i=i, how=how, read={n: [str(t) for t in C.rule(C.keep(r.read(im)), "now")] for n, r in R.items()}) for i, im in P]


def read():
    from exam16 import KINDS
    assert not OUT.exists(), "the exam was already read: once per version"
    Q = [("page", i, "") for i in range(0, 461, 12)] + [("worn", i, h) for h in KINDS for i in range(0, 200, 20)] + [("tick", i, "") for i in range(16)]
    with Pool(4) as p:
        R = []
        for n, v in enumerate(p.imap(job, Q)): R += v; print(n + 1, "of", len(Q), flush=True)
    n = {k: sum(r["what"] == k for r in R) for k in ("page", "worn", "tick")}; assert n == dict(page=461, worn=800, tick=206), n
    json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False); print("READDONE")


def lines():
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import team
    from bench_real import prep
    from q8_exam import row
    from real import load
    team.SETS["far19"] = ("cm_11",) + team.SETS["far18"][1:]; team.ALONE["long19"] = "far19"; os.environ["OCR_QUANT"] = "q8"; Q = team.make(["long18", "long19"]); R = {"18": Q["long18"], "19": Q["long19"]}; o = {}
    X, L, S = load("real_test"); L = [str(t) for t in L]; S = np.array([str(s) for s in S]); z = np.load(ROOT / "ref_test.npz"); A = z["X"]
    D = {s: ([prep(X[i]) for i in np.flatnonzero(S == s)], [L[i] for i in np.flatnonzero(S == s)], str.upper if s == "sroie" else str) for s in ("sroie", "cord")} | {"synthetic": ([A[i][None, None, :, :w].copy() for i, w in enumerate(z["W"])], [str(t) for t in z["T"]], str)}
    for s, (x, t, u) in D.items():
        g = {n: [r(v) for v in x] for n, r in R.items()}; a, b = (np.array([u(q.strip()) == u(w) for q, w in zip(g[n], t)], float) for n in ("19", "18")); d = 100 * (a - b)
        o[s] = {n: {k: v for k, v in row(g[n], t, [0], u).items() if k != "ms_mean"} for n in g} | dict(diff=[float(d.mean()), float(d.std() / len(d) ** .5)], out=g["19"]); print(s, {k: v for k, v in o[s].items() if k != "out"}, flush=True)
    json.dump(o, open(ROOT / "results_19_lines.json", "w", encoding="utf-8"), ensure_ascii=False); print("LINESDONE")


def show():
    import page_exam as e
    from field import MONEY, f1, score
    from sroie_full import full
    from sroie_rescore import keys
    from tickets_es import names
    R = J("results_19_exam.json"); up = lambda w: [x.upper() for x in w]; F = full()["test"]; Kk = keys("test"); skip = set(J("results/sroie_test_in_train.json")); O = J("results_18_exam.json"); ref = J("results_page_exam_ref.json"); wref = {(r["i"], r["how"]): r["read"] for r in J("results_16_worn_ref.json")}
    W = json.loads((T / "truth.json").read_text(encoding="utf-8")); tref = json.loads((T / "read_rivals.json").read_text(encoding="utf-8")); small = "PP-OCRv6 small"; S = {}

    def true(i): return up(" ".join(F[Kk[i]["key"]]).split()) if i < 361 else O[i]["words"]

    def add(g, r, w, s):
        u = up if r["what"] != "tick" and r["i"] < 361 else (lambda x: x); S.setdefault(g, []).append((r["i"], w, {n: u(C.flat(t)) for n, t in (r["read"] | {small: s}).items()}))
    for r in R:
        i = r["i"]
        if r["what"] == "page":
            if i not in skip: add(e.kind(i), r, true(i), ref[i][small])
        elif r["what"] == "worn": add("worn", r, true(i), wref[i, r["how"]][small]); add("worn " + r["how"], r, true(i), wref[i, r["how"]][small])
        else: add("spain" if C.spanish(W[i]["country"]) else "rest", r, C.flat(W[i]["lines"]), tref[i][small])
    assert (len(S["sroie"]), len(S["cord"]), len(S["worn"]), len(S["spain"]), len(S["rest"])) == (353, 100, 800, 87, 119), {k: len(v) for k, v in S.items()}
    out = {}
    for g, P in S.items():
        at = {}; k = np.array([at.setdefault(p[0], len(at)) for p in P]); b = np.random.default_rng(0).integers(0, len(at), (4000, len(at))); t = out[g] = {"receipts": len(at)}
        for lab, only in (("words", None), ("amounts", MONEY), ("thousands", THOUSANDS)):
            V = {}
            for n in ("18", "19", small): v = np.zeros((len(at), 3)); np.add.at(v, k, score([p[1] for p in P], [p[2][n] for p in P], only)); V[n] = v
            if V["18"][:, 1].sum() < 50: continue
            d = lambda x, y: [float(f1(V[x]) - f1(V[y])), float(np.nanstd(f1(V[x], b) - f1(V[y], b)))]
            t[lab] = {n: float(f1(v)) for n, v in V.items()} | {"n": int(V["18"][:, 1].sum()), "19 - 18": d("19", "18"), "19 - small": d("19", small), "18 - small": d("18", small)}
            q = t[lab]; print(f"{g:16s}{len(at):4d} {lab:10s} n {q['n']:6d}  18 {q['18']:.2f}  19 {q['19']:.2f}  small {q[small]:.2f}   19 - 18 {q['19 - 18'][0]:+.2f}+-{q['19 - 18'][1]:.2f}   19 - small {q['19 - small'][0]:+.2f}+-{q['19 - small'][1]:.2f}   18 - small {q['18 - small'][0]:+.2f}+-{q['18 - small'][1]:.2f}")
        if g in ("spain", "rest"):
            for n in ("18", "19", small): s = np.array([C.swaps(p[1], p[2][n]) for p in P]); t.setdefault("swaps", {})[n] = dict(comma_as_dot=int(s[:, 0].sum()), dot_as_comma=int(s[:, 1].sum()), commas=int(s[:, 2].sum()), receipts=int((s[:, 0] > 0).sum())); print("  ", g, n, t["swaps"][n])
    s, m = out["spain"]["swaps"], out["spain"]["amounts"]["19 - 18"]
    A = dict(half=s["19"]["comma_as_dot"] <= s["18"]["comma_as_dot"] / 2, amounts=m[0] > 0 and m[0] >= 2 * m[1]); B = {f"{g} {l}": out[g][l]["19 - 18"][0] >= z for g, l, z in (("sroie", "words", -.3), ("cord", "words", -.3), ("worn", "words", -.3), ("sroie", "amounts", -.5), ("worn", "amounts", -.5))}
    v = "REPLACES" if all(A.values()) and all(B.values()) else "STAYS 18"; json.dump(dict(verdict=v, A=A, B=B, sets=out), open(ROOT / "results_19_table.json", "w"), indent=1, default=bool); print(A, B); print("VERDICT", v); print("SHOWDONE")


if __name__ == "__main__": dict(read=read, lines=lines, show=show)[sys.argv[1]]()
