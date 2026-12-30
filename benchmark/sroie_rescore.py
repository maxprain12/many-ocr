"""H146: the stored readings of SROIE scored again with whole transcripts (sroie_full.py). Nothing is read again and nothing is chosen: only the answer key changes, the same for every system.
  python tools/run.py sroie_rescore pages | lines | val        exam pages, exam lines, and the 60 validation pages of queues v49 to v53"""
import json, sys
from pathlib import Path

import numpy as np

from cordbig import tally
from sroie_full import full
from team import f1

ROOT = Path(__file__).resolve().parents[1]; J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8")); U = lambda w: [x.upper() for x in w]


def keys(side):
    import pyarrow.parquet as pq
    return pq.ParquetFile(ROOT / f"data/real/sroie/{side}.parquet").read(columns=["key", "words"]).to_pylist()


def table(old, new, V, base):
    n = len(old); al = np.arange(n); b = np.random.default_rng(0).integers(0, n, (4000, n)); S = {k: (tally(old, v), tally(new, v)) for k, v in V.items()}; B = S[base]
    print(f"pages {n}; words in the key {sum(map(len, old))} -> {sum(map(len, new))}; difference with {base}")
    for k, (o, w) in sorted(S.items(), key=lambda x: -f1(x[1][1], al)):
        d = lambda i, s: f"{f1(s[i], al) - f1(B[i], al):+.2f}+-{(f1(s[i], b) - f1(B[i], b)).std():.2f}"
        print(f"{k:16s} cut key {f1(o, al):.2f} ({d(0, (o, w))})   whole key {f1(w, al):.2f} ({d(1, (o, w))})")


def pages():
    K = keys("test"); F = full()["test"]; skip = set(J("results/sroie_test_in_train.json")); I = [i for i in range(len(K)) if i not in skip]; V = {}
    names = {"results_team_exam.json": dict(team="many-ocr-10", solo="many-ocr-09"), "results_team11_exam.json": {"team+": "many-ocr-11"}, "results_q8_exam.json": dict(solo="many-ocr-12"), "results_16_exam.json": {"shk+": "many-ocr-16"}, "results_17_exam.json": dict(far17="many-ocr-17"), "results_18_exam.json": dict(long18="many-ocr-18")}
    for f, m in names.items():
        R = J(f)
        for i in I: assert R[i]["set"] == "sroie" and R[i]["words"] == " ".join(K[i]["words"]).split(), (f, i)
        for k, n in m.items(): V[n] = [U(w for t in R[i]["read"][k] for w in t.split()) for i in I]
    R = J("results_page_exam_ref.json")
    for n in R[0]: V[n] = [U(w for t in R[i][n] for w in t.split()) for i in I]
    table([U(" ".join(K[i]["words"]).split()) for i in I], [U(" ".join(F[K[i]["key"]]).split()) for i in I], V, "PP-OCRv6 small")


def lines():
    import random
    from data import clean
    from real import rows, crop
    from whole import raw
    import io
    from PIL import Image
    F = full()["test"]; k = []
    for i, r in enumerate(rows("sroie/test.parquet")):
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
        for t, b, w in zip(r["words"], r["bboxes"], F[r["key"]]):
            if crop(im, *map(int, b)) is not None and t.strip() and clean(t) == t.strip(): k.append((t.strip(), w))
    k = random.Random(11).sample(k, 3000); T, S = raw("real_test"); n = int((S == "sroie").sum()); assert [a for a, _ in k] == [t.strip() for t in T[:n]] and (S[:n] == "sroie").all()
    cut = np.array([a.upper() for a, _ in k]); who = np.array([w.upper() for _, w in k]); R = J("results_real_test.json") | J("results_real_ref.json"); q = J("results_ocria.json")["real"]; R["OCRia-nano-1.5"] = q if isinstance(q, dict) else dict(out=q); print("lines", n, "with a longer transcript", (cut != who).sum()); O = []
    for s, r in R.items():
        if not isinstance(r, dict) or "out" not in r: print("no readings kept:", s); continue
        o = np.array([x.strip().upper() for x in r["out"][:n]]); O.append((100 * (o == who).mean(), s, 100 * (o == cut).mean(), 100 * (o == who)[cut != who].mean(), 100 * (o == cut)[cut != who].mean()))
    for w, s, c, a, b in sorted(O, reverse=True): print(f"{s:34s} cut key {c:.2f}  whole key {w:.2f}  | lines that were cut: reads all {a:.1f}, stops at the comma {b:.1f}")


def val():
    K = keys("train")[-60:]; F = full()["train"]; V = {}
    for f in sys.argv[2:]:
        R = [r for r in J(f) if r["how"] == "sroie"]
        for r, q in zip(R, K, strict=True): assert r["words"] == " ".join(q["words"]).split()
        for n in R[0]["read"]:
            if n.endswith("|fast"): V[n[:-5]] = [U(w for t in r["read"][n] for w in t.split()) for r in R]
    table([U(" ".join(q["words"]).split()) for q in K], [U(" ".join(F[q["key"]]).split()) for q in K], V, "lo_10")


if __name__ == "__main__": {"pages": pages, "lines": lines, "val": val}[sys.argv[1]](); print("RESCOREDONE")
