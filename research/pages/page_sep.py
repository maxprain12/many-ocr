"""The page decides its thousands separator: 20.000 or 20,000 is one habit per receipt, not one decision per line. No training. VALIDATION only.
  python tools/run.py page_sep
rule "count": majority of the amounts of the page. "conf": each amount weighs as much as its line is sure. Control: every line on its own; "all comma": the prior alone."""
import json, re
import numpy as np
from data import ROOT

A = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,]\d{3})+(?![\d])")


def settle(lines, conf=None, how="count", need=0.):
    """lines of ONE page -> the same lines with one thousands separator. A tie changes nothing."""
    v = 0.; n = 0
    for i, t in enumerate(lines):
        for m in A.finditer(t):
            s = [c for c in m.group() if c in ".,"]
            if len(set(s)) == 1: n += 1; v += (1 if s[0] == "," else -1) * (1. if how == "count" else float(np.exp(20 * conf[i])))
    if how == "all comma": v, n = 1., 1
    if n == 0 or abs(v) <= need: return lines
    c = "," if v > 0 else "."
    return [A.sub(lambda m: re.sub("[.,]", c, m.group()), t) for t in lines]


if __name__ == "__main__":
    from page_eval import paired, tally
    from pages import pages
    P = pages("val"); R = json.loads((ROOT / "results_page_why.json").read_text()); ref = json.loads((ROOT / "results_page_ref_val.json").read_text(encoding="utf-8"))
    X = {c: ([[t for t, k, _ in o if k > -.2] for o in T], [[k for _, k, _ in o if k > -.2] for o in T]) for c, T in R.items()}
    for n in ("PP-OCRv6 small", "Tesseract 5"): X[n] = (ref[n]["text"], [[0.] * len(o) for o in ref[n]["text"]])
    pages_true = [(k, len({c for w in y["words"] for m in A.finditer(w) for c in m.group() if c in ".,"})) for k, _, y in P]
    print("true pages by number of separators used:", {s: {j: sum(1 for k, n in pages_true if k == s and n == j) for j in range(3)} for s in ("sroie", "cord")})
    F = lambda v: 200 * v[:, 0].sum() / (v[:, 1].sum() + v[:, 2].sum()); base = {}
    for n, (T, K) in X.items():
        b = base[n] = tally(P, T); print(f"\n{n}\n   alone      " + " | ".join(f"{s} {F(b[s]):.2f}" for s in b))
        for how in ("count", "conf", "all comma"):
            a = tally(P, [settle(t, k, how) for t, k in zip(T, K)]); print(f"   {how:10s} " + " | ".join(f"{s} {F(a[s]):.2f}" for s in a), "|", paired(a, b))
