"""Where do readers trained on CORU put spaces wrong?   python tools/run.py space_look NAME[:arch] ...      CORD validation lines, letters right, spaces wrong."""
import sys
from collections import Counter

names = sys.argv[1:]; sys.argv = ["research/readers/joint_eval.py"]
import numpy as np
from joint_eval import RT, RX, read, src
from data import CHARS, D, ROOT
from model import load_reader


def kinds(p, t):
    """-> list of (missing|extra, class of the letter before, class after)"""
    c = lambda x: "9" if x.isdigit() else "a" if x.isalpha() else x
    def cut(s):
        o, k = "", set()
        for x in s:
            if x == " ": k.add(len(o))
            else: o += x
        return o, k
    a, i = cut(p); b, j = cut(t)
    return [(w, c(a[k - 1]), c(a[k])) for w, q in (("missing", j - i), ("extra", i - j)) for k in q if 0 < k < len(a)]


for full in names:
    n, _, arch = full.partition(":"); out = read(load_reader(ROOT / f"ckpt/{n}.pt", arch or "small").cuda(), None, "", RX, 0, False)[0]
    k = [(p, t) for p, t, s in zip(out, RT, src) if s == "cord"]; bad = [(p, t) for p, t in k if p != t and p.replace(" ", "") == t.replace(" ", "")]
    q = [x for p, t in bad for x in kinds(p, t)]
    print(f"{n}: exact {100 * np.mean([p == t for p, t in k]):.2f}  without spaces {100 * np.mean([p.replace(' ', '') == t.replace(' ', '') for p, t in k]):.2f}  only spaces {len(bad)}")
    print("  ", Counter(x[0] for x in q), Counter(q).most_common(12)); print("  ", bad[:14])

z = np.load(D / "coru.npz"); T = ["".join(CHARS[c - 1] for c in y[:l]) for y, l in zip(z["Y"], z["L"])]
print("CORU labels", len(T), "with a space", sum(" " in t for t in T), "longest without space", sorted((t for t in T if " " not in t), key=len)[-12:])
c = Counter(("9" if a.isdigit() else "a" if a.isalpha() else a) + (" " if s else "") + ("9" if b.isdigit() else "a" if b.isalpha() else b)
            for t in T for a, s, b in [(t[i], t[i + 1] == " ", t[i + 2] if t[i + 1] == " " else t[i + 1]) for i in range(len(t) - 2) if t[i] != " "] if s or not (a + b).isalnum())
print(c.most_common(40)); print([T[i] for i in np.random.default_rng(1).permutation(len(T))[:50]])
