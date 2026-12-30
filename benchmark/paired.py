"""Paired comparison on VALIDATION: the same lines read by two groups of models (seeds averaged per line).
python tools/run.py paired A1,A2 B1[:arch],B2 [--show N]     Prints B - A with the standard error of the per-line difference, then the kinds of
mistake on CORD. Far more sensitive than comparing two separate accuracies, because both groups see the same lines."""
import re, sys
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
import torch

import sys as _s
_argv, _s.argv = _s.argv, ["research/readers/joint_eval.py"]             # importing joint_eval builds the validation sets and evaluates nothing
from joint_eval import RT, RX, ST, SX, read, src
from data import ROOT
from model import load_reader
_s.argv = _argv


def outs(names):
    r = []
    for n in names:
        n, _, arch = n.partition(":"); net = load_reader(ROOT / f"ckpt/{n}.pt", arch or "small").cuda()
        r.append((read(net, None, "", SX, 0, False)[0], read(net, None, "", RX, 0, False)[0]))
    return r


def ok(o):
    s = np.array([a == b for a, b in zip(o[0], ST)], float); src_ = np.array(src)
    r = np.array([(a.upper() == b.upper()) if c == "sroie" else a == b for a, b, c in zip(o[1], RT, src)], float)
    return {"synthetic": s, "sroie": r[src_ == "sroie"], "cord": r[src_ == "cord"]}


def kind(p, t):
    if p == t: return "right"
    if p.replace(" ", "") == t.replace(" ", ""): return "only spaces"
    if p.upper() == t.upper(): return "only case"
    if re.sub(r"\W", "", p) == re.sub(r"\W", "", t): return "only punctuation"
    d = [(t[a:b], p[c:e]) for g, a, b, c, e in SequenceMatcher(None, t, p, False).get_opcodes() if g != "equal"]
    if all(set(x) <= {"0"} and not y for x, y in d): return "lost zeros"
    return "1 edit" if len(d) == 1 and max(map(len, d[0])) == 1 else "more"


ga, gb = (v.split(",") for v in sys.argv[1:3]); A, B = outs(ga), outs(gb); oa, ob = [ok(o) for o in A], [ok(o) for o in B]
for d in ("synthetic", "sroie", "cord"):
    a, b = (np.mean([o[d] for o in g], 0) for g in (oa, ob)); df = 100 * (b - a)
    print(f"{d:10s} A {100 * a.mean():.2f}  B {100 * b.mean():.2f}  B-A {df.mean():+.2f} +- {df.std() / len(df) ** .5:.2f}  ({len(df)} lines)")
for lab, g in (("A", A), ("B", B)):
    c = Counter(kind(p, t) for o in g for p, t, s in zip(o[1], RT, src) if s == "cord"); n = sum(c.values())
    print(lab, "CORD:", "  ".join(f"{k} {100 * v / n:.1f}%" for k, v in c.most_common()))
if "--show" in sys.argv:
    k = [(t, p) for p, t, s in zip(A[0][1], RT, src) if s == "cord" and p != t]; n = int(sys.argv[sys.argv.index("--show") + 1])
    for i in np.random.default_rng(0).permutation(len(k))[:n]: print(repr(k[i][0]), "->", repr(k[i][1]))
