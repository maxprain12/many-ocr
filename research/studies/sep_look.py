"""Thousands separators on the CORD VALIDATION lines: what was printed > what was read.   python tools/run.py sep_look NAME[:arch] ..."""
import re, sys
from collections import Counter

names = sys.argv[1:]; sys.argv = ["research/readers/joint_eval.py"]
from joint_eval import RT, RX, read, src
from data import ROOT
from model import load_reader

A = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,]\d{3})+(?![\d])"); seps = lambda s: [x for m in A.findall(s) for x in m if x in ".,"]
for full in names:
    n, _, arch = full.partition(":"); o = read(load_reader(ROOT / f"ckpt/{n}.pt", arch or "small").cuda(), None, "", RX, 0, False)[0]; c = Counter()
    for p, t, s in zip(o, RT, src):
        a, b = seps(t), seps(p)
        if s == "cord" and len(a) == len(b): c.update(x + ">" + y for x, y in zip(a, b))
    print(f"{n:12s} commas read as dots {c[',>.']} of {c[',>.'] + c[',>,']} | dots read as commas {c['.>,']} of {c['.>,'] + c['.>.']}")
print("SEPLOOKDONE")
