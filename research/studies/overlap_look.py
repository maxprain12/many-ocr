"""H81: does the jury of many-ocr-11 already know what one reader learned from folded receipts?   python tools/run.py overlap_look
800 CORD validation receipts, readings already saved. Words that the new reader (fd_*) gets and its old self (pb_*) misses, and the other way round:
how many of them were right in the jury all along. The random line is the control: the jury's recall over all words."""
import json
from collections import Counter

import numpy as np

from cordbig import ROOT

J, R = (json.loads((ROOT / f).read_text(encoding="utf-8")) for f in ("results_mix_big.json", "results_fold.json")); assert [p["words"] for p in J] == [p["words"] for p in R]
C = lambda t: Counter(" ".join(t).split()); one = lambda p, n: C(t for t, q, _ in p["read"][n] if q > -.2); name = lambda s: f"det2,{s},pb_b,vote,-0.08,-0.2"
for new, old in (("fd_b10", "pb_10"), ("fd_b11", "pb_11"), ("fd_b13", "co_b13"), ("pb_11", "pb_10")):
    g = np.zeros(5)
    for j, p in zip(J, R):
        w = Counter(p["words"]); a, b, t = one(p, name(new)) & w, one(p, name(old)) & w, C(j["read"]["team+"]) & w; won, lost = a - b, b - a
        g += [sum(won.values()), sum((won & t).values()), sum(lost.values()), sum((lost & t).values()), 0]
    print(f"{new} against {old}: wins {g[0]:.0f} words, {100 * g[1] / g[0]:.0f}% already right in the jury; loses {g[2]:.0f}, {100 * g[3] / g[2]:.0f}% right in the jury anyway")
hit = never = tot = 0
for j, p in zip(J, R):
    w = Counter(p["words"]); t = C(j["read"]["team+"]) & w; u = Counter()
    for n in p["read"]: u |= one(p, n) & w
    tot += sum(w.values()); hit += sum(t.values()); never += sum((w - t - u).values())
print(f"all words {tot}: jury right {100 * hit / tot:.1f}%; missed by the jury AND by all the {len(R[0]['read'])} single readings {100 * never / tot:.1f}%")
print("OVERLAPDONE")
