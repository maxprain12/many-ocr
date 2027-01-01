"""H112/H161: which letters of the labels can many-ocr not write, and how many words do they cost? Only labels are read, no reader."""
import json, unicodedata
from collections import Counter
from pathlib import Path

from data import CHARS, D

R = Path(__file__).resolve().parents[2]; A = set(CHARS) | set(" \t\n\r\u00a0")


def tell(name, W):
    c = Counter(); bad = Counter(); n = 0
    for w in W:
        w = unicodedata.normalize("NFC", w); n += 1; m = set(w) - A
        if m: bad[w] += 1; c.update(m)
    print(f"{name:14s} words {n:6d}  with a letter we lack {sum(bad.values()):5d} ({100 * sum(bad.values()) / max(1, n):.2f} %)  ", dict(c.most_common(14)), " e.g.", [w for w, _ in bad.most_common(8)])


if __name__ == "__main__":
    from realshake import files
    L = files("train"); tell("wild 423", [x for _, w in L[::3][:423] for t in w for x in str(t).split()]); tell("wild rest", [x for k in (1, 2) for _, w in L[k::3] for t in w for x in str(t).split()])
    T = R.parent / "tickets_es"; tell("spain 68", [x for v in json.loads((T / "truth68.json").read_text(encoding="utf-8")).values() for l in v["lines"] for x in l.split()])
    P = json.load(open(R / "results_comma2_pack.json", encoding="utf-8")); S = {}
    for r in P: S.setdefault(r["how"] if r["set"] in ("big", "val") else r["set"], []).extend(r["words"])
    for k, w in S.items(): tell(k, w)
    print("COUNTDONE")
