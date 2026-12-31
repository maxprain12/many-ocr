"""Why the training loss of long.py jumps up at a pass that changes with the seed. Numpy only, no card.
  python tools/run.py prunejump
`last` starts at 1e9 for every line and only a line that is dealt gets its own loss. Every pass deals whole batches, so a few lines of each width are left over and keep the 1e9.
One such line is enough to lift the mean over every true loss: all the lines count as easy and the halving is blind to the loss. The intended rule only starts once no line is left with 1e9.
The dealing does not depend on the losses until then, so the pass can be PREDICTED from the seed alone and held against the logs."""
import json, re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def predict(src, seed, bs, prune, P, top=80):
    """the pass (from 1) that is the first one dealt by the intended rule"""
    B = []
    for q in src.split(","): n, _, t = q.partition("*"); B += [np.load(P / n / "meta.npz")["B"].astype(np.int64)] * int(t or 1)
    B = np.concatenate(B); n = len(B); new = np.ones(n, bool); left = []
    for ep in range(top):
        rng = np.random.default_rng([seed, ep]); on = np.arange(n)
        if ep:
            if not new.any(): return ep + 1, n, left
            on = np.flatnonzero(~(~new & (rng.random(n) < prune)))
        for b in np.unique(B): i = rng.permutation(on[B[on] == b]); new[i[:len(i) // bs * bs]] = False
        left.append(int(new.sum()))
    return None, n, left


if __name__ == "__main__":
    for f in sorted(ROOT.glob("*.log")):
        t = f.read_text(encoding="utf-8", errors="replace")
        if not t.startswith('{"what": "train"'): continue
        a = json.loads(t.splitlines()[0]); L = [(int(p), float(l)) for p, l in re.findall(r"^PASS (\d+) loss ([\d.]+)", t, re.M)]
        if not a.get("prune") or a.get("twin"): print(a["name"], "other recipe"); continue
        seen = next((q for (p, x), (q, y) in zip(L, L[1:]) if y > x + .03), None)
        d = ROOT / f"data_{a['name'][:2]}"; P = (d if d.exists() else ROOT / "data") / "packs"                # stack.py keeps the lines of each arm in a folder of its own
        try: w, n, left = predict(a["src"], a["seed"], a["bs"], a["prune"], P)
        except FileNotFoundError as e: print(a["name"], "no pack", e); continue
        print(f"{a['name']:8s} seed {a['seed']} lines {n} {'' if n == a['lines'] else 'NOT THE LINES OF THE LOG'}  predicted pass {w}  jump in the log {seen}  passes logged {len(L)}  left over after each pass {left[:26]}", flush=True)
    print("JUMPDONE")
