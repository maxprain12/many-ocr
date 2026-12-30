"""v27 with decimals: ratio to the standard error (the rule was 2.3), and what part came with the folded receipts and what part with the real photographs."""
import json
import numpy as np
from cordbig import ROOT, tally
from team import f1
L = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8"))
a, b = L("results_v26_big.json"), L("results_v27_big.json"); assert [p["words"] for p in a] == [p["words"] for p in b]
P = [dict(p, read=p["read"] | {"old_" + k: v for k, v in q["read"].items()}) for p, q in zip(b, a)]
V = {n: tally([p["words"] for p in P], [p["read"][n] for p in P]) for n in P[0]["read"]}
i = np.random.default_rng(1).integers(0, len(P), (20000, len(P)))
for q in ("wild+-team+", "wsolo-solo", "wsoloplain-solo", "wild+-old_fold+", "wsolo-old_fsolo", "old_fsolo-solo", "old_solo-solo", "team+$-team+"):
    x, y = q.split("-"); d = f1(V[x], slice(None)) - f1(V[y], slice(None)); s = (f1(V[x], i) - f1(V[y], i)).std(); print(f"{q:20s} {d:+.3f}+-{s:.3f}  ratio {d / s if s else 0:.2f}")
