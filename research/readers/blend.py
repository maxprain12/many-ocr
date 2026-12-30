"""H100 and H101: keep what shake.py won on bad pictures (+2.1 on wear2) without what it lost on clean ones (-0.5 on CORD 800, -0.4 on SROIE).

H100, nothing is trained. Old and new readers start from the same weights and see the same data, so the straight line between them may be full of good readers.
  python tools/run.py blend make OUT A B SHARE         ckpt/OUT.pt = (1 - SHARE) x A + SHARE x B, normalisation statistics included
H101, one pass. The reader studies the worn line, and must also give the probabilities that its published twin (pb_*) gives to THE SAME line, same cut, not worn.
  python tools/run.py blend clean|worn NAME [train3.py options, --teacher T]     worn = the control: the twin looks at the same worn line as the student
  python tools/run.py blend read OUT fast|both DIR...  many_ocr with other model files, on the pages of shake.py
  python tools/run.py blend show BASE FILE...          every set of readers against BASE and against each other, paired by page; DIR_10 and DIR_11 are two seeds of one arm

Written before looking (24-12).
H100. The answer is the half and half (mx50); 25 and 75 are only there to see the slope. ADOPT, same bar as shake.py: wear2 +3 standard errors, and srd, CORD 800,
  SROIE validation none below -0.3, in both modes. Control: two seeds of the OLD recipe averaged (mold): if that wins as much on wear2, it was the averaging.
  mxjury (old first pair, shaken second pair, called only if the first two differ) must pass the same bar; only the accurate mode changes.
H101. DECIDES: clean - worn on CORD 800 + wear2 (mean of both) at 2 standard errors. USEFUL: clean - shake on CORD 800 at 2, losing less than 1 point on wear2.
  ADOPT: the bar of H100, then the big readers and the second cut are trained too before any exam.
CONFIRMATION (v37), written 24-12 before training. mx75 passed that bar in both modes, but 75 was not the share chosen beforehand. So: six new shaken readers with
  other seeds (hz_12, hz_13, hy_12, hy_13, hz12_b, hy12_b), 75 % of them + 25 % of the published ones = cf75; cfjury = published + hz_13, hy_13 as second pair.
  cf75 passes the bar in both modes -> cf75 (not mx75, whose numbers were seen first) takes the ONE exam as many-ocr-16. If not, mxjury takes it.
  Errors now count receipts, not pictures, on wear2. Limit: new seeds, same validation pages.
If H100 and H101 both fail, no more wear at the same dose: next is a detector of bad pictures that chooses the reader."""
import json, runpy, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

KINDS = ("shake", "blur", "half size", "third size")


def by_receipt(P, v):
    """Counts per page -> per receipt: several pictures of one receipt are not independent, so the bootstrap draws receipts."""
    if P[0]["set"] != "wear2": return v
    k = {}; i = np.array([k.setdefault(r["file"], len(k)) for r in P]); o = np.zeros((len(k), v.shape[1])); np.add.at(o, i, v); return o


def job(a):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    names, modes, s, lo, how = a; R = {f"{n}|{m}": Reader(m, models=f"models_x/{n}") for n in names for m in modes}
    if s in ("srd", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f, h) for f, h, im in pictures(s, lo, how)]
    elif s == "big":
        import cordbig; P = [(im, w, "", "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(im, y["words"], "", k) for k, im, y in pages("val")[lo:lo + 20]]
    return [dict(set=s, file=f, how=h, words=w, size=max(im.shape), read={k: [l.text for l in r.read(im).lines] for k, r in R.items()}) for im, w, f, h in P]


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "make":
        import torch
        from train2 import CK
        o, a, b = sys.argv[2:5]; t = float(sys.argv[5]); assert not (CK / f"{o}.pt").exists() or o.startswith("mx") or o.startswith("mold"); A, B = (torch.load(CK / f"{n}.pt", map_location="cpu") for n in (a, b))
        torch.save({k: torch.lerp(v.float(), B[k].float(), t).to(v.dtype) if v.is_floating_point() else v for k, v in A.items()}, CK / f"{o}.pt"); print("BLEND", o, a, b, t, flush=True)
    elif what == "read":
        modes = ("fast",) if sys.argv[3] == "fast" else ("fast", "accurate")
        J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
        with Pool(8) as p: R = [x for v in p.map(job, [(sys.argv[4:], modes, *j) for j in J], chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("BLREAD", len(R))
    elif what == "show":
        from field import MONEY, f1, score
        base, *F = sys.argv[2:]; R = [json.load(open(f, encoding="utf-8")) for f in F]; Q = R[0]
        for S in R[1:]:
            assert len(S) == len(Q)
            for q, r in zip(Q, S): assert (q["set"], q["file"], q["how"], q["words"]) == (r["set"], r["file"], r["how"], r["words"]); q["read"].update(r["read"])
        G = {"wear2": lambda r: r["set"] == "wear2", **{k: (lambda r, k=k: r["set"] == "wear2" and r["how"] == k) for k in KINDS}, "srd": lambda r: r["set"] == "srd", "cord800": lambda r: r["how"] == "cord800", "sroie60": lambda r: r["how"] == "sroie"}; keep = {}
        for m in ("fast", "accurate"):
            N = [k for k in Q[0]["read"] if k.endswith("|" + m)]; A = {}
            for k in N: n = k.split("|")[0]; A.setdefault(n[:-3] if n[-3:] in ("_10", "_11", "_12", "_13", "_14", "_15", "_16", "_17", "_20", "_21") else n, []).append(k)
            if base not in A: continue
            for g, ok in G.items():
                P = [r for r in Q if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); W = [u(r["words"]) for r in P]; n_ = len({r["file"] for r in P}) if P[0]["set"] == "wear2" else len(P); b = np.random.default_rng(0).integers(0, n_, (4000, n_)); V = {}
                for n, ks in A.items():
                    s = [by_receipt(P, score(W, [u(r["read"][k]) for r in P])) for k in ks]; c = [score(W, [u(r["read"][k]) for r in P], MONEY) for k in ks]
                    V[n] = (np.mean([f1(x) for x in s]), np.mean([f1(x, b) for x in s], 0), np.mean([f1(x) for x in c])); keep[m, g, n] = V[n]
                print(f"{m:9s}{g:11s}{len(P):4d}  " + "  ".join(f"{n} {v[0]:.2f}" + ("" if n == base else f" ({v[0] - V[base][0]:+.2f}+-{(v[1] - V[base][1]).std():.2f})") + f" [{v[2]:.1f}]" for n, v in V.items()))
            for a, b in (("mx50s", "mold"), ("mx50s", "hz"), ("kc", "kw"), ("kc", "hz"), ("kw", "hz"), ("kc", "mx50s")):
                if a in A and b in A:
                    d = {g: (keep[m, g, a][0] - keep[m, g, b][0], keep[m, g, a][1] - keep[m, g, b][1]) for g in G}; x = [d["cord800"], d["wear2"]]
                    print(f"  {m} {a} - {b}: " + "  ".join(f"{g} {v[0]:+.2f}+-{v[1].std():.2f}" for g, v in d.items() if g not in KINDS) + f"  mean of cord800 and wear2 {(x[0][0] + x[1][0]) / 2:+.2f}+-{((x[0][1] + x[1][1]) / 2).std():.2f}")
        print("BLSHOW")
    else:
        import torch, model, train, train2                                             # train2 first: its validation keeps the plain augmentation
        from nearby import around
        from shake import worn
        assert what in ("clean", "worn"); old, load, view = train.augment, model.load_reader, {}

        class Twin(torch.nn.Module):
            """The published small reader; in "clean" it is shown the line before the damage, whatever it is handed."""
            def __init__(s, path): super().__init__(); s.net = load(path, "small")
            def forward(s, x): v = view.pop("x") if what == "clean" else x; assert v.shape == x.shape; return s.net(v)

        def aug(x, *k):
            y = worn(x); z = torch.cuda.get_rng_state(); a = around(y, True)
            if what == "clean": e = torch.cuda.get_rng_state(); torch.cuda.set_rng_state(z); view["x"] = old(around(x, True), *k); torch.cuda.set_rng_state(e)   # same cut, same neighbours
            return old(a, *k)
        train.augment = aug; model.load_reader = lambda path, arch="small": Twin(path); sys.argv = ["research/readers/train3.py"] + sys.argv[2:]; assert "--teacher" in sys.argv; runpy.run_path("research/readers/train3.py", run_name="__main__")
