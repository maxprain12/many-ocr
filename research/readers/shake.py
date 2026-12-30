"""H95: the field test (field.py wear2) says where we lose most against PP-OCRv6 small: shaken hand (-15), pictures of few pixels (-12, -5) and blur (-9).
Teach the readers those three, on the GPU, on 40 % of the lines of each batch, before the neighbours of nearby.py. The rest of the recipe is that of
many-ocr-09 (pb_10, pb_11, pb_b), which are therefore the control: same data, same seeds, one more pass from the same starting weights.
  python tools/run.py shake NAME [train3.py options]
  python tools/run.py shake sample                       shake_sample.png: left the training line, right three of its worn copies
  python tools/run.py shake read MODELS OUT              many_ocr with other model files, on srd, wear2, 800 CORD and the validation pages
  python tools/run.py shake show OLD NEW...
Written before looking (24-12). DECIDES: new - old on wear2 (shake, blur, half size, third size together) at 2 standard errors. ADOPT in the package: 3 there,
and srd, CORD 800 and SROIE validation none below -0.3. The test damage is of the same family as the training damage, so the real check is srd, above all its
54 naturally small pictures (under 800 px)."""
import json, os, runpy, sys
from multiprocessing import Pool

import numpy as np

KINDS = ("shake", "blur", "half size", "third size")


def worn(x, p=.4):
    """uint8 B,h,w -> uint8 B,h,w: motion blur in any direction, soft focus, fewer pixels; one or two of them."""
    import math, torch
    import torch.nn.functional as F
    B, h, w = x.shape; dev = x.device; u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=dev); f = x.float()[None]; K = 15; c = torch.arange(K, device=dev).float() - K // 2; Y, X = torch.meshgrid(c, c, indexing="ij")
    how = torch.rand(B, device=dev); t = u(0, math.pi); L = u(2, 9) / 2; a, b = X[None] * torch.cos(t)[:, None, None] + Y[None] * torch.sin(t)[:, None, None], -X[None] * torch.sin(t)[:, None, None] + Y[None] * torch.cos(t)[:, None, None]
    move = torch.sigmoid(4 * (L[:, None, None] - a.abs())) * torch.exp(-b * b / .5); s = u(.5, 1.7)[:, None, None]; soft = torch.exp(-(X * X + Y * Y)[None] / (2 * s * s)); k = torch.where((how < .5)[:, None, None], move, soft); k = k / k.sum((1, 2), keepdim=True)
    y = F.conv2d(F.pad(f, (K // 2,) * 4, mode="replicate"), k[:, None], groups=B)[0]
    few = torch.rand(1).item()                                                         # one size per batch: the reader sees many batches
    if few < .6: z = .3 + .4 * few / .6; low = F.interpolate(F.interpolate(x.float()[:, None], scale_factor=z, mode="area"), size=(h, w), mode="bilinear", align_corners=False)[:, 0]; y = torch.where((torch.rand(B, 1, 1, device=dev) < .4), low, y)
    return torch.where(torch.rand(B, 1, 1, device=dev) < p, y.clamp(0, 255), x.float()).round().to(torch.uint8)


def job(a):
    import cv2; cv2.setNumThreads(1)
    from pathlib import Path
    from many_ocr import Reader
    M, s, lo, how = a; R = {m: Reader(m, models=M) for m in ("fast", "accurate")}
    if s in ("srd", "wear2"):
        from field import pictures, truth, files
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f, h) for f, h, im in pictures(s, lo, how)]
    elif s == "big":
        import cordbig; P = [(im, w, "", "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(im, y["words"], "", k) for k, im, y in pages("val")[lo:lo + 20]]
    return [dict(set=s, file=f, how=h, words=w, size=max(im.shape), read={m: [l.text for l in r.read(im).lines] for m, r in R.items()}) for im, w, f, h in P]


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "sample":
        import torch
        from PIL import Image
        from data import D
        z = np.load(D / "pbox.npz"); x = torch.from_numpy(z["X"][:14]).cuda(); torch.manual_seed(3); Image.fromarray(np.hstack([v.cpu().numpy() for v in [x, *(worn(x, 1.) for _ in range(3))]]).transpose(0, 1, 2).reshape(14, -1, x.shape[2]).reshape(-1, x.shape[2])).save("shake_sample.png")
    elif what == "read":
        J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
        with Pool(8) as p: R = [x for v in p.map(job, [(sys.argv[2], *j) for j in J], chunksize=1) for x in v]
        json.dump(R, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False); print("SHREAD", len(R))
    elif what == "show":
        from field import MONEY, f1, score
        A, *N = [json.load(open(f, encoding="utf-8")) for f in sys.argv[2:]]; G = dict(wear2=lambda r: r["set"] == "wear2", **{k: (lambda r, k=k: r["set"] == "wear2" and r["how"] == k) for k in KINDS}, srd=lambda r: r["set"] == "srd", srd_small=lambda r: r["set"] == "srd" and r["size"] < 800, cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie", cord100=lambda r: r["how"] == "cord")
        for g, ok in G.items():
            I = [i for i, r in enumerate(A) if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); W = [u(A[i]["words"]) for i in I]; b = np.random.default_rng(0).integers(0, len(I), (4000, len(I)))
            for m in ("fast", "accurate"):
                o = [score(W, [u(A[i]["read"][m]) for i in I], y) for y in (None, MONEY)]; line = f"{g:11s}{m:9s} pages {len(I):3d}  old {f1(o[0]):.2f}"; D = []
                for R in N: v = [score(W, [u(R[i]["read"][m]) for i in I], y) for y in (None, MONEY)]; D.append(f1(v[0], b) - f1(o[0], b)); line += f"  new {f1(v[0]):.2f} ({f1(v[0]) - f1(o[0]):+.2f}+-{D[-1].std():.2f}) amounts {f1(o[1]):.1f} -> {f1(v[1]):.1f}"
                print(line)
        print("SHSHOW")
    else:
        import torch, train, train2                                                    # train2 first: its validation keeps the plain augmentation
        from nearby import around
        old = train.augment; train.augment = lambda x, *k: old(around(worn(x), True), *k); sys.argv = ["research/readers/train3.py"] + sys.argv[1:]; runpy.run_path("research/readers/train3.py", run_name="__main__")
