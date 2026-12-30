"""H75: what the photographs of a receipt do to a line, seen in the lines that OCRia reads and we do not (shape_look.py): the edge of a shadow crosses it,
smudges and creases sit in the gap between label and amount, the paper bends so the two columns are at different heights, letters are much narrower or wider.
  python tools/run.py scene all|light|shape NAME [train3.py options]     light = shadow, smudge, crease; shape = bend, narrower, wider; the control is nearby.py near, same seed
  python tools/run.py scene sample                                       scene_sample.png: left the training line, then light, shape, all
Everything happens on the GPU on half of the lines of each batch, before the neighbours of nearby.py. No CORD image or label is used; the list of effects
was written after looking at CORD VALIDATION lines (100 receipts), so the 800 other receipts of cordbig.py are the ones that decide."""
import runpy, sys

import torch
import torch.nn.functional as F

from nearby import around


def scene(x, light, shape, p=.5):
    """uint8 B,h,w -> uint8 B,h,w"""
    B, h, w = x.shape; dev = x.device; u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(B, *(s or (1, 1)), device=dev); on = lambda q: (torch.rand(B, 1, 1, device=dev) < q).float()
    f = x.float(); med = f.flatten(1).median(1).values[:, None, None]; X = torch.arange(w, device=dev).float()[None, None]; Y = torch.arange(h, device=dev).float()[None, :, None]
    busy = ((f - med).abs().amax(1) > 14).float(); end = (busy * (X[0] + 1)).amax(1)[:, None, None].clamp(min=16)                      # where the line ends: the rest is padding
    if shape:
        s = torch.exp(u(-.45, .5)); s = torch.where(on(.5) > 0, s, torch.ones_like(s)); s = torch.minimum(s, (w - 4) / end)                  # letters narrower (x 0.64) or wider (x 1.65), if they fit
        xx = X / s; t = (xx - u(.15, .85) * end) / (u(.02, .25) * end)                                                                    # one side of the line higher than the other
        yy = Y + on(.5) * u(-6, 6) * (torch.sigmoid(4 * t) - .5); xx = xx.expand(B, h, w); yy = yy.expand(B, h, w)
        g = torch.stack([(xx + .5) * 2 / w - 1, (yy + .5) * 2 / h - 1], -1); f = F.grid_sample((f - med)[:, None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0] + med; end = (end * s).clamp(max=w)
    if light:
        ink = ((med - f) / med.clamp(min=40)).clamp(0, 1); z = X + u(-1.2, 1.2) * (Y - h / 2)                                              # slanted column
        dark = 1 - on(.45) * u(.15, .6) * torch.sigmoid((z - u(.05, .95) * end) / u(.6, 14)) .sub(on(.5)).abs()                            # shadow with a hard or soft edge, on either side
        k = torch.zeros_like(f)
        for _ in range(2): k = k + on(.25) * u(-45, 60) * torch.exp(-((X - u(.1, .95) * end) / u(2, 14)) ** 2 - ((Y - u(0, h)) / u(3, 14)) ** 2)        # smudge
        for _ in range(3): k = k + on(.25) * u(-60, 35) * torch.exp(-((X + u(-3, 3) * (Y - h / 2) - u(0, 1) * end) / u(.6, 2.5)) ** 2)     # crease across
        grain = F.interpolate(torch.randn(B, 1, h // 4, w // 4, device=dev), (h, w), mode="bilinear")[:, 0]; paper = (med + (k + on(.4) * u(0, 9) * grain) * med / 200).clamp(20, 255)
        f = torch.where(X <= end + 3, paper * (1 - ink) * dark + (f - med).clamp(min=0) * dark, med.expand_as(f) * dark[..., -1:])
    return torch.where(torch.rand(B, 1, 1, device=dev) < p, f.clamp(0, 255), x.float()).round().to(torch.uint8)


if __name__ == "__main__":
    mode = sys.argv[1]; L, S = mode in ("all", "light"), mode in ("all", "shape")
    if mode == "sample":
        import cv2, numpy as np
        from data import D
        V = []
        for n in ("pbox", "rcpt", "coru"): z = np.load(D / f"{n}.npz"); i = np.flatnonzero((z["W"] > 120) & (z["W"] < 300))[:9]; V.append(z["X"][i][:, :, :400])
        x = torch.from_numpy(np.concatenate(V)).cuda(); torch.manual_seed(2); c = [x, scene(x, True, False, 1.), scene(x, False, True, 1.), scene(x, True, True, 1.)]
        cv2.imwrite("scene_sample.png", np.vstack([np.hstack([np.pad(v[j].cpu().numpy(), 2) for v in c]) for j in range(len(x))]))
    else:
        import train, train2                                                               # train2 first: its validation keeps the plain augmentation
        old = train.augment; train.augment = lambda x, *k: old(around(scene(x, L, S), True), *k)
        sys.argv = ["research/readers/train3.py"] + sys.argv[2:]; runpy.run_path("research/readers/train3.py", run_name="__main__")
