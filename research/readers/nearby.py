"""H36: teach the reader what crops of a WHOLE page look like: pieces of the line above and below, tilt, curl, loose or tight cuts.

  python tools/run.py nearby near|blank NAME [train3.py options]      near = pieces of other lines around; blank = the control: same cuts, empty paper around
  python tools/run.py nearby sample                                   a picture of both, to look at

Everything happens on the GPU, on half of the lines of each batch. The rest of the training is train3.py, untouched."""
import runpy, sys

import torch
import torch.nn.functional as F


def place(x, dx, yy, xx):
    """Sample x (B,1,h,w, zero = paper) at source pixels yy, xx (B,h,w); outside is paper."""
    h, w = x.shape[2:]; g = torch.stack([(xx - dx + .5) * 2 / w - 1, (yy + .5) * 2 / h - 1], -1)
    return F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)


def around(x, near, p=.5):
    """uint8 B,h,w -> uint8 B,h,w"""
    B, h, w = x.shape; dev = x.device; u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, 1, 1, device=dev)
    f = x.float()[:, None]; med = f.flatten(1).median(1).values[:, None, None, None]; z = f - med
    a, b = u(-3, 9), u(-3, 9); s = (h + a + b) / h; Y, X = torch.meshgrid(torch.arange(h, device=dev).float(), torch.arange(w, device=dev).float(), indexing="ij")
    xx = X[None] * s.clamp(min=1); t = (xx / w - .5) * 2                                   # a looser cut makes the letters smaller in both directions
    on = (torch.rand(B, 1, 1, device=dev) < .5).float(); yy = Y[None] * s - a + on * (u(-4, 4) * t + u(-3, 3) * (t * t - .5))
    o = place(z, 0., yy, xx)
    if near:
        for sign in (-1, 1):
            q = torch.randperm(B, device=dev); gap = h + u(-1, 7); o = o + place(z[q], u(-.4, .4) * w, yy - sign * gap, xx)
    return torch.where(torch.rand(B, 1, 1, device=dev) < p, (o + med)[:, 0].clamp(0, 255), x.float()).round().to(torch.uint8)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sample":
        import cv2, numpy as np
        from data import D
        z = np.load(D / "real_train32.npz"); i = np.flatnonzero((z["W"] > 200) & (z["W"] < 370))[:12]; x = torch.from_numpy(z["X"][i]).cuda(); torch.manual_seed(1)
        c = [x] + [around(x, k, 1.) for k in (True, False)]; cv2.imwrite("nearby_sample.png", np.vstack([np.hstack([np.pad(v[j].cpu().numpy(), 3) for v in c]) for j in range(len(i))]))
    else:
        import train, train2                                                               # train2 first: its validation keeps the plain augmentation
        old = train.augment; train.augment = lambda x, *k: old(around(x, mode == "near"), *k)
        sys.argv = ["research/readers/train3.py"] + sys.argv[2:]; runpy.run_path("research/readers/train3.py", run_name="__main__")
