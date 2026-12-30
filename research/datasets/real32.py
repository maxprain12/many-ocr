"""real_train.npz -> 32-px training rows. SROIE labels are all capitals even when the receipt is not, which would teach wrong
letters. A synthetic-only reader votes on the case:  python tools/run.py real32 READER
  it reads (almost) only capitals, or the label has no letters  -> keep the label
  it reads the same text apart from the case                    -> take the reader's case
  anything else                                                 -> drop the line"""
import sys

import numpy as np
import torch
from PIL import Image

from bench import text
from data import D, H, LMAX, ROOT, STOI, WMAX
from model import READERS, Reader
from real import load

X, T, _ = load("real_train"); net = Reader(**READERS["small"]).cuda().eval(); net.load_state_dict(torch.load(ROOT / f"ckpt/{sys.argv[1]}.pt"))
rows, cnt = [], dict(label=0, reader=0, drop=0, long=0)
im = []
for a in X:
    w = max(8, round(a.shape[1] * H / a.shape[0])); bg = int(np.median(a[:, [0, -1]]))
    o = np.full((H, WMAX), bg, np.uint8)
    if w <= WMAX - 8: o[:, :w] = np.asarray(Image.fromarray(a).resize((w, H), Image.BILINEAR))
    im.append((o, w))
with torch.no_grad():
    for b in range(0, len(X), 500):
        k = im[b:b + 500]; x = torch.from_numpy(np.stack([i[0] for i in k])).cuda().float()[:, None] / 127.5 - 1
        for (o, w), a, t in zip(k, net(x)[1].argmax(-1).cpu().numpy(), T[b:b + 500]):
            if w > WMAX - 8 or len(t) > LMAX: cnt["long"] += 1; continue
            r = text(a).strip(); al = [c for c in r if c.isalpha()]
            if not any(c.isalpha() for c in t) or (al and np.mean([c.isupper() for c in al]) >= .8): y = t; cnt["label"] += 1
            elif r.upper() == t.upper(): y = r; cnt["reader"] += 1
            else: cnt["drop"] += 1; continue
            rows.append((o, w, [STOI[c] for c in y]))
Y = np.zeros((len(rows), LMAX), np.uint8)
for i, r in enumerate(rows): Y[i, :len(r[2])] = r[2]
np.savez(D / "real_train32.npz", X=np.stack([r[0] for r in rows]), W=np.array([r[1] for r in rows], np.int16), Y=Y, L=np.array([len(r[2]) for r in rows], np.uint8))
print(cnt, "kept", len(rows))
