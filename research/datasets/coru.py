"""H41: real receipt lines from a third source, CORU / ReceiptSense (CC BY 4.0, abdoelsayed/CORU, Arabic + English photos).

  python tools/run.py coru look            how many lines we can write, and coru_sample.png to look at them
  python tools/run.py coru build READER    data/coru.npz (every usable line) and data/coru_ok.npz (labels a reader does not flatly contradict)

The archives are read in place, never unpacked. CORD and SROIE validation and test are not involved."""
import io, json, random, sys, zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from data import D, H, LMAX, STOI, WMAX, clean

RAW = Path(__file__).resolve().parents[3] / "coru-raw"


def spell(tok):
    """The label is a list of words and marks: "Date", ":", "29/10/2021". Whether the paper has a space there is not written down."""
    a = " ".join(tok); b = tok[0]; c = tok[0]
    for p, q in zip(tok, tok[1:]):
        m, n = (not any(x.isalnum() for x in v) for v in (p, q)); b += ("" if n else " ") + q; c += ("" if n or m else " ") + q
    return list(dict.fromkeys(clean(v) for v in (a, b, c)))


def lines(split, cnt):
    z = zipfile.ZipFile(RAW / f"{split}.zip"); names = set(z.namelist())
    for n in sorted(names):
        if not n.lower().endswith((".jpg", ".jpeg", ".png")): continue
        t = n.rsplit(".", 1)[0] + ".txt"
        if t not in names: cnt["no text"] += 1; continue
        s = z.read(t).decode("utf-8", "replace").strip()
        if not s: cnt["empty"] += 1; continue
        try: tok = [str(v).strip() for v in json.loads(s)]
        except Exception: cnt["bad label"] += 1; continue
        tok = [v for v in tok if v]
        if not tok: cnt["empty"] += 1; continue
        if any("\n" in v or clean(v) != v for v in tok): cnt["other script"] += 1; continue
        s = spell(tok)
        if max(map(len, s)) > LMAX: cnt["long"] += 1; continue
        try: im = Image.open(io.BytesIO(z.read(n))).convert("L")
        except Exception: cnt["bad image"] += 1; continue
        w = max(8, round(im.width * H / im.height))
        if w > WMAX - 8 or im.height < 8: cnt["shape"] += 1; continue
        a = np.asarray(im, np.uint8); o = np.full((H, WMAX), int(np.median(a[:, [0, -1]])), np.uint8)
        o[:, :w] = np.asarray(im.resize((w, H), Image.BILINEAR)); cnt["usable"] += 1
        yield n, o, w, s, im.height


def save(name, k):
    Y = np.zeros((len(k), LMAX), np.uint8)
    for i, r in enumerate(k): Y[i, :len(r[3])] = [STOI[c] for c in r[3]]
    np.savez(D / f"{name}.npz", X=np.stack([r[1] for r in k]), W=np.array([r[2] for r in k], np.int16), Y=Y, L=np.array([len(r[3]) for r in k], np.uint8))


def sheet(q, f, note=None):
    from PIL import ImageDraw, ImageFont
    ft = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16); im = Image.new("L", (1300, 30 * 38), 255); d = ImageDraw.Draw(im)
    for i, r in enumerate(q):
        x, y = 650 * (i // 30), 38 * (i % 30); im.paste(Image.fromarray(r[1][:, :r[2]]), (x, y))
        d.text((x + 385, y + 6), (f"{note[i]:.1f} " if note else "") + r[3][:28], font=ft, fill=0)
    im.save(f)


if __name__ == "__main__":
    cnt = Counter(); k = [r for s in ("train", "val") for r in lines(s, cnt)]
    print(dict(cnt), "median height", np.median([r[4] for r in k]), "distinct texts", len({r[3][0] for r in k}))
    print("letters", sum(any(c.isalpha() for c in r[3][0]) for r in k), "only digits and marks", sum(not any(c.isalpha() for c in r[3][0]) for r in k))
    if sys.argv[1] == "look":
        q = random.Random(0).sample(k, 60); sheet([(*r[:3], r[3][-1]) for r in q], "coru_sample.png")
    else:
        import torch
        import torch.nn.functional as F
        from model import load_reader
        from data import ROOT
        net = load_reader(ROOT / f"ckpt/{sys.argv[2]}.pt", "big").cuda().eval(); per = []
        flat = [(i, t) for i, r in enumerate(k) for t in r[3]]                              # every spelling is scored, the likeliest one stays
        with torch.no_grad():
            for b in range(0, len(flat), 256):
                q = flat[b:b + 256]; x = torch.from_numpy(np.stack([k[i][1] for i, _ in q])).cuda().float()[:, None]
                lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True); x = (x - lo) / (hi - lo).clamp(min=8) * 2 - 1
                lp = net(x)[1].float().log_softmax(-1).transpose(0, 1); l = torch.tensor([len(t) for _, t in q]).cuda()
                y = torch.zeros(len(q), LMAX, dtype=torch.long); [y[j].__setitem__(slice(0, len(t)), torch.tensor([STOI[c] for c in t])) for j, (_, t) in enumerate(q)]
                per += F.ctc_loss(lp, y.cuda(), torch.full_like(l, lp.shape[0]), l, reduction="none", zero_infinity=False).tolist()
        best = {}
        for (i, t), p in zip(flat, per):
            if i not in best or p < best[i][0]: best[i] = (p, t)
        print("spelling chosen", Counter(k[i][3].index(best[i][1]) for i in best if len(k[i][3]) > 1))
        k = [(*r[:3], best[i][1], r[4]) for i, r in enumerate(k)]; per = np.array([best[i][0] / len(best[i][1]) for i in range(len(k))])
        print("loss per letter, percentiles 10 25 50 75 90 95:", np.percentile(per, [10, 25, 50, 75, 90, 95]).round(3)); o = np.argsort(per)
        show = [k[o[int(a * len(o))]] for a in np.linspace(.6, .995, 60)]; sheet(show, "coru_hard.png", [per[o[int(a * len(o))]] for a in np.linspace(.6, .995, 60)])
        save("coru", k)
        for lim in (.5, 1., 1.5, 2., 3.): print("under", lim, int((per < lim).sum()))
        ok = [r for r, p in zip(k, per) if p < 2.]; save("coru_ok", ok); print("kept", len(ok), "of", len(k))
