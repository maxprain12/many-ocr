"""H49: thermal printers print a comma as a dot with a very short tail; the typefaces we train on give it a long one, so the reader takes it for a dot.
  python tools/run.py thermal sample          thermal_sample.png: left the new signs, right the control
  python tools/run.py thermal build N         data/comma.npz (short tails) and data/comma_ctrl.npz (THE SAME lines, dice and damage, with the typeface's own signs)
Found by looking at CORD VALIDATION mistakes, so its CORD validation figure may be optimistic. No CORD image or label is used."""
import random, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import CHARS, D, H, LMAX, STOI, WMAX, corpus, fonts
from receipts import MONO, parts, render

K = 4                                                       # signs are drawn this much larger and reduced


class Thermal:
    """Same face the receipts.py renderer expects from morph.py: getlength, getbbox, paint."""
    def __init__(s, r2, font, size, short):
        s.f = ImageFont.truetype(font, size); s.short = short; a = np.asarray(s.f.getmask(".", mode="L").getbbox() or (0, 0, 2, 2)); k = max(1.8, min(a[2] - a[0], a[3] - a[1]) - .7) * r2.uniform(.85, 1.15)
        s.k, s.own, s.round = k, r2.random() < .25, r2.random() < .5; s.tail, s.lean, s.thin, s.up = k * r2.uniform(.45, 1.5), r2.uniform(0, .8), r2.uniform(.35, .8), r2.uniform(-.1, .25) * k
        s.getlength, s.getbbox = s.f.getlength, s.f.getbbox

    def paint(s, im, x, y, ch):
        d = ImageDraw.Draw(im)
        if not s.short or ch not in ".," or (ch == "." and s.own): d.text((x, y), ch, font=s.f, fill=0); return
        k, base = s.k, y + s.f.getmetrics()[0] - s.up; cx = x + s.f.getlength(ch) / 2; n = int(4 * k + 8); X, Y = int(cx - n / 2), int(base - k - 3)
        m = Image.new("L", (n * K, n * K), 0); g = ImageDraw.Draw(m); p = lambda a, b: ((a - X) * K, (b - Y) * K); box = [p(cx - k / 2, base - k), p(cx + k / 2, base)]
        (g.ellipse if s.round else g.rectangle)(box, fill=255)
        if ch == ",": g.polygon([p(cx + k / 2, base - k / 2), p(cx + k / 2 - k * s.lean * .4, base + s.tail * .5), p(cx + k / 2 - k * s.lean - k * s.thin * .5, base + s.tail), p(cx + k / 2 - k * s.thin, base - k * .2)], fill=255)
        m = m.resize((n, n), Image.BOX); im.paste(0, (X, Y), m)


def job(a):
    seed, n, docs, fs, short = a; r, r2 = random.Random(seed), random.Random(seed + 1); mono = [f for f in fs if any(m in Path(f).name.lower() for m in MONO)]
    X = np.full((n, H, WMAX), 255, np.uint8); W = np.zeros(n, np.int16); Y = np.zeros((n, LMAX), np.uint8); L = np.zeros(n, np.uint8)
    for i in range(n):
        need = r.random() < .85
        while True:
            c = [x.strip() for x in parts(r, docs)]
            if r.random() < .25: c = [x.replace(",", ".") for x in c]                          # receipts.py writes two commas per dot; here one to one
            t = " ".join(c)
            if 0 < len(t) <= 30 and all(ch in STOI for ch in t) and (not need or any(ch in ".," for ch in t)): break
        font = r.choice(mono if mono and r.random() < .6 else fs); z = r2.random(); im = render(r, c, font, lambda size: Thermal(random.Random(z), font, size, short))
        X[i, :, :im.shape[1]] = im; W[i] = im.shape[1]; Y[i, :len(t)] = [STOI[ch] for ch in t]; L[i] = len(t)
    return X, W, Y, L


if __name__ == "__main__":
    docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]
    if sys.argv[1] == "sample":
        a, b = (job((9 * 10 ** 6, 26, docs, fs, s)) for s in (True, False)); assert (a[2] == b[2]).all()
        im = Image.new("L", (1200, 26 * 38), 255); d = ImageDraw.Draw(im); ft = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
        for i in range(26): im.paste(Image.fromarray(a[0][i]), (0, 38 * i)); im.paste(Image.fromarray(b[0][i]), (400, 38 * i)); d.text((800, 38 * i + 8), "".join(CHARS[c - 1] for c in a[2][i, :a[3][i]]), font=ft, fill=0)
        im.save("thermal_sample.png")
    else:
        n, k = int(sys.argv[2]), 1000; T = []
        with Pool(12) as p:
            for name, s in (("comma", True), ("comma_ctrl", False)):
                o = p.map(job, [(9 * 10 ** 6 + 10 * i, k, docs, fs, s) for i in range(n // k)], chunksize=1); o = {q: np.concatenate([v[j] for v in o]) for j, q in enumerate("XWYL")}; np.savez(D / f"{name}.npz", **o); T.append(o["Y"])
        assert (T[0] == T[1]).all(); S = "".join(CHARS[c - 1] for c in T[0].ravel() if c); print("THERMALDONE", n, "commas", S.count(","), "dots", S.count("."))
