"""Synthetic RECEIPT lines: thousands separators, runs of zeros, label ... price columns, spaced and dot-matrix print.
python tools/run.py receipts N  ->  data/rcpt.npz      Same training fonts and documents as data.py (its held-out ones are not used).
The formats are written by hand after reading the mistakes on the CORD VALIDATION lines; no CORD image or label is copied."""
import random, string, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import D, H, LMAX, STOI, WMAX, corpus, fonts

MONO = ("consola", "cour", "lucon", "cascadia", "lucida")
LAB = ["Total", "Sub Total", "Subtotal", "SubTotal", "Grand Total", "Cash", "Change", "Tax", "Service", "Discount", "Card", "Debit", "Credit",
       "Qty", "Item", "Items", "Rounding", "Balance", "Paid", "Amount", "Net", "VAT", "Tip", "Tunai", "Kembali", "Pajak", "Harga", "Importe",
       "Efectivo", "Cambio", "Entrega", "Base", "IVA", "Descuento", "Tarjeta", "Total a pagar", "Unidades", "Servicio", "Table", "Mesa", "Order"]


def amount(r):
    k = r.random(); s = r.choice(",,.")
    if k < .72:                                            # 12,000  1.250.000
        g = [str(r.randint(1, 999))] + [r.choice(["000", "000", "000", "500", f"{r.randrange(1000):03d}", f"{r.randrange(100):02d}0"]) for _ in range(r.choice([1, 1, 1, 1, 2]))]
        t = s.join(g)
        if r.random() < .08: t += r.choice([".00", ",00", ",-", ".-"])
    elif k < .88: t = f"{r.randint(0, 999)}{r.choice('.,')}{r.randrange(100):02d}"
    else: t = str(r.choice([0, r.randint(1, 99), r.randint(100, 99999), r.randint(1, 99) * 1000]))
    if r.random() < .12: t = r.choice(["-", "(", "@", "@ "]) + t
    if t[0] == "(": t += ")"
    if r.random() < .16: t = r.choice(["Rp", "Rp ", "Rp. ", "$", "$ ", "RM", "RM ", "€", "IDR "]) + t
    return t


def words(r, docs, n):
    w = r.choice(docs).split(); i = r.randrange(len(w)); t = " ".join(w[i:i + n]).strip(string.punctuation + " ") or "x"
    k = r.random()
    return t.upper() if k < .55 else t.title() if k < .8 else t


def parts(r, docs):
    """A line is a list of columns; the label joins them with one space, the picture with a gap of any size."""
    k = r.random(); q = str(r.choice([1, 1, 1, 2, 3, r.randint(4, 99)]))
    lab = r.choice(LAB) if r.random() < .7 else words(r, docs, 1)
    lab = (lab.upper() if r.random() < .45 else lab) + r.choice(["", "", "", ":", " :", "."])
    if k < .26: return [amount(r)]
    if k < .54: return [lab, amount(r)]
    if k < .64: return [q + r.choice(["", "x", " x", "X"]), words(r, docs, r.randint(1, 3)), amount(r)][r.randrange(2):]
    if k < .72: return [q + r.choice([" x", "x", " X", " @"]), amount(r)] + ([amount(r)] if r.random() < .5 else [])
    if k < .78: return [lab, f"{r.choice([5, 10, 10, 11, 21, r.randint(1, 99)])}{r.choice(['%', ' %'])}", amount(r)]
    if k < .94: return [words(r, docs, r.randint(1, 4))]
    return [f"{r.randint(1, 31):02d}{r.choice('/-.')}{r.randint(1, 12):02d}{r.choice('/-.')}{r.choice([r.randint(10, 30), r.randint(2010, 2030)])}", f"{r.randrange(24):02d}:{r.randrange(60):02d}"]


def render(r, cols, font, morph=None):
    size = r.randint(18, 38); f = morph(size) if morph else ImageFont.truetype(font, size); em = f.getlength("0"); tr = r.choice([0, 0, 0, r.uniform(0, .25), r.uniform(0, .7)]) * em
    gap = em * r.choice([.5, .8, 1, 1, 1.5, 2, 3, 5, 8, 12])
    def width(c): return sum(f.getlength(x) + tr for x in c) if tr else f.getlength(c)
    ws = [width(c) for c in cols]; y0, y1 = f.getbbox("Ag0")[1], f.getbbox("Agj,")[3]
    if len(cols) > 1: gap = max(em * .5, min(gap, ((WMAX - 40) * (y1 - y0 + 6) / H - sum(ws)) / (len(cols) - 1)))
    im = Image.new("L", (int(sum(ws) + gap * (len(cols) - 1)) + 14, y1 - y0 + 12), 255); d = ImageDraw.Draw(im); x = 6
    for c, w in zip(cols, ws):
        if tr or morph:
            q = x
            for ch in c:
                if morph: f.paint(im, q, 6 - y0, ch)
                else: d.text((q, 6 - y0), ch, font=f, fill=0)
                q += f.getlength(ch) + tr
        else: d.text((x, 6 - y0), c, font=f, fill=0)
        x += w + gap
    a = np.asarray(im)
    ys, xs = np.nonzero(a < 128); p = [r.randint(0, 6) for _ in range(4)]
    if len(ys): im = im.crop((max(0, xs.min() - p[0]), max(0, ys.min() - p[1]), min(im.width, xs.max() + 1 + p[2]), min(im.height, ys.max() + 1 + p[3])))
    if r.random() < .15:                                   # dot-matrix or worn thermal head: missing rows
        a = np.array(im); a[r.randrange(4)::r.randint(3, 6)] = 255; im = Image.fromarray(a)
    if r.random() < .5: im = im.rotate(r.uniform(-1.8, 1.8), expand=True, fillcolor=255, resample=Image.BILINEAR)
    if r.random() < .5:
        s = r.uniform(.3, .8); im = im.resize((max(4, int(im.width * s)), max(9, int(im.height * s))), Image.BILINEAR)
    w = int(np.clip(round(im.width * H / im.height * r.uniform(.85, 1.15)), 8, WMAX - 8))
    return np.asarray(im.resize((w, H), Image.BILINEAR), np.uint8)


def _job(a):
    seed, n, docs, fs, *pm = a; r = random.Random(seed); r2 = random.Random(seed + 1); mono = [f for f in fs if any(m in Path(f).name.lower() for m in MONO)]
    X = np.full((n, H, WMAX), 255, np.uint8); W = np.zeros(n, np.int16); Y = np.zeros((n, LMAX), np.uint8); L = np.zeros(n, np.uint8)
    for i in range(n):
        while True:
            c = [x.strip() for x in parts(r, docs)]; t = " ".join(c)
            if 0 < len(t) <= 30 and all(ch in STOI for ch in t): break
        font, mo = r.choice(mono if mono and r.random() < .5 else fs), None
        if pm and r2.random() < pm[0]:                      # morph.py: the second parent comes from its own dice, so texts do not change
            from morph import Morph
            other = r2.choice(mono if mono and r2.random() < .5 else fs); mo = lambda size: Morph(r2, font, other, size)
        im = render(r, c, font, mo)
        X[i, :, :im.shape[1]] = im; W[i] = im.shape[1]; Y[i, :len(t)] = [STOI[ch] for ch in t]; L[i] = len(t)
    return X, W, Y, L


if __name__ == "__main__":
    n = int(sys.argv[1]); docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs)
    docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]; k = 1000
    with Pool(12) as p: out = p.map(_job, [(5 * 10 ** 6 + i, k, docs, fs) for i in range(n // k)], chunksize=1)
    out = {q: np.concatenate([o[j] for o in out]) for j, q in enumerate("XWYL")}; np.savez(D / "rcpt.npz", **out)
    from data import CHARS
    sh = np.concatenate([np.concatenate([out["X"][i], np.full((3, WMAX), 0, np.uint8)]) for i in range(24)]); Image.fromarray(sh).save("rcpt_sample.png")
    for i in range(24): print("".join(CHARS[c - 1] for c in out["Y"][i, :out["L"][i]]))
    print("DONE", n, "mean width", out["W"].mean())
