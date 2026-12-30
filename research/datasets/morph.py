"""Invented typefaces: every line is printed in a font that does not exist, halfway between two real ones.

For each character both fonts give a glyph; the two glyphs are stretched to a common, interpolated box, turned into signed distance
fields, mixed and cut again at zero. Moving the cut makes the stroke thicker or thinner. A small computer has few receipt fonts;
this gives the reader an endless supply of letter shapes. Both parents are always TRAINING fonts.
python tools/run.py morph N -> data/rcpt_morph.npz: the SAME texts, columns, sizes and wear as data/rcpt.npz, only the letter shapes change."""
import random, sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageFont

CAP = 40                                                    # cap height, in px, at which glyphs are mixed


@lru_cache(None)
def face(path):
    f = ImageFont.truetype(path, 100); b = f.getbbox("H", anchor="ls"); return ImageFont.truetype(path, max(8, round(100 * CAP / max(1, b[3] - b[1]))))


@lru_cache(60000)
def glyph(path, ch):
    """Advance, box relative to the baseline, and the cropped picture (255 = ink)."""
    f = face(path); b = f.getbbox(ch, anchor="ls"); w, h = b[2] - b[0], b[3] - b[1]
    if w < 1 or h < 1: return f.getlength(ch), None, None
    m = Image.new("L", (w, h), 0)
    from PIL import ImageDraw
    ImageDraw.Draw(m).text((-b[0], -b[1]), ch, font=f, fill=255, anchor="ls")
    return f.getlength(ch), b, m


@lru_cache(None)
def sq(n): i = np.arange(n, dtype=np.float32); return (i[:, None] - i) ** 2


def edt(m):
    """Exact distance from every pixel to the nearest False one, two separable passes (glyphs are small)."""
    c = np.where(m, np.float32(1e6), np.float32(0)); h, w = m.shape
    c = (sq(h)[:, :, None] + c[None]).min(1); return np.sqrt((c[:, None, :] + sq(w)[None]).min(2))


def sdf(a):
    p = np.pad(a, 4) > 127
    return edt(p) - edt(~p)


class Morph:
    """Looks like an ImageFont to receipts.render, one character at a time."""
    def __init__(s, r, a, b, size):
        s.a, s.b, s.base = a, b, ImageFont.truetype(a, size); q = s.base.getbbox("H", anchor="ls"); s.k = (q[3] - q[1]) / CAP
        s.t, s.fat, s.memo = r.uniform(.15, .85), r.uniform(-1.6, 1.8), {}

    def getbbox(s, t): return s.base.getbbox(t)

    def getlength(s, t): return sum(s.get(c)[0] for c in t)

    def get(s, ch):
        if ch in s.memo: return s.memo[ch]
        (la, ba, ma), (lb, bb, mb) = glyph(s.a, ch), glyph(s.b, ch); t = s.t; adv = ((1 - t) * la + t * lb) * s.k
        if ba is None or bb is None: s.memo[ch] = (adv, None, 0, 0); return s.memo[ch]
        box = [(1 - t) * u + t * v for u, v in zip(ba, bb)]; w, h = max(1, round(box[2] - box[0])), max(1, round(box[3] - box[1]))
        d = [sdf(np.asarray(m.resize((w, h), Image.BILINEAR))) for m in (ma, mb)]
        fat = max(s.fat, -.35 * min(x.max() for x in d))    # never thin a stroke away
        m = Image.fromarray((np.clip((1 - t) * d[0] + t * d[1] + fat + .5, 0, 1) * 255).astype(np.uint8))
        m = m.resize((max(1, round(m.width * s.k)), max(1, round(m.height * s.k))), Image.BOX if s.k < 1 else Image.BILINEAR)
        s.memo[ch] = (adv, m, (box[0] - 4) * s.k, (box[1] - 4) * s.k); return s.memo[ch]

    def paint(s, im, x, y, ch):
        _, m, dx, dy = s.get(ch)
        if m is not None: im.paste(0, (round(x + dx), round(y + s.base.getmetrics()[0] + dy)), m)


def main(n):
    from data import D, corpus, fonts
    import receipts
    docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs)
    docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]; k = 1000
    with Pool(12) as p: out = p.map(receipts._job, [(5 * 10 ** 6 + i, k, docs, fs, .8) for i in range(n // k)], chunksize=1)
    out = {q: np.concatenate([o[j] for o in out]) for j, q in enumerate("XWYL")}
    old = np.load(D / "rcpt.npz"); same = (old["Y"][:n] == out["Y"]).all(1).mean(); print("same texts as rcpt.npz:", same, "of", n)
    np.savez(D / ("rcpt_morph.npz" if n == len(old["L"]) else "rcpt_morph_try.npz"), **out)
    sh = [np.concatenate([old["X"][i], np.zeros((32, 4), np.uint8), out["X"][i]], 1) for i in range(22)]
    Image.fromarray(np.concatenate([np.concatenate([a, np.zeros((3, a.shape[1]), np.uint8)]) for a in sh])).save("morph_sample.png"); print("DONE")


if __name__ == "__main__":
    main(int(sys.argv[1]))
