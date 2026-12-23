"""many-ocr-05: read once; if the reading is not certain, look again at the same line, wider and with its contrast stretched, and keep
the more certain of the two readings. Same weights both times, nothing to train. Width and threshold come from reread_seq.py (validation)."""
import numpy as np
from PIL import Image

from bench import text

WIDER, SURE = 1.25, -.06


def certainty(lg):
    """Mean log-probability of the winning label, over the frames that are not surely empty."""
    m = lg.max(-1, keepdims=True); p = 1 / np.exp(lg - m).sum(-1); a = lg.argmax(-1); k = (a > 0) | (p < .98)
    return a, float(np.log(np.maximum(p, 1e-6))[k].sum() / max(1, k.sum()))


def wider(x, f=WIDER):
    """x = 1,1,32,W in -1..1, as given to the reader."""
    w = max(16, round(x.shape[3] * f / 8) * 8); lo, hi = x.min(), x.max()
    y = np.asarray(Image.fromarray(x[0, 0]).resize((w, 32), Image.BILINEAR), np.float32)
    return ((y - lo) / max(hi - lo, 16 / 255) * 2 - 1)[None, None].astype(np.float32)


class Relook:
    def __init__(s, reader, sure=SURE, second=None): s.r, s.r2, s.sure, s.calls = reader, second or reader, sure, 0      # second: another reader for the second look

    def __call__(s, x):
        a, c = certainty(s.r.run(None, {"x": x})[1][0])
        if c < s.sure:
            s.calls += 1; b, d = certainty(s.r2.run(None, {"x": wider(x)})[1][0])
            if d > c: a = b
        return text(a)
