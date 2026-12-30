"""many-ocr-05: read once; if the reading is not certain, look again at the same line, wider and with its contrast stretched, and keep
the more certain of the two readings. Same weights both times, nothing to train. Width and threshold come from reread_seq.py (validation)."""
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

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


def frames(lg):
    m = lg.max(-1, keepdims=True); p = 1 / np.exp(lg - m).sum(-1); a = lg.argmax(-1); k = (a > 0) | (p < .98); v = np.log(np.maximum(p, 1e-6))
    return a, v, k, float(v[k].sum() / max(1, k.sum()))


def runs(a):
    e = np.flatnonzero(np.diff(a)) + 1; b = np.concatenate([[0], e]); e = np.concatenate([e, [len(a)]])
    return [(int(a[i]), i, j) for i, j in zip(b.tolist(), e.tolist()) if a[i] > 0]


def vote(f, g):
    """many-ocr-07 (H20): both readings are aligned and every clash is settled on its own, by the certainty over its frames plus that of the line."""
    A, B = runs(f[0]), runs(g[0]); out = []
    def sure(r, R, i, j):
        lo = R[i - 1][2] if i else 0; hi = R[j][1] if j < len(R) else len(r[0]); k = r[2][lo:hi]
        return (float(r[1][lo:hi][k].mean()) if k.any() else 0.) + r[3]
    for o in Levenshtein.opcodes([x[0] for x in A], [x[0] for x in B]):
        q = A[o.src_start:o.src_end]
        if o.tag != "equal" and sure(g, B, o.dest_start, o.dest_end) > sure(f, A, o.src_start, o.src_end): q = B[o.dest_start:o.dest_end]
        out += [x[0] for x in q]
    z = np.zeros(2 * len(out), int); z[::2] = out; return z


class Relook:
    def __init__(s, reader, sure=SURE, second=None, letters=False): s.r, s.r2, s.sure, s.letters, s.calls = reader, second or reader, sure, letters, 0      # second: another reader for the second look

    def __call__(s, x):
        l = s.r.run(None, {"x": x})[1][0]; a, c = certainty(l)
        if c < s.sure:
            s.calls += 1; m = s.r2.run(None, {"x": wider(x)})[1][0]
            if s.letters: return text(vote(frames(l), frames(m)))
            b, d = certainty(m)
            if d > c: a = b
        return text(a)
