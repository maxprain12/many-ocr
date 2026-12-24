"""many-ocr in one file of plain NumPy, ONNX Runtime and OpenCV: photo or scan in, lines of text out. No PyTorch, no network, no GPU.

These are the same steps, weights and thresholds that were measured in the research scripts (detect.py, correct.py, slots.py, juror.py, team.py);
tests/test_same.py checks that both give the same text.

  fast      many-ocr-12: one small reader, a bigger one only when it doubts, a corrector for the doubtful letters
  accurate  many-ocr-16: two such readings of two cuts of the line; if they differ, two more by readers that also studied shaken and blurred photos, and a vote letter by letter
"""
import math
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein as Lv

MODELS = Path(__file__).resolve().parent / "models"
CHARS = string.digits + string.ascii_letters + string.punctuation + " " + "áéíóúüñÁÉÍÓÚÜÑ¿¡ºª€çÇ"
STOI = {c: i + 1 for i, c in enumerate(CHARS)}
NCLS = len(CHARS) + 1; MASK, NL = NCLS, NCLS + 1
SURE, LT, DROP = -.06, np.log(.9), -.2                  # second look below SURE; a letter is doubtful below LT; a line below DROP is not printed
SHR, LONG, WLIM = .22, 1280, 960
# small and big reader of the first cut, of the second cut; correctors
FAST = ("read_a", "big_a", "fix_a"); JURY = (("read_a", "big_a", "fix_a", 0), ("read_c", "big_b", "fix_b", 1), ("read_b", "big_a", "fix_a", 0), ("read_d", "big_b", "fix_b", 1))
CUTS = ((-.08, -.08), (-.12, 0.))


@dataclass
class Line:
    text: str
    confidence: float                                   # 0..1, geometric mean over the letters; not a calibrated probability
    box: list                                           # four corners, pixels of the picture as given
    row: int = 0


@dataclass
class Page:
    lines: list = field(default_factory=list)           # in reading order
    doubtful: list = field(default_factory=list)        # found but not printed: too uncertain
    size: tuple = (0, 0)
    turned: int = 0                                     # degrees the picture was turned before reading (0, 90, 180, 270)

    @property
    def text(s):
        """Printed rows: what sits on one row of the paper goes in one row of text."""
        out = {}
        for l in s.lines: out.setdefault(l.row, []).append(l.text)
        return "\n".join("  ".join(v) for _, v in sorted(out.items()))

    def to_dict(s):
        d = lambda l: dict(text=l.text, confidence=round(l.confidence, 3), box=[[round(float(v), 1) for v in p] for p in l.box], row=l.row)
        return dict(width=s.size[0], height=s.size[1], turned=s.turned, text=s.text, lines=[d(l) for l in s.lines], doubtful=[d(l) for l in s.doubtful])


# ---------------------------------------------------------------- finding the lines
def detect(net, g, thr=.4, keep=.55):
    H, W = g.shape; z = min(LONG / max(H, W), 2.); h, w = (max(32, round(k * z / 32) * 32) for k in (H, W))
    x = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR).astype(np.float32)
    l = net.run(None, {"x": ((x / 255 - .5) * 4)[None, None]})[0][0]; b = (l > math.log(thr / (1 - thr))).astype(np.uint8); out = []
    k, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=4)
    for i in range(1, k):
        x0, y0, a, c, n = st[i]
        if n < 6: continue
        v = lab[y0:y0 + c, x0:x0 + a] == i
        if (1 / (1 + np.exp(-l[y0:y0 + c, x0:x0 + a][v]))).mean() < keep: continue
        yy, xx = np.nonzero(v); (cx, cy), (rw, rh), t = cv2.minAreaRect(np.stack([xx, yy], 1).astype(np.float32)); rw += 1; rh += 1
        if t > 45: rw, rh, t = rh, rw, t - 90
        if t < -45: rw, rh, t = rh, rw, t + 90
        d = rh * SHR / (1 - 2 * SHR); c0, s0 = math.cos(math.radians(t)), math.sin(math.radians(t)); hw, hh = rw / 2 + d, rh / 2 + d
        q = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]) @ np.array([[c0, s0], [-s0, c0]]) + [cx + x0 + .5, cy + y0 + .5]
        out.append(q * [2 * W / w, 2 * H / h])
    return np.array(sorted(out, key=lambda q: q[:, 1].mean()), np.float32).reshape(-1, 4, 2)


def cut(g, q, top, bottom):
    """One box straightened into a horizontal strip, trimmed (< 0) by a fraction of its height at the top and at the bottom."""
    v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; q = q + np.stack([-v * top, -v * top, v * bottom, v * bottom])
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))); h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 6 or h < 6: return None
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    a = cv2.warpPerspective(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    w = int(np.clip(round(w * 32 / h), 8, WLIM - 24)); x = np.asarray(Image.fromarray(a).resize((w, 32), Image.BILINEAR), np.float32) / 127.5 - 1
    o = np.full((1, 1, 32, (w + 16 + 7) // 8 * 8), np.float32(np.median(x[:, [0, -1]])), np.float32); o[0, 0, :, :w] = x
    return o


def rows(B):
    """Row number of every box: boxes that overlap along the slant of the page share a row."""
    if not len(B): return []
    u = B[:, 1] - B[:, 0]; k = float(np.median(u[:, 1] / np.maximum(np.abs(u[:, 0]), 1e-3) * np.sign(u[:, 0]))) if len(B) > 2 else 0.
    c = B.mean(1); y = c[:, 1] - k * c[:, 0]; h = np.linalg.norm(B[:, 3] - B[:, 0], axis=1); R = []
    for i in np.argsort(y):
        r = R[-1] if R else None
        if r and y[i] - np.mean([y[j] for j in r]) < .45 * min(h[i], np.median([h[j] for j in r])) and not any(min(B[i, :, 0].max(), B[j, :, 0].max()) - max(B[i, :, 0].min(), B[j, :, 0].min()) > .3 * min(np.ptp(B[i, :, 0]), np.ptp(B[j, :, 0])) for j in r): r.append(i)
        else: R.append([i])
    o = [0] * len(B)
    for n, r in enumerate(R):
        for i in r: o[i] = n
    return o


# ---------------------------------------------------------------- reading one line
def wider(x, f=1.25):
    w = max(16, round(x.shape[3] * f / 8) * 8); lo, hi = x.min(), x.max(); y = np.asarray(Image.fromarray(x[0, 0]).resize((w, 32), Image.BILINEAR), np.float32)
    return ((y - lo) / max(hi - lo, 16 / 255) * 2 - 1)[None, None].astype(np.float32)


def soft(l):
    p = np.exp(l - l.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True); a = p.argmax(-1); q = p.max(-1); lp = np.log(np.maximum(q, 1e-6)); k = (a > 0) | (q < .98)
    return p, (a, lp, float(lp[k].sum() / max(1, k.sum())))


def pool(h, p, s, e):
    v = p[s:e].max(0); v[0] = p[s:e, 0].min(); return h[s:e].mean(0), v / max(v.sum(), 1e-6)


def runs(a):
    e = np.flatnonzero(np.diff(a)) + 1; b = np.concatenate([[0], e]); e = np.concatenate([e, [len(a)]])
    return [(int(a[i]), int(i), int(j)) for i, j in zip(b, e) if a[i] > 0]


def align(f, g):
    """Both readings as slots: [letter of f, letter of g, winner, doubtful, frames of f, frames of g], with empty slots around every doubt."""
    A = runs(f[0]); T = len(f[0]); pa = [f[1][s:e].max() for _, s, e in A]; S = []
    gap = lambda R, i, T: (min(max(0, (R[i - 1][2] if i else 0) - 1), T - 1), min(T, (R[i][1] if i < len(R) else T) + 1))
    if g is None: S = [[c, c, c, pa[k] < LT, (s, e), None] for k, (c, s, e) in enumerate(A)]
    else:
        B = runs(g[0]); U = len(g[0]); pb = [g[1][s:e].max() for _, s, e in B]

        def sure(r, R, i, j):
            lo = R[i - 1][2] if i else 0; hi = R[j][1] if j < len(R) else len(r[1]); v = r[1][lo:hi]
            if not len(v): return 0.
            k = (r[0][lo:hi] > 0) | (v < np.log(.98)); return float(v[k].mean()) if k.any() else 0.
        for o in Lv.opcodes([x[0] for x in A], [x[0] for x in B]):
            i, j, k, l = o.src_start, o.src_end, o.dest_start, o.dest_end; eq = o.tag == "equal"; win = eq or not sure(g, B, k, l) + g[2] > sure(f, A, i, j) + f[2]
            for q in range(max(j - i, l - k)):
                x, y = i + q < j, k + q < l; a = A[i + q][0] if x else 0; b = B[k + q][0] if y else 0
                S.append([a, b, a if win else b, not eq or min(pa[i + q], pb[k + q]) < LT, A[i + q][1:] if x else gap(A, j, T), B[k + q][1:] if y else gap(B, l, U)])
    out = []
    for q, s in enumerate(S):
        if s[3] or (q and S[q - 1][3]):
            p = S[q - 1] if q else None; mid = lambda z, T: (max(0, (p[z][1] if p else 0) - 1), max(1, min(T, s[z][0] + 1)))
            fr = [mid(4, T), mid(5, len(g[0])) if g else None]; out.append([0, 0, 0, True] + [(min(v), max(max(v), min(v) + 1)) if v else None for v in fr])
        out.append(s)
    if S and S[-1][3]: s = S[-1]; out.append([0, 0, 0, True, (min(s[4][1], T - 1), min(s[4][1] + 3, T)), (min(s[5][1], len(g[0]) - 1), min(s[5][1] + 3, len(g[0]))) if g else None])
    return out


class Once:
    """A network that remembers its last line: two members of the jury share it and it runs once."""
    def __init__(s, r): s.r, s.k, s.v = r, None, None

    def run(s, o, d):
        k = d["x"].tobytes()
        if k != s.k: s.v = s.r.run(o, d); s.k = k
        return s.v


class Member:
    def __init__(s, small, big, fix): s.r, s.r2, s.net = small, big, fix

    def __call__(s, x):
        """-> text, certainty of the line (mean log-probability), probability of each letter"""
        h1, l1 = s.r.run(None, {"x": x}); h1 = h1[0]; p1, f = soft(l1[0]); g = None; conf = f[2]
        if f[2] < SURE: h2, l2 = s.r2.run(None, {"x": wider(x)}); h2 = h2[0]; p2, g = soft(l2[0]); conf = max(f[2], g[2])
        S = align(f, g); w = [q[2] for q in S]; pr = [1.] * len(w); D = [i for i, q in enumerate(S) if q[3]]
        if D:
            T = len(S) + 1; d1 = h1.shape[1]; df = s.net.get_inputs()[3].shape[2]; abw = np.full((1, T, 3), NL, np.int64); abw[0, :-1] = [q[:3] for q in S]; d = np.zeros((1, T), np.int64); d[0, D] = 1
            F, P, R = np.zeros((1, T, df), np.float32), np.zeros((1, T, NCLS), np.float32), np.zeros((1, T, NCLS), np.float32)
            for i in D:
                F[0, i, :d1], v = pool(h1, p1, *S[i][4])
                if g is not None: F[0, i, d1:], u = pool(h2, p2, *S[i][5]); v = (v + u) / 2
                P[0, i] = v; r = np.log(np.maximum(v, 1e-4)); r[w[i]] = r.max() + .5; R[0, i] = r
            z = abw[0, :, 2].copy(); z[D] = MASK
            y = s.net.run(None, {"state": z[None], "abw": abw, "d": d, "feat": F, "prob": P, "prior": R})[0][0, D]; q = np.exp(y - y.max(-1, keepdims=True)); q = 1 / q.sum(-1)
            for i, a, v in zip(D, y.argmax(-1), q): w[i] = int(a); pr[i] = float(v)
        k = [(CHARS[c - 1], p) for c, p in zip(w, pr) if 0 < c < NCLS]
        while k and k[0][0] == " ": k.pop(0)
        while k and k[-1][0] == " ": k.pop()
        return "".join(c for c, _ in k), float(conf), [p for _, p in k]


def settle(L):
    """[(text, certainty)] -> the text closest to all, and its certainty minus the mean disagreement."""
    if len({t for t, _ in L}) == 1: return L[0][0], max(q for _, q in L)
    w = [np.exp(3 * q) for _, q in L]; t = min((sum(b * Lv.distance(t, u) for b, (u, _) in zip(w, L)), -q, t) for t, q in L)[2]
    return t, max(q for _, q in L) - float(np.mean([Lv.normalized_distance(t, u) for u, _ in L]))


def vote(L):
    """Every place where the four readings clash goes to the letter with most evidence."""
    w, _ = settle([m[:2] for m in L]); n = len(w); at = [[None] * n for _ in L]; ins = [[[] for _ in range(n + 1)] for _ in L]
    for j, (t, _, p) in enumerate(L):
        for o in Lv.opcodes(w, t):
            for k in range(o.dest_end - o.dest_start):
                v = (t[o.dest_start + k], p[o.dest_start + k])
                if o.tag in ("equal", "replace") and k < o.src_end - o.src_start: at[j][o.src_start + k] = v
                else: ins[j][o.src_end].append(v)
    out = []; W = [math.exp(3 * max(m[1], -3)) for m in L]; no = ("", 1.)

    def best(v, own):
        if len({a for a, _ in v}) == 1: return own
        s = {}
        for (a, b), q in zip(v, W): s[a] = s.get(a, 0) + b * q
        return max(s, key=s.get)
    for i in range(n + 1):
        for k in range(max(len(x[i]) for x in ins)): out.append(best([x[i][k] if k < len(x[i]) else no for x in ins], ""))
        if i < n: out.append(best([x[i] or no for x in at], w[i]))
    return "".join(out).strip()


# ---------------------------------------------------------------- the reader of whole pages
def picture(src):
    """Path, bytes-like file, PIL image or array (grey or RGB) -> grey array, upright according to its EXIF mark."""
    if isinstance(src, np.ndarray): im = Image.fromarray(src)
    elif isinstance(src, Image.Image): im = src
    else: im = Image.open(src)
    im = ImageOps.exif_transpose(im)
    if im.mode[0] in "IF":                              # 16 and 32 bits per pixel: scanners; Pillow would cut them at 255
        a = np.asarray(im, np.float32); lo, hi = (0, 65535) if im.mode.startswith("I;16") else (float(a.min()), float(a.max())); return ((a - lo) * (255 / max(hi - lo, 1e-6))).clip(0, 255).astype(np.uint8)
    if im.mode in ("RGBA", "LA", "P"): im = im.convert("RGBA"); b = Image.new("RGBA", im.size, "white"); im = Image.alpha_composite(b, im)
    return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2GRAY)


def lamp(g):
    """Only for pictures with no light part at all: stretch the greys. Normal ones pass untouched (stretching them all costs accuracy)."""
    hi = float(np.percentile(g[::4, ::4], 99))
    if hi >= 110: return g
    lo = float(np.percentile(g[::4, ::4], 1)); return ((cv2.GaussianBlur(g, (0, 0), .8).astype(np.float32) - lo) * (235 / max(hi - lo, 12))).clip(0, 255).astype(np.uint8)


CENTS = re.compile(r"(?<![\d.,:/-])(\d{1,3}(?:[.,]\d{3})*|\d+)([.,])(\d\d)(?![\d.,:/%-]|\s?%)")


def decimals(T, how="auto"):
    """A receipt writes its cents in one way. how: "auto" follows the clear majority (three to one, five amounts or more), "," or "." is an order, None nothing.
    Only amounts with exactly two decimals are touched; the thousands mark, if there is one, becomes the other sign."""
    if how == "auto":
        n = Counter(m[1] for t in T for m in CENTS.findall(t)); c = n.most_common(1)
        if not c or sum(n.values()) < 5 or c[0][1] < .75 * sum(n.values()): return T
        how = c[0][0]
    if how not in (",", "."): return T
    return [CENTS.sub(lambda m: m[1].translate({44: ".", 46: "."} if how == "," else {44: ",", 46: ","}) + how + m[3], t) for t in T]


class Reader:
    """Reader("fast") or Reader("accurate"). Reader().read("ticket.jpg").text"""
    def __init__(s, mode="fast", threads=1, turn=True, decimal="auto", models=MODELS):
        if mode not in ("fast", "accurate"): raise ValueError("mode is 'fast' or 'accurate'")
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; S = {}

        def get(n, once=False):
            if n not in S: r = ort.InferenceSession(str(Path(models) / f"{n}.onnx"), o, providers=["CPUExecutionProvider"]); S[n] = Once(r) if once else r
            return S[n]
        s.mode, s.turn, s.decimal, s.det = mode, turn, decimal, get("lines")
        s.m = [Member(get(a), get(b, True), get(c)) for a, b, c, *_ in (JURY if mode == "accurate" else (FAST,))]

    def line(s, g, box):
        """-> text and certainty of one box, or None if it is too small"""
        X = [cut(g, box, *c) for c in CUTS[:1 + (s.mode == "accurate")]]
        if X[0] is None: return None
        L = [s.m[0](X[0])]
        if s.mode == "accurate" and X[1] is not None:
            L.append(s.m[1](X[1]))
            if L[0][0] != L[1][0]: L += [s.m[2](X[0]), s.m[3](X[1])]
        t, c = settle([m[:2] for m in L]); return (vote(L) if len(L) == 4 else t), c

    def upright(s, g, B):
        """Quarter turns the picture needs: the turn whose eight longest boxes read as most text, surely. A picture that reads well as it is
        costs eight readings; only the others are tried on their four sides."""
        if len(B) < 3: return 0, B
        P = []
        for k in (0, 2, 1, 3):
            a = np.ascontiguousarray(np.rot90(g, k)) if k else g; b = detect(s.det, a) if k else B; v = []
            for q in sorted(b, key=lambda q: -np.linalg.norm(q[1] - q[0]))[:8]:
                x = cut(a, q, *CUTS[0])
                if x is not None: _, (t, _, c) = soft(s.m[0].r.run(None, {"x": x})[1][0]); v.append((len(runs(t)), c))
            n, c = np.median(v, 0) if v else (0, -9.); P.append((min(n, 12) * math.exp(6 * c) * (1.3 if k == 0 else 1), k, b))
            if k == 0 and n >= 6 and c > -.12: break
        _, k, b = max(P, key=lambda p: p[0]); return k, b

    def read(s, src):
        g = lamp(picture(src)); H, W = g.shape; B = detect(s.det, g); k = 0
        if s.turn: k, B = s.upright(g, B)
        a = np.ascontiguousarray(np.rot90(g, k)) if k else g; p = Page(size=(W, H), turned=k * 90)
        for q in B:
            r = s.line(a, q)
            if r is None or not r[0]: continue
            (p.lines if r[1] > DROP else p.doubtful).append(Line(r[0], float(min(1., np.exp(r[1]))), q))
        for l, t in zip(p.lines, decimals([l.text for l in p.lines], s.decimal)): l.text = t
        R = rows(np.array([l.box for l in p.lines], np.float32).reshape(-1, 4, 2))
        for l, n in zip(p.lines, R): l.row = n
        p.lines.sort(key=lambda l: (l.row, l.box[:, 0].min()))
        for l in p.lines + p.doubtful: l.box = back(l.box, k, W, H).tolist()
        return p


def back(q, k, W, H):
    """Corners from the turned picture (np.rot90, k quarter turns) to the original one of W x H."""
    x, y = q[:, 0], q[:, 1]
    return np.stack([(x, y), (W - y, x), (W - x, H - y), (y, H - x)][k], 1)
