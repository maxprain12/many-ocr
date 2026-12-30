"""H4 and H113: study what you fail. gfonts.py draws lines faster than a reader studies them, so the reader can choose. A pool of new lines (Google typefaces, texts of
gfonts.py, other dice) is read once, clean, by a reader that never saw it (gx_10).
  python tools/run.py hard build N REPO [NAME]     data/ghard.npz  44,009 of its 100,000 lines are ones the reader got wrong by one or two letters, the rest are drawn at random from the pool
                                         data/gmore.npz  the control: the same number of lines, all at random from the same pool
Left out of the failures: I, l and | for each other, and capitals for the same small letter: in many typefaces they are the same drawing, and the label teaches nothing.
No WildReceipt, CORD or SROIE line takes part in the choice.
Written before looking (24-12). gh = the recipe of gx (comma, pbox, gface, wild) + ghard; gm = the same + gmore. Two seeds each, the small reader alone.
DECIDES: gh - gm on WildReceipt training list ("found", wildread.py, 423 pictures) at 2 standard errors. ADOPT: gh - gx at 3 there and at least -0.3 on the 800 CORD receipts.
gm - gx only tells what 100,000 more lines are worth.
Same queue, the big reader with the sources of gx (gx_b, gx_b1: two seeds) against the published big one (pb_b): USEFUL at 3 on the 423 pictures. And the fast mode of the
package with gx_10 and gx_b, its corrector untouched (models_x/gx): it goes on to the other 844 pictures of that list only if srd, CORD 800, SROIE and wear2 are all at least -0.3."""
import random, sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

from data import CHARS, D, H, LMAX, WMAX, corpus, fonts
from gfonts import cover, job, meta

TWIN = set("Il|")


def drawn(a):
    X, _, W, _, Y, L = job(a); return X, W, Y, L


def fail(t, p):
    """-> the swaps, if the reader is wrong by one or two letters and the drawing can tell them apart"""
    from rapidfuzz.distance import Levenshtein as Lv
    t, p = t.replace(" ", ""), p.replace(" ", ""); O = [(t[o.src_start:o.src_end], p[o.dest_start:o.dest_end]) for o in Lv.opcodes(t, p) if o.tag != "equal"]
    if not 0 < Lv.distance(t, p) <= 2: return None
    same = lambda a, b: len(a) == len(b) and all(x == y or {x, y} <= TWIN or x.lower() == y.lower() for x, y in zip(a, b))
    O = [o for o in O if not same(*o)]; return O or None


def main():
    import torch
    from pathlib import Path
    from model import load_reader
    n, repo = int(sys.argv[2]), sys.argv[3]; name = sys.argv[4] if len(sys.argv) > 4 else ""; docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs)
    docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]; M = meta(repo); G = {}; net = load_reader(D.parent / "ckpt/gx_10.pt", "small").cuda().eval(); K, B, c = [], [], Counter(); m = n * 2 // 11
    pick = set(np.random.default_rng(5).permutation(n)[:m].tolist())                                                      # lines taken at random, chosen before reading any
    with Pool(10) as p:
        for f in p.map(cover, sorted(str(f) for f in Path(repo).glob("*/*/*.ttf")), chunksize=20):
            if f and (k := M.get(Path(f[0]).parent.relative_to(repo).as_posix())): G.setdefault("SERIF" if k == "SLAB_SERIF" else k, []).append(f)
        Wn = {"all": fs, "mono": fs}
        for j, (X, W, Y, L) in enumerate(p.imap(drawn, [(84 * 10 ** 6 + 10 * i, 500, docs, G, Wn) for i in range(n // 500)])):
            with torch.no_grad(), torch.autocast("cuda", torch.float16): t = look(net, torch.from_numpy(X).cuda())
            for i, (q, y, l) in enumerate(zip(t, Y, L)):
                o = fail("".join(CHARS[k - 1] for k in y[:l]), q); g = 500 * j + i; c["read"] += 1; c["wrong"] += bool(o)
                if o: c.update(o)
                if g in pick: B.append((g, X[i], W[i], y, l))
                elif o and len(K) < m // 2: K.append((g, X[i], W[i], y, l))
    h = len(K); B = [B[i] for i in np.random.default_rng(6).permutation(len(B))]; print("POOL", c.pop("read"), "wrong by one or two", c.pop("wrong"), "taken", h, "most common", c.most_common(40))
    for f, S in (("ghard", K + B[:m - h]), ("gmore", B[:m])):
        _, X, W, Y, L = zip(*S); np.savez(D / f"{f}{name}.npz", X=np.stack(X), W=np.array(W, np.int16), Y=np.stack(Y), L=np.array(L, np.uint8)); print(f, len(S))
    from PIL import Image
    Image.fromarray(np.hstack([np.vstack([s[1] for s in S[:24]]) for S in (K, B)])).save("hard_sample.png"); print("HARDDONE")


def look(net, X):
    from bench import text
    x = X[:, None].float(); lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True)
    return [text(v) for v in net((x - lo) / (hi - lo).clamp(min=8) * 2 - 1)[1].argmax(-1).cpu().numpy()]


if __name__ == "__main__": main()
