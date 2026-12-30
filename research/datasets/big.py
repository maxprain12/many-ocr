"""H139, week two (29-12, asked by the owner: "more training time and a bigger dataset"). Builds the bigger set; long.py trains on it.

  python tools/run.py big read                  (.venv)      wildbig_raw/LO.npz: the 6,024 photographs (its page says 12.6K, the file holds 6,024) of CORU / ReceiptSense Receipt/train.zip (CC BY 4.0), never used before, cut by OUR
                                                   detector and read by the jury of many-ocr-11 (wild.py, same code)
  python tools/run.py big readpt                (.venv)      wildpt_raw/LO.npz: the same with the Portuguese invoices and receipts of Cruz & Castelli (zenodo.org/records/7213544 and 6371710, CC BY 4.0): decimal commas
  python tools/run.py big second                (.venv-ref)  wildbig_out/LO.json: a second opinion on every cut, PP-OCRv6 small (Apache 2.0), as in outside.py
  python tools/run.py big texts                 (.venv)      data/corpus2.json: 80,000 more Wikipedia pieces, half Spanish (texts only, to draw lines with)
  python tools/run.py big build                 (.venv)      data/wbig.npz and data/wpt.npz: the lines where both opinions differ in less than 15 % of the letters (rule of arXiv 2611.38018)
  python tools/run.py big draw N REPO           (.venv)      data/gbig.npz: N new drawn lines, Google typefaces, corpus2
The archive is read in place, never unpacked, and none of its pictures is published here. The dataset's own annotations are not used.
Left out on purpose: pixparse idl-wds and pdfa-eng-wds (their pages name no licence that lets us train and publish), TextOCR (H121: it made the reader worse)."""
import json, random, re, sys, zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; RAWOUT = ROOT / "wildbig_raw"; SEC = ROOT / "wildbig_out"; ZIP = "receipt_train.zip"; STEP = 20; FAR, CAP = .15, 80
SETS = {"wbig": (("receipt_train.zip",), RAWOUT, SEC), "wpt": (("../pt-raw/a.zip", "../pt-raw/b.zip"), ROOT / "wildpt_raw", ROOT / "wildpt_out")}


def names(k="wbig"):
    import wild
    o = [(z, n) for z in SETS[k][0] for n in sorted(zipfile.ZipFile(wild.RAW / z).namelist()) if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [o[i] for i in np.random.default_rng(0).permutation(len(o))]


NAMES = None


def rjob(a):
    global NAMES
    import wild
    k, a = a
    if NAMES is None: NAMES = names(k)
    wild.names = lambda: NAMES; wild.Z, wild.OUT = SETS[k][:2]
    try: return wild.job(a)
    except Exception as e: print("chunk", a, repr(e)[:200], flush=True); return 0


def sjob(a):
    f, d = a; o = d / (f.stem + ".json")
    if o.exists(): return 0
    import outside
    R = outside.job(f); o.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); return len(R)


def texts():
    """two whole files of wikimedia/wikipedia (one per language), pieces taken at random"""
    import pyarrow.parquet as pq
    from data import D, clean
    o, r = [], random.Random(29)
    for lang in ("es", "en"):
        t = pq.read_table(ROOT.parent / f"wiki/{lang}.parquet", columns=["text"])["text"]
        for i in r.sample(range(len(t)), 40_000):
            v = t[i].as_py(); k = r.randrange(max(1, len(v) - 1500)); v = clean(v[k:k + 1500].partition(" ")[2])
            if len(v) > 200: o.append(v)
    (D / "corpus2.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8"); print("TEXTSDONE", len(o))


def ours(p):
    """the second opinion in our alphabet, or None if it saw a letter we cannot write: a line must never teach that such a letter is a blank"""
    from data import STOI, clean
    p = "".join(chr(ord(c) - 0xFEE0) if "\uff01" <= c <= "\uff5e" else c for c in p)
    return clean(p) if all(c in STOI or c.isspace() or c in "\u201c\u201d\u00ab\u00bb\u2019\u2018\u2013\u2014" for c in p) else None


def build(name="wbig"):
    RAWOUT, SEC = SETS[name][1:]
    from rapidfuzz.distance import Levenshtein as Lv
    from data import D, LMAX, STOI
    from outside import SURE, blend
    from wild import fine
    bare = lambda t: t.replace(" ", ""); c, seen, X, W, T = Counter(), Counter(), [], [], []; photos = set()
    F = sorted(RAWOUT.glob("*.npz"), key=lambda f: int(f.stem)); F = [F[i] for i in np.random.default_rng(1).permutation(len(F))]; show = []
    for f in F:
        z = np.load(f, allow_pickle=True); R = json.loads((SEC / (f.stem + ".json")).read_text(encoding="utf-8")); assert len(R) == len(z["T"]), f
        x_, w_ = z["X"], z["W"]
        for i, (t, (p, s)) in enumerate(zip(z["T"], R)):
            j, conf = t[1], t[2]; p = ours(p); c["cut"] += 1
            if not (fine(j) and p): c["cannot be written"] += 1; continue
            if conf <= -.2: c["the jury does not trust it"] += 1; continue
            d = Lv.normalized_distance(bare(j).lower(), bare(p).lower())
            if d > FAR: c["opinions far apart"] += 1; continue
            y = j
            if bare(p) != bare(j):
                u = blend(j, p)
                if s >= SURE and fine(u): y = u; c["second opinion names it"] += 1
                else: c["jury names it"] += 1
            else: c["same letters"] += 1
            if w_[i] < 4 * len(y) or len(y) > LMAX: c["shape"] += 1; continue
            if seen[y] >= CAP: c["too common already"] += 1; continue
            seen[y] += 1; photos.add(t[0]); X.append(x_[i]); W.append(w_[i]); T.append(y)
            if bare(p) != bare(j) and len(show) < 24 and i % 7 == 0: show.append((x_[i], w_[i], j, y))
    Y = np.zeros((len(T), LMAX), np.uint8)
    for a, t in enumerate(T): Y[a, :len(t)] = [STOI[ch] for ch in t]
    np.savez(D / f"{name}.npz", X=np.stack(X), W=np.array(W, np.int16), Y=Y, L=np.array([len(t) for t in T], np.uint8))
    print(dict(c)); print("lines", len(T), "photos", len(photos), "different texts", len(seen))
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype("arial.ttf", 15); im = Image.new("RGB", (1500, 24 * 36), "white"); d = ImageDraw.Draw(im); r = np.random.default_rng(3)
    for y, i in enumerate(r.choice(len(T), 24, False)): im.paste(Image.fromarray(X[i][:, :min(380, W[i])]), (0, 36 * y)); d.text((386, 36 * y + 8), T[i][:44], fill="black", font=f)
    for y, (x, w, j, u) in enumerate(show): im.paste(Image.fromarray(x[:, :min(380, w)]), (750, 36 * y)); d.text((1136, 36 * y), j[:44], fill="gray", font=f); d.text((1136, 36 * y + 16), u[:44], fill="black", font=f)
    im.save(f"{name}_sheet.png"); print("BIGBUILD")


def draw(n, repo):
    from PIL import Image
    from data import CHARS, D, fonts
    from gfonts import cover, meta
    from hard import drawn
    docs = json.loads((D / "corpus2.json").read_text(encoding="utf-8")); fs = fonts(); r = random.Random(7); r.shuffle(fs); fs = fs[max(6, len(fs) // 8):]; M = meta(repo); G = {}; k = 500
    # every job travels with its own 400 documents: sending the whole corpus a thousand times would cost more than drawing
    with Pool(12) as p:
        for f in p.map(cover, sorted(str(f) for f in Path(repo).glob("*/*/*.ttf")), chunksize=20):
            if f and (c := M.get(Path(f[0]).parent.relative_to(repo).as_posix())): G.setdefault("SERIF" if c == "SLAB_SERIF" else c, []).append(f)
        Wn = {"all": fs, "mono": fs}; X = np.zeros((n // k * k, 32, 384), np.uint8); W, Y, L = [], [], []
        for j, (x, w, y, l) in enumerate(p.imap(drawn, ((95 * 10 ** 6 + 10 * i, k, random.Random(i).sample(docs, 400), G, Wn) for i in range(n // k)))):
            X[j * k:j * k + k] = x; W.append(w); Y.append(y); L.append(l)
            if j % 100 == 0: print(j * k, flush=True)
    W, Y, L = map(np.concatenate, (W, Y, L)); np.savez(D / "gbig.npz", X=X, W=W, Y=Y, L=L); Image.fromarray(X[::n // 40][:40].reshape(-1, 384)).save("gbig_sample.png")
    print("different texts", len({bytes(y) for y in Y})); print("DRAWDONE", len(L))


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("read", "readpt"):
        k = "wpt" if what == "readpt" else "wbig"; SETS[k][1].mkdir(exist_ok=True); n = len(names(k)); n = min(n, int(sys.argv[2])) if len(sys.argv) > 2 else n; print("photos", n, flush=True)
        with Pool(12) as p:
            t = 0
            for q, v in enumerate(p.imap_unordered(rjob, [(k, (i, min(i + STEP, n))) for i in range(0, n, STEP)])):
                t += v
                if q % 25 == 0: print(q * STEP, "photos", t, "lines", flush=True)
        print("BIGREAD", t)
    elif what == "second":
        [v[2].mkdir(exist_ok=True) for v in SETS.values()]; F = [(f, v[2]) for v in SETS.values() for f in sorted(v[1].glob("*.npz"), key=lambda f: int(f.stem))]
        with Pool(16) as p: print("BIGSECOND", sum(p.imap_unordered(sjob, F)))
    elif what == "texts": texts()
    elif what == "build": build(); build("wpt")
    else: draw(int(sys.argv[2]), sys.argv[3])
