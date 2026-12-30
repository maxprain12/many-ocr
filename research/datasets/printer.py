"""H98: the dot printer itself. A till prints every letter in a cell of a few dots (12 x 24, 9 x 17), black or nothing, and often at double height or double width.
At double height a letter is a quarter as wide as it is tall: the M loses its valley and is read V, the tail of the comma is two dots. Our synthetic lines
were drawn with smooth typefaces of normal width, so the readers never studied that.
  python tools/run.py printer sample | build N        data/printer.npz and data/printer_ctrl.npz: THE SAME texts, typefaces and wear; the control has no cell, no dots, no stretch
  python tools/run.py printer read OUT NAME...        many-ocr-12 with another small reader (whole numbers), on es, srd, 800 CORD and the validation pages
  python tools/run.py printer show OUT NAME...        F1 and paired differences against the first name
Found by looking at one real Spanish ticket (../es-real, never trained on). Typefaces: open ones, none of those of es_tickets.py, which is a test.
Written before looking (24-12). Two seeds. DECIDES: printer - control on CORD 800 at 2 standard errors. ADOPT: printer - many-ocr-12 at 3 on CORD 800, and srd,
es and SROIE validation none below -0.3."""
import json, random, sys, urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import CHARS, D, H, LMAX, STOI, WMAX, corpus

RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl/"; DIR = D / "printer_fonts"
F = ["nanumgothiccoding/NanumGothicCoding-Regular.ttf", "oxygenmono/OxygenMono-Regular.ttf", "b612mono/B612Mono-Regular.ttf", "dmmono/DMMono-Regular.ttf", "dmmono/DMMono-Medium.ttf", "cutivemono/CutiveMono-Regular.ttf", "novamono/NovaMono.ttf",
     "ptsansnarrow/PT_Sans-Narrow-Web-Regular.ttf", "barlowcondensed/BarlowCondensed-Medium.ttf", "jersey10/Jersey10-Regular.ttf", "sharetech/ShareTech-Regular.ttf", "lekton/Lekton-Regular.ttf"]
CELL = [(12, 24), (12, 24), (9, 17), (10, 24), (8, 16)]
ES = ["Total", "TOTAL", "IVA", "Base imponible", "Importe", "IMPORTE", "PRECIO", "UNID.", "DESCRIPCIÓN", "Artículo", "MESA", "COMENSALES", "Efectivo", "Tarjeta", "Cambio", "ENTREGADO", "MENÚ DEL DÍA", "TOMATE", "MERLUZA", "JAMÓN", "MANZANA", "LIMÓN", "CAMARERO", "NÚMERO", "FECHA", "HORA", "VISA", "GRACIAS POR SU VISITA", "IVA INCLUIDO", "CAÑA", "ACUMULADO", "MAMÁ", "WHISKY", "VINO", "AVDA. MARÍTIMA", "N.I.F.", "Nº", "Dto.", "Vuelva pronto", "MADRID", "MÁLAGA", "MURCIA", "VIGO"]


def spanish(r):
    m = f"{r.choice([r.randint(0, 9), r.randint(0, 99), r.randint(0, 999)])},{r.randrange(100):02d}"; e = r.choice(["", "", " €", "€"]); k = r.random()
    if k < .35: return [m + e]
    if k < .75: return [r.choice(ES) + r.choice(["", "", ":", " :"]), m + e]
    if k < .9: return [str(r.randint(1, 9)), r.choice(ES), m]
    return [r.choice(ES), f"{r.choice([4, 10, 21])}{r.choice(['%', ',00', ',00 %'])}"]


def draw(cols, path, cell, sx, sy, gap, dots):
    """The line on paper. dots: every letter thresholded in its cell and stretched dot by dot; otherwise the same letters, smooth and of their own width."""
    cw, ch = cell; f = ImageFont.truetype(path, 80); a, d = f.getmetrics(); o = []
    for q, c in enumerate(cols):
        if q: o.append(np.zeros((ch * sy, cw * sx * gap) if dots else (96, 40 * gap), np.uint8))
        for x in c:
            w = max(1, int(np.ceil(f.getlength(x)))); m = Image.new("L", (w + 8, a + d), 0); ImageDraw.Draw(m).text((4, 0), x, font=f, fill=255)
            if dots:
                if x == " ": o.append(np.zeros((ch * sy, cw * sx), np.uint8)); continue
                k = (cw - 1) / (w + 8) if w > 34 else (cw - 1) / 48; n = max(1, round((w + 8) * k)); g = np.asarray(m.resize((n, ch), Image.BOX)) > 90; z = np.zeros((ch, cw), bool); p = (cw - n) // 2; z[:, max(0, p):max(0, p) + n] = g[:, :cw]
                o.append((np.kron(z, np.ones((sy, sx), bool)) * 255).astype(np.uint8))
            else: o.append(np.asarray(m.resize((max(1, round((w + 8) * 96 / (a + d))), 96), Image.BILINEAR)))
    return 255 - np.hstack(o)


def line(r, cols, path, dots):
    import cv2
    cell, z = r.choice(CELL), r.random(); sx, sy = (1, 2) if z < .5 else (2, 1) if z < .6 else (1, 1); gap = r.choice([1, 1, 2, 3, 5]); bleed, fade = r.uniform(.35, .8), r.random(); rot, small, ar = r.uniform(-1.5, 1.5), r.uniform(.3, .8), r.uniform(.88, 1.12); p = [r.randint(0, 5) for _ in range(4)]; many = r.random()
    a = draw(cols, path, cell, sx, sy, gap, dots); a = cv2.resize(a, None, fx=3 if dots else 1, fy=3 if dots else 1, interpolation=cv2.INTER_NEAREST); a = cv2.GaussianBlur(a, (0, 0), 1.6 * bleed + .5)             # ink spreads to the next dot
    ys, xs = np.nonzero(a < 128)
    if not len(ys): return None
    im = Image.fromarray(a).crop((max(0, xs.min() - 2 * p[0]), max(0, ys.min() - 2 * p[1]), min(a.shape[1], xs.max() + 1 + 2 * p[2]), min(a.shape[0], ys.max() + 1 + 2 * p[3])))
    if fade < .5: im = im.rotate(rot, expand=True, fillcolor=255, resample=Image.BILINEAR)
    if many < .5: t = max(12, 48 * small); im = im.resize((max(4, int(im.width * t / im.height)), int(t)), Image.BILINEAR)
    w = int(np.clip(round(im.width * H / im.height * ar), 8, 10 ** 6)); return np.asarray(im.resize((w, H), Image.BILINEAR), np.uint8) if w <= WMAX - 8 else None


def job(a):
    from receipts import parts
    seed, n, docs, fs = a; r = random.Random(seed); X = [np.full((n, H, WMAX), 255, np.uint8) for _ in range(2)]; W = np.zeros((2, n), np.int16); Y = np.zeros((n, LMAX), np.uint8); L = np.zeros(n, np.uint8); i = 0
    while i < n:
        c = [x.strip() for x in (spanish(r) if r.random() < .5 else parts(r, docs))]; t = " ".join(c)
        if r.random() < .25: t = t.upper(); c = [x.upper() for x in c]
        if not 0 < len(t) <= 30 or any(ch not in STOI for ch in t): continue
        path, ok = r.choice(fs), None; z = r.random()
        if any(ch not in path[1] for ch in t): continue
        v = [line(random.Random(z), c, path[0], k) for k in (True, False)]
        if v[0] is None or v[1] is None: continue
        for k in (0, 1): X[k][i, :, :v[k].shape[1]] = v[k]; W[k][i] = v[k].shape[1]
        Y[i, :len(t)] = [STOI[ch] for ch in t]; L[i] = len(t); i += 1
    return X[0], X[1], W[0], W[1], Y, L


def faces():
    DIR.mkdir(exist_ok=True); o = []
    for f in F:
        p = DIR / f.split("/")[1]
        if not p.exists():
            try: p.write_bytes(urllib.request.urlopen(RAW + f, timeout=30).read())
            except Exception as e: print("no font", f, e); continue
        t = ImageFont.truetype(str(p), 40); nd = bytes(t.getmask("\uffff")); o.append((str(p), {c for c in CHARS if c == " " or (t.getlength(c) > 0 and bytes(t.getmask(c)) != nd)}))
    print("typefaces", len(o), "without euro", sum("€" not in s for _, s in o)); return o


def read(a):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    names, s, lo = a; R = {n: Reader("fast", models=n) for n in names}
    if s in ("srd", "es"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], s) for f, h, im in pictures(s, lo, "as it is")]
    elif s == "big":
        import cordbig; P = [(im, w, "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(im, y["words"], k) for k, im, y in pages("val")[lo:lo + 20]]
    return [dict(set=k, words=w, read={n: [l.text for l in r.read(im).lines] for n, r in R.items()}) for im, w, k in P]


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("sample", "build"):
        docs = corpus(); random.Random(7).shuffle(docs); docs = docs[len(docs) // 10:]; fs = faces()
        if what == "sample": x, c, *_ = job((5, 30, docs, fs)); Image.fromarray(np.hstack([x.reshape(-1, WMAX), c.reshape(-1, WMAX)])).save("printer_sample.png")
        else:
            n, k = int(sys.argv[2]), 500
            with Pool(10) as p: o = p.map(job, [(77 * 10 ** 6 + 10 * i, k, docs, fs) for i in range(n // k)], chunksize=1)
            Xd, Xc, Wd, Wc, Y, L = (np.concatenate([v[j] for v in o]) for j in range(6))
            np.savez(D / "printer.npz", X=Xd, W=Wd, Y=Y, L=L); np.savez(D / "printer_ctrl.npz", X=Xc, W=Wc, Y=Y, L=L); print("PRINTERDONE", len(L), "mean width", Wd.mean(), Wc.mean())
    elif what == "read":
        J = [("srd", i) for i in range(0, 193, 8)] + [("es", i) for i in range(0, 200, 8)] + [("big", i) for i in range(0, 800, 20)] + [("val", i) for i in range(0, 160, 20)]
        with Pool(8) as p: R = [x for v in p.map(read, [(sys.argv[3:], *j) for j in J], chunksize=1) for x in v]
        json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False); print("PRREAD", len(R))
    else:
        from field import MONEY, f1, score
        R = json.load(open(sys.argv[2], encoding="utf-8")); N = sys.argv[3:]
        for s in dict.fromkeys(r["set"] for r in R):
            Q = [r for r in R if r["set"] == s]; u = (lambda x: [w.upper() for w in x]) if s == "sroie" else (lambda x: x); W = [u(r["words"]) for r in Q]; i = np.random.default_rng(0).integers(0, len(Q), (4000, len(Q))); V = {n: score(W, [u(r["read"][n]) for r in Q]) for n in N}; C = {n: score(W, [u(r["read"][n]) for r in Q], MONEY) for n in N}
            print(s, len(Q), {n: (round(float(f1(V[n])), 2), round(float(f1(C[n])), 2)) for n in N})
            G = {}
            for n in N: G.setdefault(n.rsplit("_", 1)[0], []).append(n)
            K = list(G); m = lambda k, i=slice(None): sum(f1(V[n], i) for n in G[k]) / len(G[k])
            for a, b in [(x, y) for j, x in enumerate(K) for y in K[:j]]: print(f"    {a} - {b}: {float(m(a) - m(b)):+.2f}+-{(m(a, i) - m(b, i)).std():.2f}")
        print("PRSHOW")
