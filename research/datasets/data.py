"""Synthetic text-line data (es/en). Splits are disjoint in BOTH documents and font files."""
import json, os, random, re, string, sys, time, urllib.parse, urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / os.environ.get("OCR_DATA", "data")          # OCR_DATA=data_pd: the drawn lines without Wikipedia (pd.py)
H, WMAX, LMAX = 32, 384, 40
CHARS = string.digits + string.ascii_letters + string.punctuation + " " + "áéíóúüñÁÉÍÓÚÜÑ¿¡ºª€çÇ"
BLANK = 0                                   # 0 = CTC blank, 1..N = characters
STOI = {c: i + 1 for i, c in enumerate(CHARS)}
NCLS = len(CHARS) + 1
BAD = ("webding", "wingding", "symbol", "marlett", "mdl2", "seguiemj", "segoeicons", "icons", "holomdl", "bssym", "refspcl", "mtextra", "outlook")


def clean(s):
    for a, b in {"“": '"', "”": '"', "«": '"', "»": '"', "’": "'", "‘": "'", "–": "-", "—": "-", "\u00a0": " "}.items():
        s = s.replace(a, b)
    s = "".join(c if c in STOI else " " for c in s)
    return re.sub(r" +", " ", s).strip()


def corpus():
    f = D / "corpus.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    docs, r = {}, random.Random(3)
    for lang, size in (("es", 1_800_000), ("en", 6_400_000)):
        for _ in range(16):
            q = dict(dataset="wikimedia/wikipedia", config=f"20231101.{lang}", split="train",
                     offset=r.randrange(size), length=100)
            req = urllib.request.Request("https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(q),
                                         headers={"User-Agent": "diffusion-ocr-prototype/0.1 (research)"})
            try:
                for row in json.load(urllib.request.urlopen(req, timeout=40))["rows"]:
                    t = clean(row["row"]["text"][:4000])
                    if len(t) > 80:
                        docs[f"{lang}{row['row']['id']}"] = t
            except Exception as e:
                print("hf", lang, repr(e)[:120], flush=True); time.sleep(5)
            time.sleep(1.5)
    assert len(docs) > 800, len(docs)
    out = list(docs.values())
    f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def fonts():
    ok = []
    for p in sorted(Path("C:/Windows/Fonts").glob("*.ttf")):
        if any(b in p.name.lower() for b in BAD):
            continue
        try:
            f = ImageFont.truetype(str(p), 24)
            nd = bytes(f.getmask("\uffff"))
            if all(bytes(f.getmask(c)) != nd and f.getlength(c) > 0 for c in CHARS if c != " "):
                ok.append(str(p))
        except Exception:
            pass
    return ok


def fake_field(r):
    k = r.randrange(6)
    n = lambda a: "".join(r.choice(string.digits) for _ in range(a))
    if k == 0: return f"{r.randint(1,31):02d}{r.choice('/-.')}{r.randint(1,12):02d}{r.choice('/-.')}{r.randint(1980,2030)}"
    if k == 1: return f"{r.randint(1,99999)},{n(2)} {r.choice(['€','EUR','$'])}"
    if k == 2: return r.choice(string.ascii_uppercase) + n(8)
    if k == 3: return f"{r.choice(['Factura','Ref.','No.','Total:','IVA','Invoice'])} {n(r.randint(2,8))}"
    if k == 4: return f"+34 {n(3)} {n(3)} {n(3)}"
    return "".join(r.choice(CHARS[:-1]) for _ in range(r.randint(3, 14))).strip() or "x"


def pick_text(r, docs):
    if r.random() < 0.2:
        return fake_field(r)
    w = r.choice(docs).split()
    i, n = r.randrange(len(w)), r.choice([1, 1, 2, 3, 4, 5, 6, 7])
    t = " ".join(w[i:i + n])
    if r.random() < 0.12: t = t.upper()
    return t[:LMAX - 4].strip() or "x"


def render(r, text, font):
    f = ImageFont.truetype(font, r.randint(16, 40))
    x0, y0, x1, y1 = f.getbbox(text)
    p = [r.randint(0, 5) for _ in range(4)]
    im = Image.new("L", (max(4, x1 - x0) + p[0] + p[1], max(4, y1 - y0) + p[2] + p[3]), 255)
    ImageDraw.Draw(im).text((p[0] - x0, p[2] - y0), text, font=f, fill=0)
    if r.random() < 0.35:
        im = im.rotate(r.uniform(-2, 2), expand=True, fillcolor=255, resample=Image.BILINEAR)
    if r.random() < 0.3:                                   # low-resolution scan
        s = r.uniform(0.35, 0.8)
        im = im.resize((max(4, int(im.width * s)), max(8, int(im.height * s))), Image.BILINEAR)
    return fit(im, r.uniform(0.85, 1.15))


def fit(im, stretch=1.0):
    w = int(np.clip(round(im.width * H / im.height * stretch), 8, WMAX))
    return np.asarray(im.convert("L").resize((w, H), Image.BILINEAR), np.uint8)


def _job(a):
    seed, n, docs, fs = a
    r = random.Random(seed)
    X = np.full((n, H, WMAX), 255, np.uint8); W = np.zeros(n, np.int16)
    Y = np.zeros((n, LMAX), np.uint8); L = np.zeros(n, np.uint8)
    for i in range(n):
        t = pick_text(r, docs)
        a = render(r, t, r.choice(fs))
        X[i, :, :a.shape[1]] = a; W[i] = a.shape[1]
        y = [STOI[c] for c in t]; Y[i, :len(y)] = y; L[i] = len(y)
    return X, W, Y, L


def main(ntrain=240_000, ntest=4_000):
    D.mkdir(exist_ok=True)
    docs, fs = corpus(), fonts()
    r = random.Random(7); r.shuffle(docs); r.shuffle(fs)
    cd, cf = len(docs) // 10, max(6, len(fs) // 8)
    print("docs", len(docs), "fonts", len(fs), "held-out fonts", [Path(f).name for f in fs[:cf]], flush=True)
    for name, n, dd, ff, s in (("test", ntest, docs[:cd], fs[:cf], 10**6), ("train", ntrain, docs[cd:], fs[cf:], 0)):
        k = 2000
        with Pool(12) as p:
            parts = p.map(_job, [(s + i, k, dd, ff) for i in range(n // k)], chunksize=1)
        np.savez(D / f"{name}.npz", **{k2: np.concatenate([q[j] for q in parts]) for j, k2 in enumerate("XWYL")})
        print(name, n, flush=True)


if __name__ == "__main__":
    main()
    print("DONE")
