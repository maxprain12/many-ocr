"""H111: typefaces. gapwhy.py says that most of what PP-OCRv6 small wins on varied receipts is reading, one letter at a time (T/I, O/D, A/R, 7/1). Every synthetic line our readers
ever saw was drawn with the 105 typefaces of one Windows machine; shops print with hundreds. Google Fonts are open (OFL, Apache) and there are over a thousand families.
  python tools/run.py gfonts list REPO          (a clone without blobs of github.com/google/fonts) -> gf_files.txt, the files to fetch
  python tools/run.py gfonts sample | build N REPO      data/gface.npz (Google) and data/wface.npz: THE SAME texts, sizes, wear and dice, drawn with our 105 typefaces
Texts: receipts.py plus what the shops of any country write: products in capitals, addresses, telephones, webs, dates, card lines. Written by hand, no WildReceipt text is copied,
although the kinds were chosen after reading 60 mistakes on its training list. Families of es_tickets.py (a test) are left out; so are handwriting and Chinese, Japanese or Korean ones.
Written before looking (24-12). Two seeds each, the recipe of the published small reader (pb) plus 100,000 lines of one or the other; the small reader alone, no big one, no corrector.
DECIDES: gface - wface on WildReceipt training list ("found", wildread.py, 423 pictures) at 2 standard errors. ADOPT the source: gface - pb at 3 there and at least -0.3 on the
800 CORD receipts; then the big reader, the correctors, and the other 844 pictures of that list as confirmation before any exam."""
import random, re, subprocess, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import CHARS, D, H, LMAX, STOI, WMAX, corpus, fonts
from receipts import MONO, amount, parts, render

ROOT = Path(__file__).resolve().parents[2]
STREET = "St Street Ave Avenue Blvd Rd Road Lane Ln Drive Dr Hwy Plaza Square Suite Unit Floor Level Way Court Mall Centre Center".split()
SAY = ["Thank you", "THANK YOU", "Please come again", "HAVE A NICE DAY", "Customer Copy", "MERCHANT COPY", "Signature", "Approved", "Auth Code", "Tel", "TEL", "Phone", "Fax", "Server", "Cashier", "Guests", "Table", "Check", "Order", "Invoice", "Receipt No", "Date", "Time", "Terminal", "Store", "Reg", "Trans", "Visa", "MASTERCARD", "Account", "Tip", "Sub Total", "TOTAL", "Tax", "Balance Due", "Change Due", "Amount", "Qty", "Item", "Open", "Closed", "Welcome to", "Sold Items", "You saved", "Survey", "Returns within", "days", "GST", "VAT Reg", "VAT No", "ABN", "Incl."]


def text(r, docs):
    k = r.random(); n = lambda a: "".join(r.choice("0123456789") for _ in range(a)); w = r.choice(docs).split(); j = r.randrange(len(w)); w = [x for x in (re.sub(r"[^A-Za-z&'./-]", "", x) for x in w[j:j + 9]) if len(x) > 1] or ["Item"]
    if k < .35: return parts(r, docs)
    if k < .6: t = " ".join(w[:r.randint(1, 4)]).upper(); return [t] if r.random() < .5 else [t, amount(r)] if r.random() < .7 else [str(r.randint(1, 12)), t]
    if k < .68: return [f"{r.randint(1, 9999)} {r.choice(['', '', 'N. ', 'S ', 'E. ', 'West '])}{w[0].title()} {r.choice(STREET)}{r.choice(['', '.', ',', f' #{r.randint(1, 99)}'])}"]
    if k < .74: a, b, c = n(3), n(3), n(4); return [r.choice(["", "Tel: ", "TEL ", "Ph:", "Phone: "]) + r.choice([f"({a}) {b}-{c}", f"({a}){b}-{c}", f"{a}-{b}-{c}", f"{a}.{b}.{c}", f"+{r.randint(1, 99)} {a} {b} {c}"])]
    if k < .78: x = w[0].lower().strip("'./&-") or "shop"; return [r.choice(["www.", "WWW.", "http://", ""]) + x + r.choice([".com", ".co.uk", ".com.my", ".net", ".org", ".de"]) + r.choice(["", "", "/survey"])]
    if k < .9: s = r.choice(SAY); return [(s.upper() if r.random() < .4 else s) + r.choice(["", ":", " :", "#", " #:", "!"]), r.choice([n(r.randint(1, 8)), w[0].title(), amount(r), f"{r.randint(1, 12)}:{n(2)}{r.choice([' PM', 'AM', ''])}"])][:r.randint(1, 2)]
    if k < .95: return [r.choice([f"{r.randint(1, 12)}/{r.randint(1, 31)}/{r.choice(['', '20'])}{r.randint(10, 26)}", f"{r.choice('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())} {r.randint(1, 31)}, 20{r.randint(10, 26)}", f"{r.randint(1, 31):02d}-{r.choice('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}-{r.randint(10, 26)}"]), f"{r.randint(0, 23):02d}:{n(2)}{r.choice(['', ' AM', 'PM', ':' + n(2)])}"]
    return [r.choice(["*", "X", "x", "#"]) * r.randint(4, 12) + n(4)]


class Face:
    """what receipts.render expects from morph.py; variable files get a random weight and width, always the same one for the same dice"""
    def __init__(s, r, path, size):
        s.f = ImageFont.truetype(path, size)
        if "[" in Path(path).name:
            try: s.f.set_variation_by_axes([min(max(r.triangular(300, 900, 480), a["minimum"]), a["maximum"]) if a["name"] in (b"Weight", "Weight") else r.uniform(a["minimum"], a["maximum"]) if a["name"] in (b"Width", "Width") else a["default"] for a in s.f.get_variation_axes()])
            except OSError: pass
        s.getlength, s.getbbox = s.f.getlength, s.f.getbbox
    def paint(s, im, x, y, ch): ImageDraw.Draw(im).text((x, y), ch, font=s.f, fill=0)


def job(a):
    seed, n, docs, G, Wn = a; r = random.Random(seed); X = [np.full((n, H, WMAX), 255, np.uint8) for _ in range(2)]; W = np.zeros((2, n), np.int16); Y = np.zeros((n, LMAX), np.uint8); L = np.zeros(n, np.uint8); i = 0
    while i < n:
        c = [q for q in (" ".join(x.split()) for x in text(r, docs)) if q]; t = " ".join(c); z = r.random(); k = r.random(); kind = "MONOSPACE" if k < .4 else "SANS_SERIF" if k < .75 else "DISPLAY" if k < .88 else "SERIF"
        g, w = r.choice(G[kind]), r.choice(Wn["mono" if k < .4 else "all"])
        if not 0 < len(t) <= 34 or any(ch not in STOI for ch in t) or any(ch not in g[1] for ch in t): continue
        try: v = [render(random.Random(z), c, f, lambda size, f=f: Face(random.Random(z), f, size)) for f in (g[0], w)]
        except (OSError, ValueError, ZeroDivisionError): continue
        if min(q.shape[1] for q in v) < 4 * len(t) or min(np.ptp(q) for q in v) < 60: continue                                        # squashed beyond reading, or an empty glyph
        for j in (0, 1): X[j][i, :, :v[j].shape[1]] = v[j]; W[j, i] = v[j].shape[1]
        Y[i, :len(t)] = [STOI[ch] for ch in t]; L[i] = len(t); i += 1
    return X[0], X[1], W[0], W[1], Y, L


def meta(repo):
    """family folder -> category, from METADATA.pb"""
    o = {}
    for f in Path(repo).glob("*/*/METADATA.pb"):
        t = f.read_text(encoding="utf-8", errors="replace"); c = re.search(r'category: "(\w+)"', t); s = set(re.findall(r'subsets: "([\w-]+)"', t))
        if c and "latin" in s and not any(x.startswith(("chinese", "japanese", "korean")) for x in s) and c[1] != "HANDWRITING": o[f.parent.relative_to(repo).as_posix()] = c[1]
    return o


def listed(repo):
    test = {f.name for f in (D / "es_fonts").rglob("*.ttf")}; bad = {re.split(r"[-\[]", n)[0].lower() for n in test}; M = meta(repo); by = {}
    for l in subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True).stdout.splitlines():
        p = l.rsplit("/", 1)
        if l.endswith(".ttf") and p[0] in M and "Italic" not in l and re.split(r"[-\[]", p[1])[0].lower() not in bad: by.setdefault(p[0], []).append(l)
    o = []
    for k, v in by.items(): q = [f for f in v if "[" in f][:1] or [f for f in v if re.search(r"-(Regular|Bold|Medium|SemiBold)\.ttf$", f)][:3] or v[:1]; o += q
    print("families", len(by), "files", len(o), "left out as test faces", sorted(bad)); Path("gf_files.txt").write_text("\n".join("/" + f.replace("[", "\\[").replace("]", "\\]") for f in o) + "\n", encoding="utf-8", newline="\n")


def cover(f):
    try:
        t = ImageFont.truetype(f, 40); nd = bytes(t.getmask("\uffff")); s = {c for c in CHARS if c == " " or (t.getlength(c) > 0 and (m := t.getmask(c)).getbbox() and bytes(m) != nd)}
        if len(s) < 90 or bytes(t.getmask("A")) == bytes(t.getmask("B")) or bytes(t.getmask("o")) == bytes(t.getmask("x")): return None              # barcodes, blocks, redacted
        return f, s
    except Exception: return None


def main():
    what, repo = sys.argv[1], sys.argv[-1]
    if what == "list": return listed(repo)
    docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]; M = meta(repo)
    Wn = {"all": fs, "mono": [f for f in fs if any(m in Path(f).name.lower() for m in MONO)]}; G = {}
    with Pool(10) as p:
        for f in p.map(cover, sorted(str(f) for f in Path(repo).glob("*/*/*.ttf")), chunksize=20):
            if f and (c := M.get(Path(f[0]).parent.relative_to(repo).as_posix())): G.setdefault("SERIF" if c == "SLAB_SERIF" else c, []).append(f)
        print("usable Google files", {k: len(v) for k, v in G.items()}, "Windows", {k: len(v) for k, v in Wn.items()}, flush=True); n, k = (100 if what == "sample" else int(sys.argv[2])), 100 if what == "sample" else 500
        o = p.map(job, [(83 * 10 ** 6 + 10 * i, k, docs, G, Wn) for i in range(n // k)], chunksize=1)
    Xg, Xw, Wg, Ww, Y, L = (np.concatenate([v[j] for v in o]) for j in range(6)); Image.fromarray(np.hstack([Xg[:40].reshape(-1, WMAX), Xw[:40].reshape(-1, WMAX)])).save("gface_sample.png")
    if what == "build": np.savez(D / "gface.npz", X=Xg, W=Wg, Y=Y, L=L); np.savez(D / "wface.npz", X=Xw, W=Ww, Y=Y, L=L)
    print("GFACEDONE", len(L), "mean width", Wg.mean(), Ww.mean(), ["".join(CHARS[c - 1] for c in y[:l]) for y, l in zip(Y[:12], L)])


if __name__ == "__main__": main()
