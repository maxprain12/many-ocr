"""What are the words of CORD that NO reading of ours gets?   python tools/run.py miss_look [sheet]
800 validation receipts, every saved run that shares the boxes of det2. Each word nobody gets is put down to what happened to its place on the page.
sheet: miss_sheet.png, a random sample of those lines as the detector cut them, with truth and reading (validation only, never published: CORD is not ours)."""
import json, sys
from collections import Counter

import cv2
import numpy as np

from cordbig import N, STEP, chunk
from jury_keys import K

sys.stdout.reconfigure(encoding="utf-8")
F = [json.load(open(f"results_{f}.json", encoding="utf-8")) for f in ("jury", "two", "comp", "fold", "scan", "scene", "foot")]; P = F[0]; J = [p["read"]["team+"] for p in json.load(open("results_v26_big.json", encoding="utf-8"))]
area = lambda q: abs(cv2.contourArea(np.float32(q))); inter = lambda p, q: cv2.intersectConvexConvex(np.float32(p), np.float32(q))[0]; strip = lambda w: "".join(c for c in w if c.isalnum()).lower()
C = Counter(); D = Counter(); ex = {}; hs = {"never": [], "all": []}; readers = sum(len(f[0]["read"]) for f in F); tot = 0; angle = Counter()
import pyarrow.parquet as pq
from pathlib import Path


def lines():
    """True rows with their own words, in the order cordbig.page makes them."""
    for k in range(4):
        for b in pq.ParquetFile(f"data/real/cord/train{k}.parquet").iter_batches(64, columns=["ground_truth"]):
            for r in b.to_pylist():
                o = []
                for l in json.loads(r["ground_truth"])["valid_line"]:
                    by = {}
                    for w in l["words"]: by.setdefault(w["row_id"], []).append(w)
                    for ws in by.values(): ws.sort(key=lambda w: w["quad"]["x1"]); o.append([(t, [[w["quad"][f"x{c}"], w["quad"][f"y{c}"]] for c in (1, 2, 3, 4)]) for w in ws for t in w["text"].split()])
                yield o


keep = []
for i, (p, L) in enumerate(zip(P, lines())):
    w = Counter(p["words"]); assert w == Counter(x for l in L for x, _ in l); u = Counter(" ".join(J[i]).split()) & w; soft = Counter()
    for f in F:
        for r in f[i]["read"].values(): a = Counter(x for t, q, _ in r for x in t.split()); u |= a & w; soft |= a
    miss = w - u; tot += len(p["words"]); B = p["boxes"]["det2"]; S = Counter(strip(x) for x in soft); page = " ".join(soft)
    for q, l in zip(p["quads"], L):
        h = np.linalg.norm(np.subtract(q[3], q[0])); hs["all"] += [h] * len(l)
        for x, z_ in l:
            v = [inter(z_, z) / max(area(z_), 1) for z in B]          # the word's own corners: a row with a wide gap is rightly two boxes
            if miss[x] <= 0: continue
            miss[x] -= 1; s = strip(x); hs["never"].append(h); k = int(np.argmax(v)) if v else -1
            if not v or sum(v) < .3: c = "no box on the word"
            elif max(v) < .7: c = "cut by the edge of a box"
            elif not s: c = "lone sign"
            elif s in S: c = "right letters, wrong signs or case"
            elif len(s) > 2 and any(s in strip(t) for f in F for r in f[i]["read"].values() for t, _, b in r if b == k): c = "right letters, glued or split"
            elif sum(z > .1 for z in v) > 1 and area(B[k]) > 1.8 * area(q): c = "box holds more than one line"
            else: c = "misread letters"
            C[c] += 1; ex.setdefault(c, []).append((x, i, k)); keep.append((c, x, i, k, " ".join(t for t, _ in l)))
            if c == "misread letters": D["digits" if s.isdigit() else "letters" if s.isalpha() else "both"] += 1; D["one letter" if len(s) == 1 else "2-4" if len(s) < 5 else "5+"] += 1
print(f"{readers} readings; words {tot}, nobody gets {sum(C.values())} ({100 * sum(C.values()) / tot:.1f}%)")
for c, v in C.most_common(): print(f"  {c:38s}{v:5d}  {100 * v / tot:.1f}% of all words   ", [x for x, *_ in ex[c][::max(1, len(ex[c]) // 12)][:12]])
print("misread:", dict(D)); print("height px, median and 10%:", {k: (round(float(np.median(v))), round(float(np.percentile(v, 10)))) for k, v in hs.items()})
pages = Counter(i for _, _, i, _, _ in keep); m = np.array(sorted(pages.values(), reverse=True)); print(f"half of them are in {int((np.cumsum(m) < m.sum() / 2).sum()) + 1} of 800 receipts")
if "sheet" in sys.argv:
    from detect import cut
    from cordbig import grow
    from page_eval import grey
    from PIL import Image, ImageDraw, ImageFont
    r = np.random.default_rng(1); M = [k for k in keep if k[0] in ("misread letters", "right letters, wrong signs or case")]; pick = sorted((M[j] for j in r.choice(len(M), 36, False)), key=lambda k: k[2]); rows = []
    for lo in sorted({k[2] // STEP * STEP for k in pick}):
        for i, (im, _, _) in enumerate(chunk(lo), lo):
            for c, x, j, k, l in pick:
                if j == i: g = cut(grey(im), grow(P[i]["boxes"]["det2"][k], "-0.08")); rows.append((g, x, l, next((t for t, _, b in P[i]["read"][K["A"]] if b == k), "")))
    f = ImageFont.truetype("arial.ttf", 17); o = Image.new("RGB", (1500, 40 * ((len(rows) + 1) // 1)), "white"); d = ImageDraw.Draw(o)
    for y, (g, x, l, t) in enumerate(rows): h, w = g.shape[:2]; z = Image.fromarray(np.uint8(g)).resize((min(700, int(w * 34 / h)), 34)); o.paste(z, (4, 40 * y + 3)); d.text((712, 40 * y + 1), f"T: {l[:70]}   [{x}]", fill="green", font=f); d.text((712, 40 * y + 19), f"R: {t[:70]}", fill="red", font=f)
    o.save("miss_sheet.png")
print("MISSDONE")
