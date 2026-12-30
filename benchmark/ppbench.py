"""The tests of the PP-OCRv6 report (arXiv 2606.13108, tables 4 to 7), on receipts. Their pictures are private, so the protocol is theirs and the pictures are ours.
  python tools/run.py ppbench run K N        (.venv-ref)  one of N processes; appends to ppbench_K.jsonl and skips what is done
  python tools/run.py ppbench show           (.venv)      tables and results/ppbench.csv

Written before looking (30-12). Nothing is chosen with these numbers; "ahead" means 2 standard errors, paired bootstrap over pictures.
  find    their table 4: Hmean of the boxes at IoU 0.5 (labels against boxes, one to one). 423 WildReceipt pictures (training list, every third one)
  scale   their table 5: the same at seven sizes, 0.35x to 2.83x; mean, deviation and variation. Every third of those pictures
  read    their table 6: labelled boxes read alone, exact text without spaces (their RecMetric). Each reader with the best of three cuts, chosen on the other half of the pictures.
          Also the exam lines of SROIE and CORD, from the readings already stored: no exam is opened again
  invent  their table 7. They do not say how theirs is made. Here: pages of 20 lines in typefaces nobody trained on, drawn three times: real words, the same words with one
          letter changed in each, and the same letters shuffled. A reader that looks reads the three alike; one that guesses writes the real word where another was printed
PP-OCRv6 medium was started and left (16 pictures): too slow for one core beside the training queue.
Not done, because we do not have it or do not read it: Chinese, Japanese, handwriting, vertical and artistic text, large language models. Times wait for an idle machine.
WildReceipt was used to choose our reader, so it leans our way; it states no licence: measured on, never published. PP-OCRv6 runs in RapidOCR with its factory settings."""
import json, random, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; SCALES = [2 ** (k / 2) for k in range(-3, 4)]; ARMS = ("words", "changed", "shuffled"); PAGES = 40
PP = {"small": "PP-OCRv6 small", "tiny": "PP-OCRv6 tiny", "medium": "PP-OCRv6 medium"}; OURS = "many-ocr-18"


def polite(last=[0.]):
    """Steps of the queues that count minutes must not share the processor: wait for them."""
    if time.time() - last[0] < 25: return
    while True:
        o = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object CommandLine"], capture_output=True, text=True, errors="replace").stdout
        if not any(k in o for k in ("detect.py train", "jury18.py ms", "stack.py ms")): last[0] = time.time(); return
        print("waiting", time.strftime("%H:%M"), flush=True); time.sleep(40)


def vocabulary():
    import re
    from collections import Counter
    c = Counter(w for d in json.load(open(ROOT / "data/corpus.json", encoding="utf-8")) for w in re.findall(r"\b[a-z]{5,10}\b", d if isinstance(d, str) else str(d)))
    return set(c), [w for w, n in c.most_common(6000) if n >= 5]


def page(i, arm):
    """-> picture and its 20 lines; the dice are the same in the three arms"""
    from PIL import Image, ImageDraw, ImageFont
    import cv2
    known, V = vocabulary() if not hasattr(page, "v") else page.v; page.v = known, V; r = random.Random(i); F = sorted((ROOT / "data/es_fonts").glob("*.ttf")); T, W0 = [], []
    for _ in range(20):
        ws = [r.choice(V) for _ in range(3)]; new = []
        for w in ws:
            while True:
                k = r.randrange(len(w)); a = w[:k] + r.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != w[k]]) + w[k + 1:]
                if a not in known: break
            b = list(w); r.shuffle(b); new.append(dict(words=w, changed=a, shuffled="".join(b))[arm])
        up = r.random() < .5; f = (lambda x: x.upper()) if up else (lambda x: x); T.append([f(x) for x in new]); W0.append([f(x) for x in ws])
    im = Image.new("L", (960, 1100), 245); d = ImageDraw.Draw(im); font = ImageFont.truetype(str(r.choice(F)), r.randint(26, 34))
    for n, t in enumerate(T): d.text((40, 30 + 52 * n), " ".join(t), font=font, fill=40)
    a = cv2.GaussianBlur(np.asarray(im), (0, 0), .6).astype(np.float32) + np.random.default_rng(i).normal(0, 4, (1100, 960)); a = np.clip(a, 0, 255).astype(np.uint8)
    return np.stack([a] * 3, -1), T, W0


def run(k, n):
    import cv2; cv2.setNumThreads(1)
    from gapwhy import quads
    from many_ocr import engine as E
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    from realshake import picture
    out = ROOT / f"ppbench_{k}.jsonl"; done = {tuple(json.loads(l)["key"]) for f in ROOT.glob("ppbench_*.jsonl") for l in open(f, encoding="utf-8")}; r = E.Reader("fast"); L = {}
    P = {"Det.ocr_version": OCRVersion.PPOCRV6, "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.lang_type": LangRec.CH, "EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error"}

    def pp(m, all_=False):
        if (m, all_) not in L: L[m, all_] = RapidOCR(params=P | {"Det.model_type": ModelType[m.upper()], "Rec.model_type": ModelType[m.upper()]} | ({"Global.text_score": 0.} if all_ else {}))
        return L[m, all_]
    grey = lambda a: E.lamp(cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY)); bgr = lambda a: np.ascontiguousarray(a[..., ::-1])

    def boxes(w, a):
        if w == OURS: return E.detect(r.det, grey(a))
        b = pp(w)(bgr(a), use_det=True, use_cls=False, use_rec=False).boxes; return np.zeros((0, 4, 2)) if b is None else np.asarray(b)

    def grown(q, m):
        v = ((q[3] - q[0]) + (q[2] - q[1])) / 2 * m; return q + np.stack([-v, -v, v, v])

    def alone(w, a, g, q, m):
        q = np.array(q, np.float32)
        if w == OURS: x = r.line(g, grown(q, m + .08)); return x[0] if x else ""                 # line() trims .08 by itself
        q = grown(q, m); W, H = (int(round(max(np.linalg.norm(q[i] - q[j]), np.linalg.norm(q[u] - q[v])))) for i, j, u, v in ((1, 0, 2, 3), (3, 0, 2, 1)))
        if W < 6 or H < 6: return ""
        c = cv2.warpPerspective(a, cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [W, 0], [W, H], [0, H]])), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        t = pp(w, True)(bgr(c), use_det=False, use_cls=False, use_rec=True); return t.txts[0] if t.txts else ""

    def whole(w, a):
        if w == OURS: return [(float(np.mean([p[1] for p in l.box])), float(l.box[0][0]), l.text) for l in r.read(a).lines]
        t = pp(w)(bgr(a), use_det=True, use_cls=False, use_rec=True); return [] if t.txts is None else [(float(np.mean(b[:, 1])), float(b[0][0]), x) for b, x in zip(np.asarray(t.boxes), t.txts)]
    Q = quads(); J = []
    for i in range(0, len(Q), 3): J += [("scale", w, i, s) for w in (OURS, "small", "tiny") for s in range(7)]
    for i in range(len(Q)): J += [("read", OURS, i, 0)] + ([("read", "tiny", i, 0)] if i % 3 == 0 else [])
    for i in range(PAGES): J += [("invent", w, i, arm) for w in (OURS, "small", "tiny") for arm in ARMS]
    J = [j for j in J if (j[2] // 3 if j[2] % 3 == 0 and j[0] != "invent" else j[2]) % n == k and j not in done]; J.sort(key=lambda j: (j[1] == "medium", {"invent": 0, "read": 1, "scale": 2}[j[0]])); print("to do", len(J), flush=True); last = None
    with open(out, "a", encoding="utf-8") as f:
        for c, (what, w, i, x) in enumerate(J):
            polite(); o = dict(key=[what, w, i, x])
            if what == "invent": a, T, W0 = page(i, x); o.update(want=T, real=W0, got=whole(w, a))
            else:
                if last is None or last[0] != i:
                    try: last = i, picture(Q[i][0])
                    except Exception: continue
                a = last[1]
                if what == "scale": s = SCALES[x]; b = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if x != 3 else a; o["boxes"] = (np.asarray(boxes(w, b)) / s).round(1).tolist()
                else: g = grey(a) if w == OURS else None; o["got"] = {str(m): [alone(w, a, g, q, m) for q in Q[i][2]] for m in ((0., -.08, -.16) if w == OURS else (0., -.08, .08))}
            f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()
            if c % 100 == 0: print(c, what, w, time.strftime("%H:%M"), flush=True)
    print("PPDONE", flush=True)


# ---------------------------------------------------------------- tables
def matched(T, B):
    """ICDAR 2015: labels in order, each takes the first free box with IoU over one half -> pairs, labels, boxes"""
    from shapely.geometry import Polygon
    T, B = ([Polygon(q).buffer(0) for q in X] for X in (T, B)); free = set(range(len(B))); h = 0
    for t in T:
        for j in sorted(free):
            u = t.intersection(B[j]).area
            if u and u / (t.area + B[j].area - u) > .5: free.discard(j); h += 1; break
    return h, len(T), len(B)


def show():
    import csv
    from gapwhy import quads
    R = {tuple(o["key"]): o for f in ROOT.glob("ppbench_*.jsonl") for o in map(json.loads, open(f, encoding="utf-8"))}; Q = quads(); old = {p["i"]: p for p in json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8"))}
    O = []; add = lambda t, w, c, v, e="": O.append(dict(test=t, system=PP.get(w, w), case=c, value=round(float(v), 2), diff_with_small=e)); rng = lambda n: np.random.default_rng(0).integers(0, n, (4000, n)); bare = lambda t: "".join(t.split())
    hm = lambda v, i: 200 * v[i][..., 0].sum(-1) / v[i][..., 1:].sum((-1, -2))

    def versus(v, s, fn, n): b = rng(n); al = np.arange(n); return f"{fn(v, al) - fn(s, al):+.2f}+-{(fn(v, b) - fn(s, b)).std():.2f}"
    print("FIND, all pictures"); V = {w: np.array([matched(Q[i][2], p["boxes"][k]) for i, p in old.items()], float) for w, k in ((OURS, "ours"), ("small", "small"))}
    for w, v in V.items(): e = versus(v, V["small"], hm, len(v)); print(f"  {w:14s} Hmean {hm(v, np.arange(len(v))):.2f} recall {100 * v[:, 0].sum() / v[:, 1].sum():.2f} precision {100 * v[:, 0].sum() / v[:, 2].sum():.2f}  {e}"); add("find", w, "WildReceipt 423", hm(v, np.arange(len(v))), e)
    I = [i for i in range(0, len(Q), 3) if all(("scale", w, i, s) in R for w in (OURS, "small", "tiny") for s in range(7))]; print("SCALE", len(I), "pictures")
    S = {w: np.array([[matched(Q[i][2], R["scale", w, i, s]["boxes"]) for i in I] for s in range(7)], float) for w in (OURS, "small", "tiny")}
    for w in S:
        h = [hm(S[w][s], np.arange(len(I))) for s in range(7)]
        print(f"  {w:14s}", " ".join(f"{x:.1f}" for x in h), f"| mean {np.mean(h):.2f} deviation {np.std(h, ddof=1):.2f} variation {100 * np.std(h, ddof=1) / np.mean(h):.1f} %"); [add("scale", w, f"{SCALES[s]:.2f}x", h[s], versus(S[w][s], S["small"][s], hm, len(I))) for s in range(7)]

    def half(G, I):
        """right answers and labels per picture, with the cut that is best on the other half"""
        X = {m: np.array([[sum(bare(a) == bare(b) for a, b in zip(g[m], Q[i][1])), len(Q[i][1])] for i, g in zip(I, G)], float) for m in G[0]}; odd = np.arange(len(I)) % 2 == 1; b = [max(X, key=lambda m: X[m][h, 0].sum()) for h in (~odd, odd)]
        return np.where(odd[:, None], X[b[0]], X[b[1]])
    ac = lambda v, i: 100 * v[i][..., 0].sum(-1) / v[i][..., 1].sum(-1); sm = lambda i: {k.split("|")[2]: [t[0] if t else "" for t in v] for k, v in old[i]["read"].items() if k.startswith("label|small|")}
    for I2, who in (([i for i in old if ("read", OURS, i, 0) in R], (OURS, "small")), ([i for i in old if all(("read", w, i, 0) in R for w in (OURS, "tiny"))], (OURS, "small", "tiny"))):
        if not I2: continue
        V = {w: half([sm(i) if w == "small" else R["read", w, i, 0]["got"] for i in I2], I2) for w in who}; print("READ, labelled boxes of WildReceipt:", len(I2), "pictures,", int(V[OURS][:, 1].sum()), "boxes")
        for w, v in V.items(): e = versus(v, V["small"], ac, len(I2)); print(f"  {w:14s} {ac(v, np.arange(len(I2))):.2f}  {e}"); add("read", w, f"WildReceipt {len(I2)}", ac(v, np.arange(len(I2))), e)
    lines(add)
    print("INVENT"); N = [i for i in range(PAGES) if all(("invent", w, i, a) in R for w in (OURS, "small", "tiny") for a in ARMS)]
    for w in (OURS, "small", "tiny"):
        M = [i for i in N if all(("invent", w, i, a) in R for a in ARMS)]; o = []
        if not M: continue
        for a in ARMS:
            x = np.zeros((len(M), 4))
            for n, i in enumerate(M):
                p = R["invent", w, i, a]; rows = [[] for _ in range(20)]
                for y, x0, t in p["got"]:
                    q = int(round((y - 30 - 17) / 52))
                    if 0 <= q < 20: rows[q].append((x0, t))
                for g, t, z in zip(rows, p["want"], p["real"]):
                    g = bare("".join(s for _, s in sorted(g))); x[n, 0] += g == "".join(t); x[n, 1] += 1
                    if a == "changed": x[n, 2] += sum(b in g and c not in g for b, c in zip(z, t)); x[n, 3] += 3
            o.append(x)
        al = np.arange(len(M)); b = rng(len(M)); d = ac(o[2], b) - ac(o[0], b); inv = 100 * o[1][:, 2].sum() / o[1][:, 3].sum()
        print(f"  {w:14s} {len(M)} pages; lines right: " + " ".join(f"{k} {ac(v, al):.1f}" for k, v in zip(ARMS, o)) + f" | shuffled - words {ac(o[2], al) - ac(o[0], al):+.1f}+-{d.std():.1f} | wrote the real word instead of the printed one: {inv:.2f} %"); [add("invent", w, k, ac(v, al)) for k, v in zip(ARMS, o)]; add("invent", w, "real word written, % of changed words", inv)
    with open(ROOT / "results/ppbench.csv", "w", newline="\n", encoding="utf-8") as f: c = csv.DictWriter(f, O[0]); c.writeheader(); c.writerows(O)
    print("PPSHOW")


def lines(add):
    """exam lines, readings stored on the day of each exam; their measure instead of ours: spaces do not count"""
    import io
    from PIL import Image
    from data import clean
    from real import crop, rows
    from sroie_full import full
    from whole import raw
    F = full()["test"]; k = []
    for r in rows("sroie/test.parquet"):
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
        for t, b, w in zip(r["words"], r["bboxes"], F[r["key"]]):
            if crop(im, *map(int, b)) is not None and t.strip() and clean(t) == t.strip(): k.append(w)
    k = random.Random(11).sample(k, 3000); T, S = raw("real_test"); n = int((S == "sroie").sum()); J = lambda f: json.load(open(ROOT / f, encoding="utf-8")); A, B = J("results_real_test.json"), J("results_real_ref.json"); bare = lambda t: "".join(t.split())
    V = {OURS: A["long18#q8"]["out"], "PP-OCRv6 small": B["PP-OCRv6 small"]["out"], "PP-OCRv6 tiny": B["PP-OCRv6 tiny"]["out"], "PP-OCRv5 latin mobile": B["PP-OCRv5 latin mobile"]["out"], "Tesseract 5": B["Tesseract 5 spa+eng"]["out"], "OCRia-nano-1.5": J("results_ocria.json")["real"]["out"]}
    H = {s: np.array([bare(a.upper()) == bare(b.upper()) for a, b in zip(o[:n], k)] + [bare(a) == bare(b) for a, b in zip(o[n:], T[n:])], float) for s, o in V.items()}; print("READ, exam lines, spaces do not count")
    for s, i in (("SROIE", slice(0, n)), ("CORD", slice(n, None))):
        for w, h in sorted(H.items(), key=lambda x: -x[1][i].mean()): d = h[i] - H["PP-OCRv6 small"][i]; e = f"{100 * d.mean():+.2f}+-{100 * d.std() / len(d) ** .5:.2f}"; print(f"  {s} {w:22s} {100 * h[i].mean():.2f}  {e}"); add("read", w, f"{s} exam lines", 100 * h[i].mean(), e)


if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else show()
