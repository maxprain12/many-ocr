"""H158. Fewer decimal commas read as dots in the amounts. Accepted by the owner (31-12). FIRST PART: no training.
  python tools/run.py comma unpack    (.venv)  the 68 Spanish receipts of the TRAINING half of tickets_reales (Sr-Carlos/tickets-de-la-compra, CC BY-SA 4.0) -> ../tickets_es/spain68. Prints counts only
  python tools/run.py comma same      (.venv)  the instrumented reader must print the text of the package. Ends with SAMEDONE
  python tools/run.py comma read      (.venv)  the 68 and the five sets, once, with the evidence of every amount -> results_comma_{es,wild,pack}.json. Ends with READDONE
  python tools/run.py comma show      (.venv)  the comparison. Ends with SHOWDONE

Written on 31-12, 19:53, before any reader had read any of the 68 and before looking at any of them.
THE 68 ARE ONLY MEASURED: no reader studies them, no number is adjusted on them. The other 87 Spanish ones are the exam: not opened. Nothing is published, the package is not changed.

NOW     the rule of the package: the clear majority of the signs already read (three to one, five amounts or more); otherwise each amount stays as it was read
SUM     evidence of an amount = log P(comma) - log P(dot) in the frames where its sign was read, each probability not under 0.001 (one amount weighs 6.9 at most); mean of the small and the big
        reader when the big one was called. All the amounts of the receipt are added up, no minimum, and the sign of the total writes them all. No bias and no threshold: nothing to adjust. Costs no reading
SUM+    the same with the big reader called on every line that has an amount. Costs time. Looked at only as the second option
Shown, not options: ALONE (no rule at all); ORDER (the person says "comma"): the ceiling of any rule per receipt.
"Amount" = CENTS of the package: exactly two decimals, no percentage. Thousands ("25,000") are never touched.

MEASURE in the 68: swaps = true amounts with comma that were printed the same but with a dot; F1 of the amounts (field.MONEY) and of the words, exact, order ignored; paired bootstrap over receipts, 4000 draws.
HARM    WildReceipt (423), CORD 800, SROIE 60, srd 193, wear2 256: words not under -0.3 in any, amounts not under -0.5 in any (WildReceipt: labels found; amounts are shown in the other four)
ENOUGH  SUM - NOW: half of the swaps of NOW or more disappear, amounts F1 better by 2 errors or more, and no harm.  If SUM is not enough, the same question to SUM+, which also may not take
        more than 1.15 times the time of the fast mode. If neither is enough: train (second part, its own criterion, written before training).
Limits to say: 68 receipts, almost all from supermarkets, cropped to products and total; their labels were reviewed only in the exam half, so a part of the errors may be of the labels."""
import inspect, json, sys, unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; T = ROOT.parent / "tickets_es"; P68 = T / "spain68"; OUT = "results_comma"
SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); FLOOR = 1e-3


# ---------------------------------------------------------------- the reader that also says why
class Text(str):
    """what was read, with the evidence of each letter: .one (small, and big if it was called), .two (big always, only in lines with an amount)"""


def lean(p, w):
    from many_ocr import engine as E
    v = p[w[0]:max(w[1], w[0] + 1)].max(0); return float(np.log(max(v[E.STOI[","]], FLOOR)) - np.log(max(v[E.STOI["."]], FLOOR)))


def evidence(m, x, S, f, p1, g, p2):
    from many_ocr import engine as E
    one = [np.mean([lean(p1, s[4])] + ([lean(p2, s[5])] if g is not None else [])) if s[2] in (E.STOI[","], E.STOI["."]) or s[3] else 0. for s in S]; two = one
    if g is None and E.CENTS.search("".join(E.CHARS[s[2] - 1] for s in S if 0 < s[2] < E.NCLS)):
        p2, g = E.soft(m.r2.run(None, {"x": E.wider(x)})[1][0]); at = {s[4]: s[5] for s in E.align(f, g) if s[0]}; two = [np.mean([o, lean(p2, at[s[4]])]) if o and s[4] in at else o for o, s in zip(one, S)]
    return list(zip(one, two))


def reader(models=None):
    """Reader("fast", decimal=None) of the package whose texts carry their evidence. The code is that of the package with three lines changed."""
    from many_ocr import engine as E
    if not hasattr(E, "PlainMember"):
        E.PlainMember = E.Member; t = inspect.getsource(E.Member)
        for a, b in (("k = [(CHARS[c - 1], p) for c, p in zip(w, pr) if 0 < c < NCLS]", "k = [(CHARS[c - 1], p, o) for c, p, o in zip(w, pr, evidence(s, x, S, f, p1, g, p2 if g is not None else None)) if 0 < c < NCLS]"),
                     ('return "".join(c for c, _ in k), float(conf), [p for _, p in k]', 't = Text("".join(q[0] for q in k)); t.one = [q[2][0] for q in k]; t.two = [q[2][1] for q in k]; return t, float(conf), [q[1] for q in k]')):
            assert t.count(a) == 1, a; t = t.replace(a, b)
        g = dict(vars(E)) | dict(evidence=evidence, Text=Text); exec(t, g); E.Member = g["Member"]
    return E.Reader("fast", decimal=None, **({"models": models} if models else {}))


def keep(p):
    """[text, row, evidence of the sign of every amount: small (and big if called), with the big always]"""
    from many_ocr import engine as E
    o = []
    for l in p.lines: at = [m.start(2) for m in E.CENTS.finditer(l.text)]; o.append([str(l.text), l.row, [round(l.text.one[i], 3) for i in at], [round(l.text.two[i], 3) for i in at]])
    return o


# ---------------------------------------------------------------- the rules
def rule(L, how):
    from many_ocr import engine as E
    t = [l[0] for l in L]
    if how in ("sum", "sum+"): e = sum(sum(l[2 if how == "sum" else 3]) for l in L); how = "," if e > 0 else "." if e < 0 else None
    return E.decimals(t, dict(now="auto", alone=None, order=",").get(how, how))


HOWS = ("now", "sum", "sum+", "alone", "order")


# ---------------------------------------------------------------- the pictures
def spanish(c): return str(c).upper() in ("ES", "SPAIN", "ESPAÑA")


def unpack():
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    P68.mkdir(exist_ok=True); o = {}
    for f in sorted(T.glob("train-*.parquet")):
        for r in pq.read_table(f).to_pylist():
            if not spanish(r["country"]): continue
            n = "".join(c if c.isalnum() else "_" for c in str(r["id"])) + ".png"; Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(P68 / n)
            o[n] = dict(url=r["url"], lines=[l["text"] for l in r["lines"]], sure=[l["sure"] for l in r["lines"]])
    exam = json.loads((T / "truth.json").read_text(encoding="utf-8")); assert not {v["url"] for v in o.values()} & {v["url"] for v in exam.values()}, "a receipt of the exam is here"
    (T / "truth68.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8"); print(len(o), "receipts,", sum(len(v["lines"]) for v in o.values()), "lines"); assert len(o) == 68; print("UNPACKDONE")


def shot(f):
    from PIL import Image
    return np.asarray(Image.open(P68 / f).convert("RGB"))


def names(): return sorted(json.loads((T / "truth68.json").read_text(encoding="utf-8")))


def readers(K): return {k: reader(None if k == "now" else f"models_x/{k}") for k in K}


def es_job(a):
    import cv2; cv2.setNumThreads(1)
    K, F = a; R = readers(K); return {f: {k: keep(r.read(shot(f))) for k, r in R.items()} for f in F}


def wild_job(a):
    import cv2; cv2.setNumThreads(1)
    from realshake import files, picture
    K, lo, n = a; L = files("train")[::3]; R = readers(K); out = []
    for i in range(lo, min(lo + n, len(L), 423)): f, w = L[i]; im = picture(f); out.append(dict(i=i, words=w, read={k: keep(r.read(im)) for k, r in R.items()}))
    return out


def page_job(a):
    import cv2; cv2.setNumThreads(1)
    K, s, lo, how = a; R = readers(K)
    if s in ("srd", "wear2"):
        from field import files, pictures, truth
        W = {f.name: truth(f) for f in files(s)}; P = [(im, W[f], f, h) for f, h, im in pictures(s, lo, how)]
    elif s == "big":
        import cordbig; P = [(im, w, "", "cord800") for im, w, _ in cordbig.chunk(lo)]
    else:
        from pages import pages; P = [(im, y["words"], "", k) for k, im, y in pages("val")[lo:lo + 20]]
    return [dict(set=s, file=f, how=h, words=w, read={k: keep(r.read(im)) for k, r in R.items()}) for im, w, f, h in P]


def dump(n, v): json.dump(v, open(ROOT / n, "w", encoding="utf-8"), ensure_ascii=False)
def J(n): return json.load(open(ROOT / n, encoding="utf-8"))


def read(K=("now",), out=OUT, five=True):
    from blend import KINDS
    F = names(); Q = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as p:
        o = {}; [o.update(r) for r in p.imap(es_job, [(K, F[i::16]) for i in range(16)])]; dump(f"{out}_es.json", o); print("es", len(o), flush=True)
        if five:
            W = [x for v in p.imap(wild_job, [(K, i, 9) for i in range(0, 423, 9)]) for x in v]; dump(f"{out}_wild.json", W); print("wild", len(W), flush=True)
            R = [x for v in p.imap(page_job, [(K, *j) for j in Q]) for x in v]; dump(f"{out}_pack.json", R); print("pages", len(R))
    print("READDONE")


def same():
    """the 18 as it comes, against the text stored for f18 in v61 (both with the rule of the package)"""
    from many_ocr import Reader
    from many_ocr import engine as E
    from field import files, pictures
    a = Reader("fast"); F = names(); X = [im for j in (0, 40, 96) for _, _, im in pictures("srd", j, "as it is")] + [shot(f) for f in F[::9]]; A = [[l.text for l in a.read(x).lines] for x in X]
    b = reader(); n = 0
    for x, t in zip(X, A): q = keep(b.read(x)); assert rule(q, "now") == t; n += sum(len(l[2]) for l in q)
    print(len(X), "pages with the same text; amounts with evidence", n); print("SAMEDONE")


# ---------------------------------------------------------------- the comparison
def money(w):
    import field
    return [x for x in w if field.MONEY.match(x)]


def turn(w): return w.translate({44: ".", 46: ","})


def swaps(true, got):
    """(true comma printed as dot, true dot printed as comma, true amounts with comma)"""
    a, b = Counter(money(true)), Counter(got); miss, extra = a - b, b - a; o = [0, 0]
    for w, n in miss.items():
        sign = w.rstrip(")€$")[-3]; o[sign == "."] += min(n, extra.get(turn(w), 0))
    return o + [sum(n for w, n in a.items() if w.rstrip(")€$")[-3] == ",")]


def flat(L): return [w for t in L for w in unicodedata.normalize("NFC", t).split()]


def spain(R, arms):
    """R {file: {arm: [text]}} -> {arm: dict}"""
    import field
    W = json.loads((T / "truth68.json").read_text(encoding="utf-8")); F = sorted(R); w = [flat(W[f]["lines"]) for f in F]; b = np.random.default_rng(0).integers(0, len(F), (4000, len(F))); o = {}
    for a in arms:
        got = [R[f][a] for f in F]; m, v = field.score(w, got, field.MONEY), field.score(w, got); s = np.array([swaps(x, flat(g)) for x, g in zip(w, got)])
        o[a] = dict(swap=int(s[:, 0].sum()), back=int(s[:, 1].sum()), commas=int(s[:, 2].sum()), sheets=int((s[:, 0] > 0).sum()), money=float(field.f1(m)), moneyb=field.f1(m, b), words=float(field.f1(v)), wordsb=field.f1(v, b), swapb=s[b, 0].sum(1))
    return o


def rowed(L, t):
    d = {}
    for l, x in zip(L, t): d.setdefault(l[1], []).append("".join(x.split()))
    return ["".join(v) for _, v in sorted(d.items())]


def five(tag, make, arms):
    """{set: {arm: (words, draws, amounts, draws of the amounts)}}; make(read, arm) -> (lines, their texts)"""
    import realshake as S
    from blend import by_receipt
    from field import MONEY, f1, score
    V = {}; R = J(f"{tag}_wild.json"); b = np.random.default_rng(0).integers(0, len(R), (4000, len(R))); V["wildreceipt"] = {}
    for a in arms: v = S.score(R, lambda r, a=a: rowed(*make(r["read"], a))); V["wildreceipt"][a] = (float(S.found(v)), S.found(v, b), float("nan"), np.zeros(4000))
    Q = J(f"{tag}_pack.json"); G = dict(cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie", srd=lambda r: r["set"] == "srd", wear2=lambda r: r["set"] == "wear2")
    for j, (g, ok) in enumerate(G.items()):
        P = [r for r in Q if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); W = [u(r["words"]) for r in P]; V[g] = {}
        for a in arms:
            X = [u(make(r["read"], a)[1]) for r in P]; v, m = by_receipt(P, score(W, X)), by_receipt(P, score(W, X, MONEY)); b = np.random.default_rng(j + 1).integers(0, len(v), (4000, len(v))); V[g][a] = (float(f1(v)), f1(v, b), float(f1(m)), f1(m, b))
    return V


def less(V, a, b):
    """{set: (words, its error, amounts, its error)}"""
    return {g: (V[g][a][0] - V[g][b][0], float((V[g][a][1] - V[g][b][1]).std()), V[g][a][2] - V[g][b][2], float((V[g][a][3] - V[g][b][3]).std())) for g in SETS}


def harmless(D): return all(w >= -.3 and not m < -.5 for w, _, m, _ in D.values())


def table(E, arms, ref):
    for a in arms: x, y = E[a], E[ref]; print(f"  {a:8s} swaps {x['swap']:3d} of {x['commas']} commas, in {x['sheets']:2d} receipts (the other way {x['back']})   amounts {x['money']:.2f} ({x['money'] - y['money']:+.2f}+-{(x['moneyb'] - y['moneyb']).std():.2f})   words {x['words']:.2f} ({x['words'] - y['words']:+.2f}+-{(x['wordsb'] - y['wordsb']).std():.2f})")


def show():
    R = J(f"{OUT}_es.json"); E = spain({f: {h: rule(r["now"], h) for h in HOWS} for f, r in R.items()}, HOWS); print("THE 68 SPANISH RECEIPTS"); table(E, HOWS, "now")
    V = five(OUT, lambda r, h: (r["now"], rule(r["now"], h)), HOWS); print("THE FIVE SETS, words [amounts]"); a = {}
    for g in SETS: print(f"  {g:12s}", "  ".join(f"{h} {V[g][h][0]:.2f} [{V[g][h][2]:.1f}]" for h in HOWS))
    for h in ("sum", "sum+"):
        D = less(V, h, "now"); [print(f"  {h} - now {g:12s} words {d[0]:+.2f}+-{d[1]:.2f}   amounts {d[2]:+.2f}+-{d[3]:.2f}") for g, d in D.items()]
        d, e = E[h]["money"] - E["now"]["money"], float((E[h]["moneyb"] - E["now"]["moneyb"]).std()); a[h] = dict(half=E[h]["swap"] <= E["now"]["swap"] / 2, amounts=d >= 2 * e and d > 0, harmless=harmless(D)); print("  ", h, a[h])
    print("ANSWER", "SUM IS ENOUGH" if all(a["sum"].values()) else "SUM+ IS ENOUGH IF ITS TIME FITS" if all(a["sum+"].values()) else "NOT ENOUGH: TRAIN"); print("SHOWDONE")


if __name__ == "__main__": dict(unpack=unpack, same=same, read=read, show=show)[sys.argv[1]]()
