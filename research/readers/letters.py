"""H161 (was H112), queue v65. Letters many-ocr cannot write: the pound and the square of m², and the accents of Catalan, Portuguese, French, Italian and German.
  python tools/run.py letters go        everything in order; done steps are skipped and a cut training goes on. Ends with v65_all.log = V65DONE or V65FAIL and the step
  python tools/run.py letters plan | sample | smoke | show

WHY     the alphabet of the 19 has 120 letters, those of Spanish and English. A letter outside it comes out as another one: «mm²» as «mm?». In the 423 WildReceipt pictures 1.17 % of the words carry
        one, almost always a pound (letters_count.py); in the 68 Spanish receipts 0.25 %, Catalan accents.
HOW     the small reader gets 41 more outputs (MORE), each one born as a copy of the letter it looks like (TWIN), and studies drawn lines that carry them (sg: Google typefaces that have the sign,
        gfonts.py and receipts.py draw; our own texts). The big reader and the corrector keep their alphabet: they are shown the twin, and where the small reader writes a new letter with
        probability .5 or more, it stays (Wide).
ARMS    seeds 11 and 12; they go on from cm_11 (the small reader of many-ocr-19) and cm_12; 2 million views, rate 2.5e-4: the recipe of the commas
  al    + sg, 60,000 drawn lines, three times per pass
  an    THE CONTROL: + sn, the same lines (same typeface, dice and wear) with every new letter changed for its twin, old alphabet. What the extra lines give by themselves
  now   many-ocr-19 as published (cm_11)

Written on 1-1-2027 before drawing or training any of it. Validation only; the exam is not opened, nothing is published, the package is not changed. No WildReceipt text or picture is studied.
WORKS      pounds: the words of the label with £ and a figure, in the 423 pictures and in every other picture of that training list that has one. al reads, pound and all, half of them or more with EACH
           seed (now it can read none), and in the 423 it prints no more than 10 pounds, per seed, in pictures whose label has none
HARMLESS   al - an, mean of the seeds, and al_11 - now: words not under -0.3 in any of the five sets; in the 68 Spanish receipts amounts not under -0.5, words not under -0.3, and the words with
           á é í ó ú ñ ü read right not fewer than 97 % of those of the other arm
ANSWER     ADOPT if both (the owner decides, the exam would be opened once afterwards); COSTS if it works and harms; NOT BETTER if it does not work
Shown, deciding nothing: each new letter on 4,100 drawn lines with typefaces kept apart (drawn is not photographed), pounds printed before nothing, milliseconds are those of the 19 but for 41 outputs.
Limits to say: the accents are only measured on drawn lines, there is no real set for them; pounds come from few shops; one birth, two seeds."""
import json, os, random, re, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import CHARS, D, H, LMAX, NCLS, STOI, WMAX
from stack import PY, ROOT, done

TWIN = dict(zip("£²·àèìòùÀÈÌÒÙâêîôûÂÊÎÔÛäëïöÄËÏÖãõÃÕßåÅøØœ", "E2-áéíóúÁÉÍÓÚaeiouAEIOUaeioAEIOaoAOBaAoOo")); MORE = "".join(TWIN); ALL = CHARS + MORE; CODE = {c: i + 1 for i, c in enumerate(ALL)}
SEEDS = (11, 12); NEW = ("al_11", "an_11", "al_12", "an_12"); ARMS = ("now", *NEW); OUT = "results_v65"; REPO = "../gfonts/repo"; POUND = re.compile(r"£\d|\d£")
WORDS = dict(
    ca="Gràcies per la seva visita|Gràcies|Targeta de crèdit|Pagament amb targeta|Import|Pa amb tomàquet|Cafè amb llet|Cafè sol|Plàtan|Préssec|Maduixes|Pernil dolç|Llonganissa|Formatge fresc|Botifarra|Camí de la Creu|Plaça Major|Carrer Gran Via|Avinguda Catòlics|Telèfon|Adreça|Número d'operació|Atenció al client|Devolució|Canvi|Efectiu|Aigua mineral|Suc de taronja|Farmàcia|Perruqueria|Estació de servei|Col·legi|Instal·lació|Síl·laba|Novel·la|Excel·lent|Raïm|Països|Barceloní|Conservació|Llegums cuits|Mató|Peix fresc|Enciam|Pastís|Crème|Aquí té el seu tiquet|És|Això|Però|També|Què|Així|Més informació|Anàlisi|Mòbil|Pàgina|Última còpia|Vàlid fins|Règim|Sèrie|Òptica|Àrea|Òscar",
    pt="Pão de forma|Limão|Maçã|Feijão|Açúcar|Café com leite|Água sem gás|Não|Cartão de débito|Cartão|Operação|Promoção|Atenção|Obrigado pela preferência|São Paulo|Conceição|João|Irmãos|Pães|Pões|Salmão|Camarão|Você|Três|Português|Mês|Câmbio|Lâmina|Avô|Robô|Telefone|Endereço|Emissão|Descrição|Seção|Verão|Mamão|Requeijão|Macarrão|Sabão em pó|Pêssego|Ônibus|Às|À vista|Crédito à vista",
    fr="Crème fraîche|Café crème|Thé à la menthe|Pâtes|Gâteau|Bûche|Goûter|Entrecôte|Côte de bœuf|Œufs|Hôtel|Août|Noël|Maïs|Reçu|À bientôt|Merci de votre visite|Carte bancaire|Caissière|Réglement|Espèces|Référence|Même|Fenêtre|Forêt|Pâtisserie|Boulangerie|Rôtisserie|Pièce|Deuxième|Très|Où|Île|Dîner|Août|Goût|Coût|Légumes|Crêpe au chocolat|Jambon à l'os|Tête|Fête|Pêche",
    it="Caffè|Tè freddo|Perché|Città|Qualità|Quantità|Più|Così|Lunedì|Martedì|Venerdì|Università|Società|Attività|Metà prezzo|È|Ragù|Tiramisù|Pagherò|Però|Virtù|Libertà|Età|Né resi né cambi|Totale|Scontrino|Novità|Menù|Bontà",
    de="Brötchen|Käse|Gemüse|Äpfel|Öl|Übersicht|Straße|Weißbrot|Groß|Spaß|Süß|Grüße|Fußball|Köln|München|Düsseldorf|Müller|Schröder|Jäger|Bäckerei|Gebäck|Mähne|Größe|Maß|Höhe|Länge|Stück|Getränke|Rückgeld|Vielen Dank für Ihren Einkauf|Geschäft|Nächste|Österreich|Ärzte|Weiß|Nüsse|Hähnchen|Möhren|Spülmittel",
    no="Kjøttdeig|Brød|Smør|Fløte|Øl|Rømme|Kvittering|Gårdsost|Blåbær|Grønnsaker|Kødbullar|Åpent|Skål|Ål|Tårta|Mjölk|Smörgås|Räkor|Søndag|Lørdag|Småkaker|Århus")
WORDS = {k: [unic for unic in v.split("|")] for k, v in WORDS.items()}


def plain(t): return "".join(TWIN.get(c, c) for c in t)


# ---------------------------------------------------------------- the drawn lines
def text(r, docs):
    """columns of a line; drawn for both arms, so nothing here looks at the arm"""
    import gfonts
    k = r.random(); m = lambda: f"{r.choice([r.randint(0, 9), r.randint(0, 99), r.randint(0, 999)])}.{r.randrange(100):02d}"; kind = lambda s: (s.upper() if (q := r.random()) < .45 else s.title() if q < .55 else s)
    if k < .34:
        a = r.choice(["£", "£", "£", "£", "£ ", "-£", "£-", "(£"]) + (m() if r.random() < .9 else f"{r.randint(1, 9)},{m()[:1]}{r.randint(10, 99)}.{r.randrange(100):02d}" if r.random() < .5 else str(r.randint(1, 500))); a += ")" if a[0] == "(" else ""
        l = kind(r.choice(["Total", "Cash", "Change", "VAT", "VAT @ 20%", "Sub Total", "Balance Due", "Card", "Visa Debit", "Amount", "Sale", "To Pay", "Service", "Net", "Gratuity", "Discount", "Deposit", "Saving", "Tip"])) + r.choice(["", "", ":", " :"])
        w = [x for x in (re.sub(r"[^A-Za-z&'-]", "", x) for x in r.choice(docs).split()) if len(x) > 2][:3] or ["Tea"]
        return r.choice([[a], [l, a], [l, a], [kind(" ".join(w[:r.randint(1, 3)])), a], [f"{r.randint(1, 9)}{r.choice([' x', 'x', ' @', ' X'])}", a], [f"{r.randint(1, 9)}", kind(w[0]), a], [a, a]])
    if k < .40: u = r.choice(["m²", "m²", "cm²", "mm²", "€/m²", "g/m²", "kg/m²", "km²"]); n = r.choice([str(r.randint(1, 400)), m(), m().replace(".", ",")]); return r.choice([[n + r.choice(["", " "]) + u], [r.choice(["Superficie", "Papel", "Tarima", "Area", "Parquet", "Azulejo"]), n + " " + u], [r.choice(["Superficie", "Total"]) + " " + u, n]])
    if k < .80:
        w = kind(r.choice(WORDS[r.choice(["ca", "ca", "ca", "pt", "fr", "it", "de", "no"])])); return r.choice([[w], [w], [w, m().replace(".", r.choice(".,,"))], [str(r.randint(1, 12)), w], [w + r.choice([":", ".", " " + str(r.randint(1, 99)), " -"])]])
    c = gfonts.text(r, docs); near = {}                                                             # any text of receipts with one or two letters that change their accent: what counts is the drawing
    for a, b in TWIN.items(): near.setdefault(b, []).append(a); near.setdefault({"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U"}.get(b, b), []).append(a)
    at = [(i, j) for i, s in enumerate(c) for j, x in enumerate(s) if x.isalpha() and [y for y in near.get(x, ()) if y.isalpha()]]
    for i, j in r.sample(at, min(len(at), r.randint(1, 2))): c[i] = c[i][:j] + r.choice([y for y in near[c[i][j]] if y.isalpha()]) + c[i][j + 1:]
    return c


def job(a):
    """the line with the new letters and the same line with their twins: same typeface, same dice"""
    from gfonts import Face
    from receipts import render
    seed, n, docs, G = a; r = random.Random(seed); X = [np.full((n, H, WMAX), 255, np.uint8) for _ in range(2)]; W = np.zeros((2, n), np.int16); T = []
    while len(T) < n:
        c = [q for q in (" ".join(x.split()) for x in text(r, docs)) if q]; t = " ".join(c); z = r.random(); k = r.random(); g = r.choice(G["MONOSPACE" if k < .4 else "SANS_SERIF" if k < .78 else "DISPLAY" if k < .88 else "SERIF"]); b = [plain(x) for x in c]
        if not 0 < len(t) <= 34 or not any(x in TWIN for x in t) or any(x not in CODE or x not in g[1] for x in t + plain(t)): continue
        try: v = [render(random.Random(z), q, g[0], lambda size: Face(random.Random(z), g[0], size)) for q in (c, b)]
        except (OSError, ValueError, ZeroDivisionError): continue
        if min(q.shape[1] for q in v) < 4 * len(t) or min(np.ptp(q) for q in v) < 60: continue
        i = len(T); T.append(t)
        for j in (0, 1): X[j][i, :, :v[j].shape[1]] = v[j]; W[j, i] = v[j].shape[1]
    return X[0], X[1], W[0], W[1], T


def cover(f):
    """gfonts.cover, and which of the new letters the typeface really draws (not as their twin, nor as an empty box)"""
    import gfonts
    from PIL import ImageFont
    o = gfonts.cover(f)
    if not o: return None
    t = ImageFont.truetype(f, 40); nd = bytes(t.getmask("\uffff")); m = lambda c: bytes(t.getmask(c)); return f, o[1] | {c for c in MORE if t.getlength(c) > 0 and t.getmask(c).getbbox() and m(c) not in (nd, m(TWIN[c]))}


def faces(p):
    """usable typefaces by kind: (to study, kept apart)"""
    import gfonts
    M = gfonts.meta(REPO); G = {}, {}
    for f in p.map(cover, sorted(str(f) for f in Path(REPO).glob("*/*/*.ttf")), chunksize=20):
        if f and len(set(MORE) & f[1]) >= 30 and (c := M.get(Path(f[0]).parent.relative_to(REPO).as_posix())): h = sum(map(ord, Path(f[0]).parent.name)) % 8 == 0; G[h].setdefault("SERIF" if c == "SLAB_SERIF" else c, []).append(f)
    print("typefaces", *({k: len(v) for k, v in g.items()} for g in G), flush=True); return G


def coded(T):
    Y = np.zeros((len(T), LMAX), np.uint8)
    for a, t in enumerate(T): Y[a, :len(t)] = [CODE[c] for c in t]
    return Y


def build(n=60000, k=500):
    import long
    from collections import Counter
    from data import corpus
    docs = corpus(); r = random.Random(7); r.shuffle(docs); cut = len(docs) // 10
    with Pool(10) as p:
        G, A = faces(p); J = lambda n, s, d, g: [list(v) for v in zip(*p.map(job, [(s + 10 * i, min(k, n), d, g) for i in range(max(1, n // k))], chunksize=1))]
        o = J(n, 161 * 10 ** 6, docs[cut:], G); e = J(4100 if n > 1000 else 100, 162 * 10 ** 6, docs[:cut], A)
    Xa, Xb, Wa, Wb = (np.concatenate(v) for v in o[:4]); T = sum(o[4], []); L = np.array([len(t) for t in T], np.uint8); print(len(T), "lines", Counter(c for t in T for c in t if c in TWIN).most_common()); return_ = (Xa, Xb, T)
    if n > 1000:
        assert all(c in STOI for t in T for c in plain(t)); np.savez(D / "sg.npz", X=Xa, W=Wa, Y=coded(T), L=L); np.savez(D / "sn.npz", X=Xb, W=Wb, Y=coded([plain(t) for t in T]), L=L)
        np.savez(D / "sg_test.npz", X=np.concatenate(e[0]), W=np.concatenate(e[2]), T=np.array(sum(e[4], []))); long.packs(["sg", "sn"]); born()
    from PIL import Image
    Image.fromarray(np.hstack([Xa[:44].reshape(-1, WMAX), Xb[:44].reshape(-1, WMAX)])).save(ROOT / "letters_sample.png"); print(T[:44]); print("BUILDDONE"); return return_


def born():
    """cm_11 and cm_12 with the new outputs, copies of their twins a little less likely: the first day the reader says the same as yesterday"""
    import torch
    from train2 import CK
    for s in SEEDS:
        w = torch.load(CK / f"cm_{s}.pt", map_location="cpu"); i = [STOI[TWIN[c]] for c in MORE]; w["head.weight"] = torch.cat([w["head.weight"], w["head.weight"][i]]); w["head.bias"] = torch.cat([w["head.bias"], w["head.bias"][i] - 3]); torch.save(w, CK / f"cmwide_{s}.pt")


def train(name):
    import argparse, long
    import comma_train as C
    s = int(name[-2:]); wide = name[:2] == "al"; long.main(argparse.Namespace(what="train", name=name, src=f"{C.SRC},cma,{'sg' if wide else 'sn'}*3", blindsrc="coru", views="2e6", init=f"{'cmwide' if wide else 'cm'}_{s}.pt", arch="far2", bs=256, lr=2.5e-4, prune=.5, seed=s, twin=0., choose="blind"))


def finish():
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    import route
    for n in NEW: export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(O / f"{n}_q8m.onnx", O / f"{n}_q8.onnx")
    route.folders({n: n for n in NEW}, "v65"); assert (ROOT / "many_ocr/models/read_e.onnx").read_bytes() == (ROOT / "onnx/cm_11_q8.onnx").read_bytes(); print("FINISHDONE")


# ---------------------------------------------------------------- the package with a small reader of more letters
def wide(r):
    """Reader of the package whose small reader has NCLS + len(MORE) outputs. Inside, new letter j is NCLS + 2 + j (NCLS and NCLS + 1 are the mask and the end of line of the corrector)."""
    from many_ocr import engine as E
    twin = np.array([E.STOI[TWIN[c]] for c in MORE]); net = r.m[0].r; first = NCLS + 2; letter = lambda c: E.CHARS[c - 1] if 0 < c < NCLS else MORE[c - first]; low = lambda c: int(twin[c - first]) if c >= first else int(c)

    class Wide(E.Member):
        def __call__(s, x):
            h1, l1 = s.r.run(None, {"x": x}); h1 = h1[0]; pf, (a, lp, c) = E.soft(l1[0]); a = np.where(a >= NCLS, a + 2, a); f = (a, lp, c); p1 = pf[:, :NCLS].copy(); np.add.at(p1, (slice(None), twin), pf[:, NCLS:]); g = None; conf = c
            if c < E.SURE: h2, l2 = s.r2.run(None, {"x": E.wider(x)}); h2 = h2[0]; p2, g = E.soft(l2[0]); conf = max(c, g[2])
            S = E.align(f, g); keep = np.zeros(len(S), bool)
            for i, q in enumerate(S):
                if q[0] >= first and (v := float(pf[q[4][0]:q[4][1], q[0] - 2].max())) >= .5: keep[i] = True; q[2] = q[0]; q[3] = False
            w = [q[2] if keep[i] else low(q[2]) for i, q in enumerate(S)]; pr = [1.] * len(w); dd = [i for i, q in enumerate(S) if q[3]]
            if dd:
                T = len(S) + 1; d1 = h1.shape[1]; df = s.net.get_inputs()[3].shape[2]; abw = np.full((1, T, 3), E.NL, np.int64); abw[0, :-1] = [[low(v) for v in q[:3]] for q in S]; d = np.zeros((1, T), np.int64); d[0, dd] = 1
                F, P, R = np.zeros((1, T, df), np.float32), np.zeros((1, T, NCLS), np.float32), np.zeros((1, T, NCLS), np.float32)
                for i in dd:
                    F[0, i, :d1], v = E.pool(h1, p1, *S[i][4])
                    if g is not None: F[0, i, d1:], u = E.pool(h2, p2, *S[i][5]); v = (v + u) / 2
                    P[0, i] = v; q = np.log(np.maximum(v, 1e-4)); q[w[i]] = q.max() + .5; R[0, i] = q
                z = abw[0, :, 2].copy(); z[dd] = E.MASK; y = s.net.run(None, {"state": z[None], "abw": abw, "d": d, "feat": F, "prob": P, "prior": R})[0][0, dd]; q = np.exp(y - y.max(-1, keepdims=True)); q = 1 / q.sum(-1)
                for i, a, v in zip(dd, y.argmax(-1), q): w[i] = int(a); pr[i] = float(v)
            k = [(letter(c), p) for c, p in zip(w, pr) if 0 < c]
            while k and k[0][0] == " ": k.pop(0)
            while k and k[-1][0] == " ": k.pop()
            return "".join(c for c, _ in k), float(conf), [p for _, p in k]
    m = r.m[0]; r.m[0] = Wide(net, m.r2, m.net); return r


def reader(k, tag="v65"):
    from many_ocr import Reader
    r = Reader("fast", **({} if k == "now" else dict(models=ROOT / f"models_x/{tag}_{k}"))); return wide(r) if k[:2] == "al" else r


TAG = os.environ.get("LETTERS_TAG", "v65")


def same_shape(what, a):
    import comma as C
    C.readers = lambda K: {k: reader(k, TAG) for k in K}; C.keep = lambda p: [[l.text, l.row, [], []] for l in p.lines]; return getattr(C, what)(a)


def es_job(a): return same_shape("es_job", a)
def wild_job(a): return same_shape("wild_job", a)
def page_job(a): return same_shape("page_job", a)


def pounds(W): return [w for t in W for w in str(t).replace("￡", "£").split() if POUND.search(w)]


def more_job(a):
    """pictures with a pound outside the 423"""
    import cv2; cv2.setNumThreads(1)
    from realshake import files, picture
    L = files("train"); R = {k: reader(k, TAG) for k in ARMS}; o = []
    for i in a: im = picture(L[i][0]); o.append(dict(i=i, words=L[i][1], read={k: [[l.text, l.row, [], []] for l in r.read(im).lines] for k, r in R.items()}))
    return o


def read():
    import comma as C
    from blend import KINDS
    from realshake import files
    F = C.names(); Q = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]; I = [i for i, (_, w) in enumerate(files("train")) if i % 3 and pounds(w)]
    with Pool(8) as p:
        o = {}; [o.update(r) for r in p.imap(es_job, [(ARMS, F[i::16]) for i in range(16)])]; C.dump(f"{OUT}_es.json", o); print("es", len(o), flush=True)
        C.dump(f"{OUT}_more.json", [x for v in p.imap(more_job, [I[i::16] for i in range(16)]) for x in v]); print("more pictures with pounds", len(I), flush=True)
        W = [x for v in p.imap(wild_job, [(ARMS, i, 9) for i in range(0, 423, 9)]) for x in v]; C.dump(f"{OUT}_wild.json", W); print("wild", len(W), flush=True)
        R = [x for v in p.imap(page_job, [(ARMS, *j) for j in Q]) for x in v]; C.dump(f"{OUT}_pack.json", R); print("pages", len(R))
    drawn(); print("READDONE")


def drawn(N=NEW):
    """each new letter on the drawn lines with typefaces kept apart, small reader alone"""
    from bench_real import prep
    import onnxruntime as ort
    from many_ocr import engine as E
    z = np.load(D / "sg_test.npz"); X, W, T = z["X"], z["W"], [str(t) for t in z["T"]]; o = {}
    for n in N:
        s = ort.InferenceSession(str(ROOT / f"onnx/{n}_q8.onnx"), providers=["CPUExecutionProvider"]); al = ALL if n[:2] == "al" else CHARS; c = {x: [0, 0, 0] for x in MORE}; ok = 0
        for x, w, t in zip(X, W, T):
            g = "".join(al[q[0] - 1] for q in E.runs(s.run(["lg"], {"x": prep(x[:, :w])})[0][0].argmax(-1))); u = t if n[:2] == "al" else plain(t); ok += g.strip() == u
            for q in set(t) & set(MORE): v = min(t.count(q), g.count(q)); c[q][0] += v; c[q][1] += t.count(q)
            for q in set(g) & set(MORE): c[q][2] += max(0, g.count(q) - t.count(q))
        o[n] = dict(lines=100 * ok / len(T), letters=c)
    json.dump(o, open(ROOT / f"{OUT}_drawn.json", "w", encoding="utf-8"), ensure_ascii=False)


# ---------------------------------------------------------------- the answer
def verdict(hit, false, words, money, spain, accents):
    """hit = share of pounds read, false = pounds printed where there are none, by seed; words = every difference by set; money, spain = amounts and words of the 68; accents = ratios"""
    if not (min(hit) >= .5 and max(false) <= 10): return "NOT BETTER"
    return "ADOPT" if min(words) >= -.3 and min(money) >= -.5 and min(spain) >= -.3 and min(accents) >= .97 else "COSTS"


def show(tag=OUT):
    import unicodedata
    from collections import Counter
    import comma as C
    make = lambda r, a: (r[a], [l[0] for l in r[a]]); V = C.five(tag, make, ARMS); es = {f: {a: make(r, a)[1] for a in ARMS} for f, r in C.J(f"{tag}_es.json").items()}; E = C.spain(es, ARMS); G = C.SETS
    P = C.J(f"{tag}_wild.json"); Q = P + C.J(f"{tag}_more.json"); flat = lambda r, a: [w for l in r["read"][a] for w in l[0].split()]; tight = lambda r, a: ["".join(l[0].split()) for l in r["read"][a]]; hit, false = {}, {}
    for a in ARMS:
        n = m = 0
        for r in Q:
            S = tight(r, a)
            for w in pounds(r["words"]):
                m += 1
                for i, s in enumerate(S):
                    if w in s: S[i] = s.replace(w, "\0", 1); n += 1; break
        hit[a] = (n, m); q = [r for r in P if not any(c in str(t) for t in r["words"] for c in "£￡")]; false[a] = sum(s.count("£") for r in q for s in tight(r, a))
    print("POUNDS, in", sum(bool(pounds(r["words"])) for r in Q), "pictures:", "  ".join(f"{a} {n} of {m}" for a, (n, m) in hit.items()), "\n  printed where the label has none:", false)
    print("THE FIVE SETS, words [amounts]"); [print(f"  {g:12s}", "  ".join(f"{a} {V[g][a][0]:.2f} [{V[g][a][2]:.1f}]" for a in ARMS)) for g in G]; words = []
    for t, pairs in (("al - an", [("al_11", "an_11"), ("al_12", "an_12")]), ("al_11 - now", [("al_11", "now")]), ("shown: an_11 - now", [("an_11", "now")])):
        d = {g: (float(np.mean([V[g][a][0] - V[g][b][0] for a, b in pairs])), float(np.mean([V[g][a][1] - V[g][b][1] for a, b in pairs], 0).std())) for g in G}; print(f"  {t:20s}", "  ".join(f"{g} {x:+.2f}+-{e:.2f}" for g, (x, e) in d.items())); words += [x for x, _ in d.values()] if t[:5] != "shown" else []
    W = json.loads((C.T / "truth68.json").read_text(encoding="utf-8")); acc = {a: sum(sum((Counter(w for w in C.flat(W[f]["lines"]) if set(w) & set("áéíóúñüÁÉÍÓÚÑÜ")) & Counter(C.flat(r[a]))).values()) for f, r in es.items()) for a in ARMS}
    print("THE 68 SPANISH RECEIPTS, against now"); C.table(E, ARMS, "now"); print("  words with an accent or ñ read right", acc); d = lambda k: (float(np.mean([E[f"al_{s}"][k] - E[f"an_{s}"][k] for s in SEEDS])), E["al_11"][k] - E["now"][k]); ratio = (sum(acc[f"al_{s}"] for s in SEEDS) / max(1, sum(acc[f"an_{s}"] for s in SEEDS)), acc["al_11"] / max(1, acc["now"]))
    print("  al - an and al_11 - now: amounts", [round(x, 2) for x in d("money")], "words", [round(x, 2) for x in d("words")], "accents", [round(x, 3) for x in ratio])
    a = verdict([hit[f"al_{s}"][0] / max(1, hit[f"al_{s}"][1]) for s in SEEDS], [false[f"al_{s}"] for s in SEEDS], words, d("money"), d("words"), ratio)
    if tag != OUT: return a
    for n, v in C.J(f"{OUT}_drawn.json").items(): print(f"DRAWN {n} whole lines {v['lines']:.1f} %  ", "  ".join(f"{c} {x}/{y}" + (f" (+{z})" if z else "") for c, (x, y, z) in v["letters"].items()) if n[:2] == "al" else "")
    json.dump(dict(answer=a, pounds=hit, false=false, points={g: {k: [v[0], v[2]] for k, v in V[g].items()} for g in G}), open(ROOT / f"{OUT}table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def smoke():
    """before any training: with the new outputs just born the package must read as today, the code must run to the end, and the verdict must obey. Prints no score"""
    global TAG, OUT
    import route
    from bench_real import export
    assert len(set(ALL)) == len(ALL) and NCLS + len(MORE) < 256 and all(c in STOI for c in TWIN.values()); born(); export("cmwide_11", "far2"); shutil.copy(ROOT / "onnx/cmwide_11.onnx", ROOT / "onnx/cmwide_11_q8.onnx"); export("cm_11", "far2")
    for k, f in (("al_11", "cmwide_11_q8"), ("an_11", "cm_11")): p = ROOT / f"models_x/smoke65_{k}"; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True); shutil.copyfile(ROOT / f"onnx/{f}.onnx", p / "read_e.onnx")
    from realshake import files, picture
    L = files("train"); a, b = reader("al_11", "smoke65"), reader("an_11", "smoke65"); n = 0
    for i in range(1, 25, 3):
        im = picture(L[i][0]); x, y = ([(l.text, l.row) for l in r.read(im).lines] for r in (a, b)); n += len(x)
        if [plain(t) for t, _ in x] != [t for t, _ in y]: print("  picture", i, "differs in", sum(plain(p[0]) != q[0] for p, q in zip(x, y)), "of", len(y), "lines")
    ok = ([.8, .7], [1, 2], [0.] * 10, (0., 0.), (0., 0.), (1., 1.))
    for j, v, y in ((0, [.8, .4], "NOT BETTER"), (1, [1, 11], "NOT BETTER"), (2, [-.4, 0], "COSTS"), (3, (-.6, 0), "COSTS"), (4, (-.4, 0), "COSTS"), (5, (.9, 1), "COSTS"), (0, [.5, .5], "ADOPT")): assert verdict(*(v if i == j else q for i, q in enumerate(ok))) == y
    print("lines read", n); print("SMOKEDONE")


def steps():
    one = dict(OMP_NUM_THREADS="1"); s = lambda log, cmd, word, env={}: (log, ["research/readers/letters.py", cmd], env, word)
    return [s("v65_build", "build", "BUILDDONE"), *((n, ["research/readers/letters.py", "train", n], {}, "DONE") for n in NEW), s("v65_finish", "finish", "FINISHDONE"), s("v65_read", "read", "READDONE", one), s("v65_show", "show", "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v65.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v65_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, env, word in steps():
        if cmd[1] == "train" and (ROOT / f"{log}.log").exists(): assert re.search(rf'"init": "cm(wide)?_{log[-2:]}\.pt"', (ROOT / f"{log}.log").read_text(encoding="utf-8")), f"{log} is the name of another reader"
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V65FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "a" if cmd[1] == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V65FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V65DONE\n"); out(f"V65DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c)) for l, c, e, x in steps()]
    elif w == "train": train(sys.argv[2])
    elif w == "sample": build(300, 30)
    else: dict(go=go, build=build, finish=finish, read=read, show=show, smoke=smoke)[w]()
