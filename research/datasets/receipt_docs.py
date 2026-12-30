"""Synthetic WHOLE receipts whose numbers add up (H28).   python tools/run.py receipt_docs N   ->  data/rdocs.npz (lines + the receipt each one belongs to)
quantity x price = amount, amounts = subtotal, + tax = total, cash - total = change; one font, one thousands separator and one currency per
receipt. Same training fonts and documents as data.py. The formats were written after looking at VALIDATION receipts; none is copied."""
import random, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import D, H, LMAX, STOI, WMAX, corpus, fonts
from receipts import MONO, render, words

TOT = ["Total", "Grand Total", "Total Amount", "Total Due", "TOTAL", "Total Sales", "Total a pagar", "Net Total", "Amount Due"]
SUB = ["Subtotal", "Sub Total", "Sub-Total", "SUBTOTAL", "Base", "Net Amt"]
TAX = ["Tax", "PB1", "PPN", "Pajak", "VAT", "IVA", "GST", "Tax 10%", "Service Tax", "Service"]
CASH = ["Cash", "Tunai", "Efectivo", "Card", "Debit", "Pay Cash", "Payment", "CASH", "Entrega", "Tarjeta"]
CHG = ["Change", "Kembali", "Cambio", "Change Due", "CHANGE", "Kembalian"]


def receipt(r, docs):
    """Lines of one receipt; each line is a list of columns."""
    big = r.random() < .6; sep = r.choice(",,.") if big else ","; dot = "." if sep == "," else ","; cur = r.choice(["", "", "", "", "Rp", "Rp ", "$", "RM", "RM ", "Rp. "]); up = r.random() < .5
    tail = r.choice(["", "", "", "", dot + "00"]) if big else ""; case = (lambda s: s.upper()) if up else (lambda s: s); colon = r.choice(["", "", ":", " :", ": "])
    def m(v, c=True):
        s = f"{v:,}".replace(",", sep) + tail if big else f"{v / 100:,.2f}"
        return (cur if c else "") + s
    L = [[words(r, docs, r.randint(1, 3))] for _ in range(r.choice([0, 1, 1, 2, 3]))]
    if r.random() < .5: L.append([f"{r.randint(1, 31):02d}{(q := r.choice('/-.'))}{r.randint(1, 12):02d}{q}{r.choice([r.randint(10, 30), r.randint(2010, 2030)])}", f"{r.randrange(24):02d}:{r.randrange(60):02d}"][:r.randint(1, 2)])
    if r.random() < .35: L.append([r.choice(["Tel", "Telp", "Bill No", "Invoice No", "Table", "Order"]) + colon, str(r.randint(10, 10 ** r.randint(2, 9)))])
    lay = r.randrange(5); s = nq = 0; line = r.random() < .5
    for _ in range(r.choice([1, 1, 2, 2, 3, 4, 5, 6, 8])):
        q = r.choice([1, 1, 1, 1, 2, 2, 3, r.randint(1, 12)]); p = r.choice([500, 1000, 1000]) * r.randint(2, 150) if big else r.choice([r.randint(50, 9999), 10 * r.randint(5, 900)])
        nm = words(r, docs, r.randint(1, 3)); nm = nm.upper() if up else nm; a = p * q; s += a; nq += q; Q = str(q) + (r.choice(["x", " x", "X"]) if r.random() < .3 else "")
        if lay == 0: L.append([Q, nm, m(a, False)])
        elif lay == 1: L += [[Q], [nm], [m(a, False)]]
        elif lay == 2: L += [[nm], [Q, "x" if Q[-1].isdigit() else "", m(p, False), m(a, False)]]
        elif lay == 3: L += [[nm], [r.choice(["@", "@ ", ""]) + m(p, False)], [m(a, False)]]
        else: L.append([nm, m(a, False)])
    lab = lambda x: case(r.choice(x)) + colon
    pair = (lambda t, v: L.append([t, v])) if r.random() < .8 else (lambda t, v: L.extend([[t], [v]]))
    t = s
    if r.random() < .55: pair(lab(SUB), m(s))
    if r.random() < .15: d = s // 10 // (100 if big else 1) * (100 if big else 1); pair(case("Discount") + colon, "-" + m(d)); t -= d
    if r.random() < .45: x = round(t * r.choice([.05, .06, .1, .1, .1, .11, .21])); pair(lab(TAX), m(x)); t += x
    if r.random() < .25: L.append([case(r.choice(["Items", "Total Qty", "Item(s)", "Qty"])) + colon, str(nq)])
    pair(lab(TOT), m(t))
    if r.random() < .75:
        u = r.choice([5000, 10000, 50000]) if big else r.choice([100, 500, 1000]); c = t if r.random() < .3 else (t // u + r.randint(1, 2)) * u
        pair(lab(CASH), m(c)); r.random() < .9 and pair(lab(CHG), m(c - t))
    if r.random() < .3: L.append([r.choice(["Thank You", "THANK YOU", "Terima Kasih", "Gracias por su visita", "Please come again"])])
    out = []
    for c in L:
        c = [x.strip() for x in c if x.strip()]; w = " ".join(c)
        if c and len(w) <= 32 and all(h in STOI for h in w): out.append(c)
    return out


def _job(a):
    seed, n, docs, fs = a; r = random.Random(seed); mono = [f for f in fs if any(m in Path(f).name.lower() for m in MONO)]; R = []
    for k in range(n):
        font = r.choice(mono if mono and r.random() < .5 else fs)
        for c in receipt(r, docs):
            im = render(r, c, font); x = np.full((H, WMAX), 255, np.uint8); x[:, :im.shape[1]] = im; t = " ".join(c); y = np.zeros(LMAX, np.uint8); y[:len(t)] = [STOI[h] for h in t]
            R.append((x, im.shape[1], y, len(t), seed * 1000 + k))
    return [np.array(v, t) for v, t in zip(zip(*R), (np.uint8, np.int16, np.uint8, np.uint8, np.int64))]


if __name__ == "__main__":
    n = int(sys.argv[1]); docs, fs = corpus(), fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); docs, fs = docs[len(docs) // 10:], fs[max(6, len(fs) // 8):]
    with Pool(12) as p: out = p.map(_job, [(9 * 10 ** 6 + i, 100, docs, fs) for i in range(n // 100)], chunksize=1)
    out = {q: np.concatenate([o[j] for o in out]) for j, q in enumerate(("X", "W", "Y", "L", "doc"))}; np.savez(D / "rdocs.npz", **out)
    r = random.Random(1)
    for _ in range(3): print([" ".join(c) for c in receipt(r, docs)])
    print("DOCSDONE", n, len(out["W"]), "lines")
