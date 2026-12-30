"""200 generated Spanish tickets with their exact text, for field.py.   python tools/run.py es_tickets   ->  data/es/*.jpg + *.txt
A test, never training: open typefaces that no many-ocr version has seen (Google Fonts, OFL), its own page layouts and its own camera, not the ones of
detect.py or fold.py. Invented shops, addresses and tax numbers. Generated tickets are cleaner than real ones: read the result as a check of Spanish
(accents, commas, euros), not as a forecast for real photographs."""
import math, random, urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]; OUT, FONTS = ROOT / "data/es", ROOT / "data/es_fonts"; RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
F = ["vt323/VT323-Regular.ttf", "sharetechmono/ShareTechMono-Regular.ttf", "ibmplexmono/IBMPlexMono-Regular.ttf", "ibmplexmono/IBMPlexMono-Medium.ttf", "spacemono/SpaceMono-Regular.ttf", "courierprime/CourierPrime-Regular.ttf", "courierprime/CourierPrime-Bold.ttf",
     "anonymouspro/AnonymousPro-Regular.ttf", "ptmono/PTM55FT.ttf", "cousine/Cousine-Regular.ttf", "firamono/FiraMono-Regular.ttf"]
SHOP = ["SUPERMERCADOS LA ENCINA", "Panadería Ibáñez", "CAFETERÍA EL RINCÓN", "Bar Peñalara", "FERRETERÍA MUÑOZ E HIJOS", "Restaurante Casa Begoña", "ULTRAMARINOS GARCÉS", "Farmacia Núñez Oña", "Librería Alcázar", "AUTOSERVICIO EL PINO", "Mesón Castaño", "Frutería Lucía", "ESTACIÓN DE SERVICIO MIÑO", "Pastelería Güell", "CARNICERÍA HNOS. LEÓN"]
STREET = ["C/ Mayor, 14", "Avda. de la Constitución, 27", "Pza. España, 3", "C/ Peñuelas, 8 bajo", "Paseo Marítimo, 112", "Ctra. de Logroño, km 4", "C/ Núñez de Balboa, 41", "Rúa do Vilar, 9", "C/ Alcalde José Ramón, 5"]
TOWN = ["28013 Madrid", "39001 Santander", "41004 Sevilla", "15705 Santiago de Compostela", "26001 Logroño", "29015 Málaga", "24003 León", "06001 Badajoz", "33206 Gijón", "11003 Cádiz", "48005 Bilbao"]
FOOD = ["LECHE SEMIDESNATADA 1L", "PAN DE MOLDE", "JAMÓN SERRANO 100G", "PIÑA NATURAL", "PLÁTANO DE CANARIAS", "ACEITE OLIVA V.E. 1L", "HUEVOS CAMPEROS 12U", "CAFÉ MOLIDO MEZCLA", "YOGUR LIMÓN PACK-4", "ATÚN CLARO ACEITE", "PIMENTÓN DULCE", "CHAMPÚ ANTICASPA", "PAPEL HIGIÉNICO 12R", "TOMATE RAMA", "BOLSA PLÁSTICO", "AZÚCAR BLANCO 1KG", "SALMÓN AHUMADO", "QUESO CURADO", "Café con leche", "Tostada con tomate", "Caña", "Ración de calamares", "Menú del día", "Tortilla española", "Agua mineral 50cl", "Croquetas jamón", "Ensalada César", "Café solo", "Bocadillo de lomo", "Pincho de tortilla", "Piñones 50g", "Champiñón laminado", "Lejía 2L", "Pilas AA", "Bombilla LED 9W", "Detergente líquido"]


def eur(v): s = f"{v:,.2f}"; return s.replace(",", "_").replace(".", ",").replace("_", ".")


def ticket(r):
    """[(columns, kind)]: left / left, right / centred"""
    n = r.randint(100, 999); L = [([r.choice(SHOP)], "big")]; add = lambda k, *c: L.append((list(c), k)); L0 = r.choice("AB"); day = f"{r.randint(1, 28):02d}/{r.randint(1, 12):02d}/{r.choice(['2025', '2026', '26'])}"; hour = f"{r.randint(8, 22):02d}:{r.randrange(60):02d}"
    add("c", r.choice(STREET)); add("c", r.choice(TOWN)); add("c", f"{r.choice(['CIF', 'NIF', 'C.I.F.:'])} B{r.randrange(10 ** 7, 10 ** 8)}")
    if r.random() < .6: add("c", f"Tel. 9{r.randint(10, 99)} {r.randint(100, 999)} {r.randint(100, 999)}")
    add("gap"); add("l", r.choice(["FACTURA SIMPLIFICADA", "Factura simplificada", "TIQUE"]) + f" {L0}{r.randint(1, 9)}-{r.randrange(10 ** 5):05d}"); add("lr", day, hour)
    if r.random() < .5: add("lr", f"Mesa: {r.randint(1, 30)}", f"Le atendió: {r.choice(['María', 'José', 'Íñigo', 'Begoña', 'Andrés', 'Inés'])}")
    add("rule"); add("lr", r.choice(["Descripción", "DESCRIPCIÓN", "Artículo"]), r.choice(["Importe", "IMPORTE", "Importe €"])); tot = 0
    for _ in range(r.randint(2, 13)):
        q = r.choice([1, 1, 1, 2, 3, 6]); p = r.choice([r.randint(35, 999), r.randint(100, 2500)]) / 100; tot += round(q * p, 2); add("lr", f"{q} {r.choice(FOOD)}", eur(q * p))
        if q > 1 and r.random() < .5: add("l", f"   {q} x {eur(p)}")
    add("rule"); add("biglr", r.choice(["TOTAL", "TOTAL €", "TOTAL A PAGAR", "Total (€)"]), eur(tot) + r.choice(["", " €", " EUR"]))
    v = r.choice([10, 10, 21, 4]); base = round(tot / (1 + v / 100), 2); add("gap"); add("lr", r.choice(["Base imponible", "BASE IMP."]), eur(base)); add("lr", f"IVA {v}%" if r.random() < .5 else f"I.V.A. {v},00 %", eur(tot - base))
    if r.random() < .5: k = math.ceil(tot / 5) * 5; add("lr", "Efectivo", eur(k)); add("lr", "Cambio", eur(k - tot))
    else: add("lr", r.choice(["Tarjeta crédito", "TARJETA", "Tarjeta débito"]), eur(tot)); add("l", f"**** **** **** {r.randint(1000, 9999)}")
    add("gap"); add("c", r.choice(["¡GRACIAS POR SU VISITA!", "Gracias por su compra", "IVA INCLUIDO", "¿Quiere opinar? Escríbanos", "Vuelva pronto"]))
    if r.random() < .5: add("c", r.choice(["Devoluciones: 15 días con tique", "No se admiten cambios sin tique", "Horario: 9:00 a 21:30 h"]))
    return L


def paper(r, L, fonts):
    s = r.randint(24, 34); name = r.choice(fonts); f, b = ImageFont.truetype(str(name), s), ImageFont.truetype(str(name), round(s * r.uniform(1.15, 1.6))); W = int(f.getlength("0") * r.choice([34, 38, 42])) + 60; lh = s * r.uniform(1.1, 1.4); ink = r.randint(15, 95)
    im = Image.new("L", (W, int(len(L) * lh * 1.35) + 200), r.randint(238, 253)); d = ImageDraw.Draw(im); y = 40; T = []
    for c, k in L:
        g = b if k.startswith("big") else f
        if k == "gap": y += lh * .6; continue
        if k == "rule": d.line((30, y + lh / 2, W - 30, y + lh / 2), fill=ink, width=2); y += lh; continue
        if k in ("big", "c"):
            while g.getlength(c[0]) > W - 50: g = ImageFont.truetype(str(name), g.size - 1)
            d.text(((W - g.getlength(c[0])) / 2, y), c[0], font=g, fill=ink)
        else:
            if len(c) > 1:
                while g.getlength(c[0]) + g.getlength(c[1]) > W - 80: c[0] = c[0][:-1].rstrip()
                d.text((W - 30 - g.getlength(c[1]), y), c[1], font=g, fill=ink)
            d.text((30, y), c[0], font=g, fill=ink)
        T.append(" ".join(c)); y += lh * g.size / s
    return np.asarray(im.crop((0, 0, W, int(y) + 50))), "\n".join(T)


def camera(r, n, a):
    """Curled paper, seen at an angle, on a table, under one lamp."""
    h, w = a.shape; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); amp, per, ph = r.uniform(0, 9), r.uniform(.6, 1.6) * h, r.uniform(0, 6); a = cv2.remap(a, X + amp * np.sin(Y * 6.283 / per + ph), Y + r.uniform(0, 7) * np.sin(X * 3.1416 / w), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    k = r.uniform(1100, 2000) / h; H, W = int(h * k * 1.18), int(w * k * r.uniform(1.15, 1.7)); base = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32); c = np.array([W / 2, H / 2]); t = math.radians(r.gauss(0, 3.5)); R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    q = ((base - [w / 2, h / 2]) * k) @ R + c + n.uniform(-.025, .025, (4, 2)) * [W, H]; M = cv2.getPerspectiveTransform(base, q.astype(np.float32))
    tone = n.uniform(40, 190, 3); bg = np.ones((H, W, 3), np.float32) * tone + cv2.resize(n.normal(0, 14, (H // 6 + 1, 8)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    p = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC).astype(np.float32); m = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))[..., None]; o = bg * (1 - m) + p[..., None] * n.uniform(.93, 1, 3) * m
    g = r.uniform(0, 6.283); x = np.linspace(-1, 1, W)[None] * math.cos(g) + np.linspace(-1, 1, H)[:, None] * math.sin(g); o = o * (r.uniform(.62, 1) + r.uniform(0, .28) * x)[..., None]
    o = cv2.GaussianBlur(o, (0, 0), r.uniform(.4, 1.6)) + n.normal(0, r.uniform(1, 7), o.shape); return np.clip(o, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); FONTS.mkdir(exist_ok=True); fonts = []
    for f in F:
        p = FONTS / f.split("/")[1]
        if not p.exists():
            try: p.write_bytes(urllib.request.urlopen(RAW + f, timeout=30).read())
            except Exception as e: print("no font", f, e); continue
        fonts.append(p)
    print("fonts", len(fonts))
    for i in range(200):
        r, n = random.Random(9000 + i), np.random.default_rng(9000 + i); a, t = paper(r, ticket(r), fonts); im = camera(r, n, a)
        Image.fromarray(im).save(OUT / f"es{i:03d}.jpg", quality=r.randint(60, 92)); (OUT / f"es{i:03d}.txt").write_text(t, encoding="utf-8")
    T = [Image.open(OUT / f"es{i:03d}.jpg") for i in range(5)]; [x.thumbnail((380, 900)) for x in T]; S = Image.new("RGB", (1900, 900), "white"); [S.paste(x, (380 * i, 0)) for i, x in enumerate(T)]; S.save(ROOT / "es_sheet.png"); print("ESDONE")
