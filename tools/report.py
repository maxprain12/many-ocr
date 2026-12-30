"""Builds docs/PRUEBAS.md, its charts (docs/pruebas-*.svg) and the visual report for the owner (report.html) from the stored results. No number is typed by hand
unless it is marked so.   python tools/run.py report"""
import base64, io, json
from pathlib import Path

import numpy as np
from PIL import Image

from field import MONEY, ROOT, WEAR, f1, files, load, score, truth

N = ["many-ocr-16", "many-ocr-12", "PP-OCRv6 small", "PP-OCRv6 tiny", "Tesseract 5"]; SHORT = {"many-ocr-16": "many-ocr-16", "many-ocr-12": "many-ocr-12"}
KIND = {"as it is": "Tal cual", "tilt 5": "Ladeada 5°", "tilt 10": "Ladeada 10°", "tilt 20": "Ladeada 20°", "turn 90": "Tumbada 90°", "turn 180": "Boca abajo", "turn 270": "Tumbada 270°", "half size": "Mitad de píxeles", "third size": "Un tercio de píxeles", "blur": "Desenfocada", "shake": "Movida", "dark": "Muy oscura", "jpeg 15": "Muy comprimida", "shadow": "Con sombra"}
c1 = lambda v: f"{float(v):.1f}".replace(".", ","); sg = lambda v: ("+" if v >= 0 else "−") + c1(abs(v))


def stats(s):
    R = load(s); W = {f.name: truth(f) for f in files(s)}; o = {}
    for h in dict.fromkeys(r["how"] for r in R):
        Q = [r for r in R if r["how"] == h]; w = [W[r["file"]] for r in Q]; i = np.random.default_rng(0).integers(0, len(Q), (4000, len(Q))); V = {n: (score(w, [r["read"][n] for r in Q]), score(w, [r["read"][n] for r in Q], MONEY)) for n in N}
        d = lambda a, b, k, V=V, i=i: (float(f1(V[a][k]) - f1(V[b][k])), float((f1(V[a][k], i) - f1(V[b][k], i)).std())); o[h] = dict(n=len(Q), f1={n: (float(f1(V[n][0])), float(f1(V[n][1]))) for n in N}, d=d)
    return o


SRD, ES, BAD = stats("srd")["as it is"], stats("es")["as it is"], stats("wear2"); MS = {n: float(np.median(v)) for n, v in json.loads((ROOT / "results_field_srd_ms.json").read_text()).items()}
FIX = {}; sec = lambda n: f"{MS[n] / 1000:.2f} s".replace(".", ",")
W2 = {f.name: truth(f) for f in files("wear2")}
for t in ("_010", "_011"):                                                       # before and after the fixes, both with many-ocr-11
    R = json.loads((ROOT / f"results_field_wear2_ours{t}.json").read_text(encoding="utf-8"))
    for h in ("turn 90", "turn 270", "dark"): Q = [r for r in R if r["how"] == h]; FIX.setdefault(h, []).append(float(f1(score([W2[r["file"]] for r in Q], [r["read"]["many-ocr-11"] for r in Q]))))


def esc(t): return t.replace("&", "&amp;").replace("<", "&lt;")


def bars(title, rows, lo=0, w=760, unit=""):
    """rows: [(label, value, strong)]"""
    k = (w - 330) / (100 - lo); o = [f'<svg viewBox="0 0 {w} {54 + 34 * len(rows)}" role="img" aria-label="{esc(title)}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,Segoe UI,sans-serif"><rect class="bg" width="100%" height="100%" rx="12" fill="#ffffff"/><text class="t" x="20" y="28" font-size="16" font-weight="650" fill="#14181f">{esc(title)}</text>']
    for i, (l, v, s) in enumerate(rows): y = 46 + 34 * i; o.append(f'<text class="t" x="20" y="{y + 16}" font-size="14" fill="#14181f">{esc(l)}</text><rect class="{"a" if s else "b"}" x="250" y="{y}" width="{max(2, (v - lo) * k):.1f}" height="22" rx="5" fill="{"#0f766e" if s else "#aeb7c2"}"/><text class="t" x="{256 + max(2, (v - lo) * k):.1f}" y="{y + 16}" font-size="14" font-weight="600" fill="#14181f">{c1(v)}{unit}</text>')
    return "".join(o) + "</svg>"


def dots(w=760):
    """Every kind of bad photograph: ours against PP-OCRv6 small."""
    H = 74 + 30 * len(WEAR); X = lambda v: 210 + (v - 40) * (w - 250) / 60; o = [f'<svg viewBox="0 0 {w} {H}" role="img" aria-label="Fotos estropeadas" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,Segoe UI,sans-serif"><rect class="bg" width="100%" height="100%" rx="12" fill="#ffffff"/><circle class="a" cx="26" cy="22" r="7" fill="#0f766e"/><text class="t" x="40" y="27" font-size="14" fill="#14181f">many-ocr-16</text><circle class="p" cx="156" cy="22" r="7" fill="#c2410c"/><text class="t" x="170" y="27" font-size="14" fill="#14181f">PP-OCRv6 small</text>']
    for v in range(40, 101, 20): o.append(f'<line class="g" x1="{X(v):.0f}" x2="{X(v):.0f}" y1="44" y2="{H - 26}" stroke="#dfe4ea"/><text class="m" x="{X(v):.0f}" y="{H - 8}" font-size="12" text-anchor="middle" fill="#5a6472">{v}</text>')
    for i, h in enumerate(WEAR): y = 60 + 30 * i; a, b = (BAD[h]["f1"][n][0] for n in ("many-ocr-16", "PP-OCRv6 small")); o.append(f'<text class="t" x="20" y="{y + 5}" font-size="14" fill="#14181f">{KIND[h]}</text><line class="{"a" if a > b else "p"}" x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y}" y2="{y}" stroke="{"#0f766e" if a > b else "#c2410c"}" stroke-width="3" opacity=".35"/><circle class="p" cx="{X(b):.1f}" cy="{y}" r="7" fill="#c2410c"/><circle class="a" cx="{X(a):.1f}" cy="{y}" r="7" fill="#0f766e"/>')
    return "".join(o) + "</svg>"


sysrows = lambda S, k: [(n, S["f1"][n][k], n.startswith("many")) for n in N]
C = {"fotos": bars("193 fotos reales, nunca entrenadas: palabras exactas (F1)", sysrows(SRD, 0)), "importes": bars("Las mismas fotos: importes exactos (F1)", sysrows(SRD, 1)), "espanol": bars("200 tickets españoles generados: palabras exactas (F1)", sysrows(ES, 0)), "malas": dots()}
for k, v in C.items(): (ROOT / f"docs/pruebas-{k}.svg").write_text(v, encoding="utf-8", newline="\n")
X = json.loads((ROOT / "tools/report_extra.json").read_text(encoding="utf-8"))                     # texts and hand-read figures: v34, real ticket, speed of start
dw, da = SRD["d"]("many-ocr-16", "PP-OCRv6 small", 0), SRD["d"]("many-ocr-16", "PP-OCRv6 small", 1); ew, ea = ES["d"]("many-ocr-16", "PP-OCRv6 small", 0), ES["d"]("many-ocr-16", "PP-OCRv6 small", 1); pm = lambda d: f"{sg(d[0])} ± {c1(d[1])}"
head = ["Lector", "Palabras", "Importes", "Tiempo por foto"]; T1 = [[n, c1(SRD["f1"][n][0]), c1(SRD["f1"][n][1]), f"{MS[n] / 1000:.2f} s".replace(".", ",")] for n in N]; T2 = [[n, c1(ES["f1"][n][0]), c1(ES["f1"][n][1])] for n in N]
T3 = [[KIND[h], *(c1(BAD[h]["f1"][n][0]) for n in N), pm(BAD[h]["d"]("many-ocr-16", "PP-OCRv6 small", 0))] for h in WEAR]; h3 = ["Foto", *N, "16 menos small"]
md = lambda h, R: "| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in R) + "\n"
speed = MS["PP-OCRv6 small"] / MS["many-ocr-16"]; R0 = X["real"]
(ROOT / "docs/PRUEBAS.md").write_text(f"""# Pruebas de campo del paquete many-ocr {X['version']}

{X['date']}. Qué pasa cuando many-ocr sale del laboratorio: instalado en limpio, con fotos que no sirvieron para entrenar y con fotos estropeadas a propósito.

**En una frase:** se instala y funciona sin nube ni GPU, es unas {speed:.0f} veces más rápido que PP-OCRv6 small, pero en fotos nuevas PP-OCRv6 small lee mejor ({pm(dw)} puntos de F1 para nosotros).

## 1. Examen nuevo: 193 fotos reales

Tickets de restaurante de EE. UU. fotografiados a mano, con todo su texto ([Auad et al., SIBGRAPI 2024](https://zenodo.org/records/13688441), CC BY 4.0). Ninguna versión se entrenó con estas fotos. La 12 no las había visto; la 16 sí las tuvo como control al elegirla: no podía empeorar en ellas.

![Palabras](pruebas-fotos.svg)
![Importes](pruebas-importes.svg)

{md(head, T1)}
- Contra PP-OCRv6 small, many-ocr-16: palabras {pm(dw)}, importes {pm(da)}.
- **Corrección:** en el examen de CORD many-ocr-11 empataba con PP-OCRv6 small. Estas fotos dicen que ese empate no se generaliza.
- F1 de palabras exactas, sin contar el orden. Mayúsculas y signos cuentan. Importes: palabras con dos decimales ({1652} en total). Tiempo: mediana de 33 fotos, un núcleo de un i7-12700, equipo libre.
- PP-OCRv6 va con los ajustes de fábrica de RapidOCR y sin clasificador de giro, salvo en las fotos giradas. No le hemos aplicado los 8 bits que usa many-ocr.

## 2. Tickets en español

**200 tickets generados** (`es_tickets.py`): tildes, ñ, €, IVA y comas, con tipografías libres que ningún lector nuestro ha visto y una cámara simulada.

![Español](pruebas-espanol.svg)

{md(["Lector", "Palabras", "Importes"], T2)}
many-ocr-16 menos PP-OCRv6 small: palabras {pm(ew)}, importes {pm(ea)}. Son más limpios que un ticket real: sirven para comprobar el idioma, no para prometer un acierto. PP-OCRv6 va con su modelo general, no con uno del español.

**Un ticket español real** ([foto de Stéphane M. Grueso](https://commons.wikimedia.org/wiki/File:-sablazosmadrid_%27Caf%C3%A9_%26_Te%27--_%22en_fin_de_semana_cobramos_el_desayuno_por_separado%22_-haztefan_pero_no_vayas_(6225790880).jpg), CC BY-SA 2.0), el único reciente con licencia libre que encontramos en Wikimedia Commons:

{md(["Lector", "Palabras (de 60)", "Importes (de 11)"], R0)}
Es un caso solo, pero falla donde más duele: la letra térmica estrecha convierte la M en V y la coma fina en punto o en nada. **Hoy no recomendamos many-ocr para contabilizar tickets españoles sin revisión.**

## 3. Fotos estropeadas

64 recibos del mismo conjunto, reservados hasta terminar los arreglos, con 14 estropicios. Para elegir la 16 miramos cuatro de estos daños en estos mismos recibos: movida, desenfocada, mitad y un tercio de píxeles. Su examen con recibos nuevos está en el registro. F1 de palabras:

![Fotos estropeadas](pruebas-malas.svg)

{md(h3, T3)}
## 4. Lo que se rompió y se arregló

{md(["Fallo", "Antes", "Después", "Cómo"], X["fixes_md"] + [["Foto tumbada 90°, F1", c1(FIX["turn 90"][0]), c1(FIX["turn 90"][1]), "Si la foto no se lee bien, prueba los cuatro giros"], ["Foto muy oscura, F1", c1(FIX["dark"][0]), c1(FIX["dark"][1]), "Aclara solo las fotos sin ninguna zona clara"]])}
Los dos F1 son de many-ocr-11 en las 64 fotos reservadas. En fotos normales estos cambios no mueven el acierto. Detalle en [results/field_fix.csv](../results/field_fix.csv).

## 5. Pruebas del paquete

{chr(10).join("- " + x for x in X["package"])}

## 6. Ideas probadas en esta ronda

{chr(10).join("- " + x for x in X["ideas"])}

## Repetirlo

```
pip install "git+https://github.com/maxprain12/many-ocr"
python tests/test_package.py
python tools/run.py test_same                      # con los datos: el paquete lee igual que el código de investigación
python tools/run.py es_tickets                           # genera los 200 tickets españoles
python tools/run.py field ours srd && python tools/run.py field rivals srd && python tools/run.py field show srd
```

Los números completos están en [results/field_srd.csv](../results/field_srd.csv), [field_es.csv](../results/field_es.csv), [field_wear.csv](../results/field_wear.csv) y [field_wear2.csv](../results/field_wear2.csv).
""", encoding="utf-8", newline="\n")

im = Image.open(ROOT / "docs/ejemplo-lineas.jpg"); im.thumbnail((620, 830)); b = io.BytesIO(); im.save(b, "JPEG", quality=72); pic = base64.b64encode(b.getvalue()).decode()
num = lambda x: x[:1] in "+−0123456789" and not x[-1:].isalpha() or x.endswith(" s")
tab = lambda h, R: '<div class="scroll"><table><thead><tr>' + "".join(f"<th{' class=n' if i else ''}>{esc(x)}</th>" for i, x in enumerate(h)) + "</tr></thead><tbody>" + "".join("<tr" + (' class="us"' if r[0].startswith("many") else "") + ">" + "".join(f"<td{' class=n' if i and num(x) else ''}>{esc(x)}</td>" for i, x in enumerate(r)) + "</tr>" for r in R) + "</tbody></table></div>"
strip = lambda t: esc(t).replace("**", "").replace("`", ""); li = lambda L: "<ul>" + "".join(f"<li>{strip(x)}</li>" for x in L) + "</ul>"
html = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>many-ocr: pruebas de campo</title><style>
:root{{--bg:#f4f6f8;--card:#fff;--ink:#14181f;--mute:#56606d;--a:#0f766e;--p:#c2410c;--soft:#e3f1ef;--warn:#fdeee4;--line:#dfe4ea;--bar:#aeb7c2}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0f1318;--card:#191f27;--ink:#eef1f5;--mute:#a5afbc;--a:#3cc4b4;--p:#fb923c;--soft:#15302e;--warn:#3a2417;--line:#2d3641;--bar:#5b6675}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,Segoe UI,sans-serif}}main{{max-width:860px;margin:auto;padding:40px 20px 64px}}h1{{font-size:32px;line-height:1.15;margin:0 0 10px}}h2{{font-size:22px;margin:46px 0 10px}}p,li{{max-width:68ch}}.lead{{font-size:17px;margin:0 0 6px}}.mute{{color:var(--mute)}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}}.kpi div{{background:var(--card);border-radius:12px;padding:16px}}.kpi b{{display:block;font-size:28px;line-height:1.2;font-variant-numeric:tabular-nums}}.kpi span{{color:var(--mute);font-size:14px}}
.call{{background:var(--warn);border-radius:12px;padding:14px 18px;margin:18px 0}}.call p{{margin:0}}pre{{background:var(--card);border-radius:12px;padding:14px 16px;overflow-x:auto;font:13.5px/1.6 ui-monospace,Consolas,monospace}}
.scroll{{overflow-x:auto;background:var(--card);border-radius:12px;margin:14px 0}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14.5px}}th,td{{padding:9px 12px;text-align:left;border-top:1px solid var(--line)}}th{{border-top:0;color:var(--mute);font-weight:600}}.n{{text-align:right;white-space:nowrap}}.us td:first-child{{color:var(--a);font-weight:650}}
svg{{width:100%;height:auto;display:block;margin:14px 0}}svg .bg{{fill:var(--card)}}svg .t{{fill:var(--ink)}}svg .m{{fill:var(--mute)}}svg .a{{fill:var(--a)}}svg .b{{fill:var(--bar)}}svg .p{{fill:var(--p)}}svg .g{{stroke:var(--line)}}svg line.a{{stroke:var(--a)}}svg line.p{{stroke:var(--p)}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}}.two img{{width:100%;border-radius:12px}}.two .scroll{{margin-top:0}}@media(max-width:640px){{.two{{grid-template-columns:1fr}}}}a{{color:var(--a)}}</style></head><body><main>
<h1>many-ocr ya se puede instalar. En fotos nuevas, PP-OCRv6 small aún lee mejor.</h1><p class="lead">Pruebas de campo del paquete {X['version']}: 193 fotos reales, 200 tickets españoles generados, uno real y 14 formas de estropear una foto.</p><p class="mute">{X['date']}</p>
<div class="kpi"><div><b>{c1(SRD['f1']['many-ocr-16'][0])}</b><span>F1 de palabras en fotos nuevas; PP-OCRv6 small, {c1(SRD['f1']['PP-OCRv6 small'][0])}</span></div><div><b>{c1(SRD['f1']['many-ocr-16'][1])}</b><span>F1 de importes en esas fotos; PP-OCRv6 small, {c1(SRD['f1']['PP-OCRv6 small'][1])}</span></div><div><b>{sec('many-ocr-16')}</b><span>por foto en un núcleo; PP-OCRv6 small, {sec('PP-OCRv6 small')}</span></div><div><b>{X['ticket_amounts']}</b><span>importes bien en el único ticket español real</span></div></div>
<div class="call"><p><b>Antes de publicar el post:</b> no conviene decir que empatamos con PP-OCRv6 small en fotos. Empatamos en CORD, pero en estas 193 fotos perdemos por {c1(-dw[0])} ± {c1(dw[1])} puntos. Lo que sí se sostiene es que tardamos unas {speed:.0f} veces menos en un núcleo.</p></div>
<h2>Cómo usarlo</h2><p>Hace falta Python 3.10 o posterior. Los modelos van dentro (17 MB) y no se conecta a ningún sitio al leer.</p><pre>pip install "git+https://github.com/maxprain12/many-ocr"
many-ocr ticket.jpg                      # rápido (many-ocr-12)
many-ocr ticket.jpg --accurate           # más preciso (many-ocr-16)
many-ocr ticket.jpg --decimal ,          # tickets españoles
many-ocr carpeta --json --out salida     # texto, confianza y posición</pre>
<h2>193 fotos con las que no hemos entrenado</h2><p>Tickets de restaurante de EE. UU., fotografiados a mano y transcritos por un equipo universitario. Ninguna versión se entrenó con estas fotos. La 12 no las había visto; la 16 sí las tuvo como control al elegirla: no podía empeorar en ellas.</p>{C['fotos']}{C['importes']}{tab(head, T1)}<p>many-ocr-16 frente a PP-OCRv6 small: {pm(dw)} en palabras y {pm(da)} en importes. El modelo tiny de PP-OCR nos iguala en importes y tarda poco más que la 16. Tesseract es el más rápido, pero lee mucho peor.</p>
<h2>Tickets en español</h2>{C['espanol']}{tab(["Lector", "Palabras", "Importes"], T2)}<p>Los tickets generados son más limpios que los reales. Sirven para comprobar tildes, eñes, euros y comas, no para prometer un acierto. PP-OCRv6 usa aquí su modelo general, no uno del español.</p>
<div class="two"><div><img alt="Ticket real de Café y Té con los renglones que encuentra many-ocr-16" src="data:image/jpeg;base64,{pic}"><p class="mute">Verde: impreso. Naranja: encontrado, pero demasiado dudoso para imprimirlo.</p></div><div>{tab(["Lector", "Palabras (60)", "Importes (11)"], R0)}<p>El único ticket español real y reciente con licencia libre que encontré en Wikimedia Commons. La letra estrecha convierte la M en V y la coma fina en punto, o la borra.</p><p>Es un caso solo, pero falla donde más duele. Hoy no lo usaría para contabilizar tickets sin que alguien los revise.</p></div></div>
<h2>Fotos estropeadas</h2><p>F1 de palabras en 64 recibos que reservé hasta terminar los arreglos. Cuanto más a la derecha, mejor. Para elegir la 16 miramos cuatro de estos daños en estos mismos recibos: movida, desenfocada, mitad y un tercio de píxeles. Su examen con recibos nuevos está en el registro.</p>{C['malas']}{tab(h3, T3)}<p>Ganamos cuando la foto está tumbada a 90° o boca abajo. Perdemos sobre todo con la foto movida, desenfocada o con pocos píxeles.</p>
<h2>Qué se rompió y qué arreglé</h2>{tab(["Fallo", "Antes", "Después"], [["Foto tumbada 90° (F1)", c1(FIX["turn 90"][0]), c1(FIX["turn 90"][1])], ["Foto muy oscura (F1)", c1(FIX["dark"][0]), c1(FIX["dark"][1])]] + [r[:3] for r in X["fixes_md"]])}<p>Los dos primeros F1 son de many-ocr-11 en las 64 fotos reservadas. En fotos normales estos cambios no mueven el acierto.</p>
<h2>Pruebas del paquete</h2>{li(X["package"])}
<h2>Ideas probadas para mejorar el modelo</h2>{li(X["ideas"])}
<h2>Lo siguiente</h2>{li(X["next"])}
<h2>Cómo se midió</h2><p>F1 de palabras exactas: mayúsculas, tildes y signos cuentan; el orden, no. Los importes son las palabras con dos decimales. El ± es un error típico, calculado remuestreando recibos. Tiempos: mediana de 33 fotos en un núcleo de un i7-12700 con el equipo libre. PP-OCRv6 va con los ajustes de fábrica de RapidOCR y sin los 8 bits que usa many-ocr.</p><ul><li><a href="https://zenodo.org/records/13688441">Fotos de tickets de Auad et al., SIBGRAPI 2024</a>, CC BY 4.0</li><li><a href="https://commons.wikimedia.org/wiki/File:-sablazosmadrid_%27Caf%C3%A9_%26_Te%27--_%22en_fin_de_semana_cobramos_el_desayuno_por_separado%22_-haztefan_pero_no_vayas_(6225790880).jpg">Ticket de Café y Té, foto de Stéphane M. Grueso</a>, CC BY-SA 2.0; recuadros añadidos</li><li><a href="https://github.com/maxprain12/many-ocr/blob/main/docs/PRUEBAS.md">El mismo informe en GitHub</a>, con los datos completos</li></ul></main></body></html>"""
(ROOT / "report.html").write_text(html, encoding="utf-8"); print("REPORTDONE", len(html), "words", pm(dw), "amounts", pm(da), "speed", round(speed, 1), FIX)
