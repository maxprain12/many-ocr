"""results/pages.csv -> docs/paginas.svg: whole-page F1 against one-core time per page.  python chart_pages.py"""
import csv, math
from pathlib import Path

R = Path(__file__).resolve().parent; rows = list(csv.DictReader(open(R / "results/pages.csv", encoding="utf-8")))
COL = {"many-ocr": "#1f6f6b", "Tesseract": "#c0392b", "PP-OCR": "#a8650f"}; W, H, LO, HI, MS = 1000, 470, 40, 95, (100, 5000)
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Segoe UI, system-ui, sans-serif"><rect width="{W}" height="{H}" fill="#fff"/><text x="20" y="32" font-size="20" font-weight="700" fill="#111">Páginas enteras: acierto frente a tiempo en un núcleo de CPU (i7-12700)</text>']
for p, (key, title) in enumerate((("sroie", "SROIE: 353 recibos escaneados"), ("cord", "CORD: 100 fotos de recibos, nunca entrenado"))):
    x0, w, y0, h = 50 + p * 490, 430, 85, 310; X = lambda m: x0 + w * math.log(m / MS[0]) / math.log(MS[1] / MS[0]); Y = lambda v: y0 + h * (HI - v) / (HI - LO)
    o.append(f'<text x="{x0}" y="66" font-size="14" font-weight="600" fill="#111">{title}</text>')
    for v in range(40, 95, 10): o.append(f'<path d="M{x0} {Y(v):.1f}H{x0 + w}" stroke="#e6e6e6"/><text x="{x0 - 8}" y="{Y(v) + 4:.1f}" font-size="12" text-anchor="end" fill="#555">{v}</text>')
    for m in (100, 200, 500, 1000, 2000, 5000): o.append(f'<text x="{X(m):.1f}" y="{y0 + h + 18}" font-size="12" text-anchor="middle" fill="#555">{f"{m / 1000:g}".replace(".", ",")}</text>')
    o.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 38}" font-size="12" text-anchor="middle" fill="#555">segundos por página, mediana (escala logarítmica)</text>')
    for r in rows:
        if r["set"] != key or r["system"] in ("many-ocr-10", "many-ocr-11", "many-ocr-13", "many-ocr-14", "many-ocr-15", "many-ocr-17"): continue      # in the table: replaced, or not confirmed by the exam
        c = next(v for k, v in COL.items() if r["system"].startswith(k)); new = r["system"] in ("many-ocr-16", "many-ocr-12"); x, y, f = X(float(r["ms_page_median"])), Y(float(r["f1"])), f'{float(r["f1"]):.1f}'.replace(".", ","); end = x > x0 + w * .75; dy = (-32 if r["system"] == "many-ocr-16" or key == "cord" else -14) - (22 if r["system"] == "many-ocr-16" and key == "cord" else 0) if new else {"many-ocr-08": 32, "many-ocr-09": 20, "many-ocr-10": 8, "PP-OCRv6 small": -12 if key == "cord" else 4}.get(r["system"], 4)
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7 if new else 5}" fill="{c}"/><text x="{x + (-11 if end else 11):.1f}" y="{y + dy:.1f}" font-size="13" text-anchor="{"end" if end else "start"}" fill="{c}"{" font-weight=" + chr(34) + "700" + chr(34) if new else ""}>{r["system"]} {f}</text>')
o.append(f'<text x="20" y="{H - 14}" font-size="12" fill="#444">F1 de palabras exactas, sin contar el orden. Rivales con sus ajustes de fábrica. Con otros recibos de SROIE sí hemos entrenado. El tiempo es de 58 páginas de los dos juegos.</text></svg>')
(R / "docs/paginas.svg").write_text("\n".join(o), encoding="utf-8", newline="\n"); print("ok")
