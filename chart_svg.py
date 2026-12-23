"""results/lines.csv -> docs/pareto.svg: line accuracy against one-core latency, one panel per test set.  python chart_svg.py"""
import csv
from html import escape
from pathlib import Path

R = Path(__file__).resolve().parent
COL = {"many-ocr": "#1f6f6b", "Tesseract": "#c0392b", "PP-OCR": "#b7791f", "OCRia": "#5b3fa8"}
SETS = (("sroie", "SROIE: recibos escaneados"), ("cord", "CORD: fotos de recibos"), ("synthetic", "Líneas sintéticas"))
SKIP = ("(x48)", "reader S", "no diffusion")                  # in the table, not in the chart
PW, PH, X0, Y0 = 400, 300, 56, 70


def main():
    rows = list(csv.DictReader(open(R / "results/lines.csv", encoding="utf-8")))
    W = len(SETS) * PW + 20; o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 440" font-family="system-ui,sans-serif" font-size="11" fill="#555">',
                                  f'<rect width="{W}" height="440" fill="#fff"/>',
                                  '<text x="20" y="30" font-size="20" font-weight="700" fill="#111">Acierto frente a latencia en un núcleo de CPU (i7-12700)</text>']
    for p, (key, title) in enumerate(SETS):
        x0 = X0 + p * PW; w = PW - 80; q = [r for r in rows if r["set"] == key and not r["system"].endswith(SKIP)]; lo, hi, mx = 30, 95, 30
        X = lambda v: x0 + w * v / mx; Y = lambda v: Y0 + PH * (hi - v) / (hi - lo)
        o.append(f'<text x="{x0}" y="{Y0 - 14}" font-size="14" font-weight="600" fill="#111">{title}</text>')
        for v in range(30, 100, 10):
            o.append(f'<path d="M{x0} {Y(v):.0f}h{w}" stroke="#e3e3e3"/><text x="{x0 - 8}" y="{Y(v) + 4:.0f}" text-anchor="end">{v}</text>')
        for v in (0, 10, 20, 30): o.append(f'<text x="{X(v):.0f}" y="{Y0 + PH + 18}" text-anchor="middle">{v}</text>')
        o.append(f'<text x="{x0 + w / 2:.0f}" y="{Y0 + PH + 36}" text-anchor="middle">ms por línea</text>')
        best, fr = -1, []                                       # frontier: nothing is both faster and more accurate
        for r in sorted(q, key=lambda r: float(r["ms"])):
            if float(r["line_acc"]) > best: best = float(r["line_acc"]); fr.append(r)
        o.append('<path fill="none" stroke="#999" stroke-dasharray="4 4" d="M' + "L".join(f'{X(float(r["ms"])):.1f} {Y(float(r["line_acc"])):.1f}' for r in fr) + '"/>')
        used = []
        for r in sorted(q, key=lambda r: -float(r["line_acc"])):
            x, y = X(float(r["ms"])), Y(float(r["line_acc"])); c = next(v for k, v in COL.items() if r["system"].startswith(k)); right = float(r["ms"]) > 15
            ty = y + 4
            n = 6.3 * (len(r["system"]) + 5); a = x - 9 - n if right else x + 9
            while any(abs(ty - u) < 14 and a < d and c0 < a + n for u, c0, d in used): ty += 2
            used.append((ty, a, a + n))
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{c}"/><text x="{x + (-9 if right else 9):.1f}" y="{ty:.1f}" fill="{c}" text-anchor="{"end" if right else "start"}">{escape(r["system"])} {float(r["line_acc"]):.1f}</text>')
    o.append('<text x="20" y="430" font-size="12">Líneas leídas sin ningún error (%). SROIE sin distinguir mayúsculas. Discontinua: frontera de Pareto entre los sistemas medidos.</text></svg>')
    (R / "docs").mkdir(exist_ok=True); (R / "docs/pareto.svg").write_text("\n".join(o) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
