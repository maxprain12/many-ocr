"""results/lines.csv -> docs/pareto.svg: line accuracy against one-core latency, one panel per test set.  python tools/run.py chart_svg"""
import csv, math
from html import escape
from pathlib import Path

R = Path(__file__).resolve().parents[1]
COL = {"many-ocr": "#1f6f6b", "Tesseract": "#c0392b", "PP-OCR": "#a8650f", "OCRia": "#5b3fa8"}
SETS = (("sroie", "SROIE: recibos escaneados"), ("cord", "CORD: fotos de recibos"), ("synthetic", "Líneas sintéticas"))
SKIP = ("(x48)", "reader S", "reader B", "many-ocr-02", "many-ocr-03 reader", "many-ocr-05", "many-ocr-06", "many-ocr-07", "many-ocr-08", "many-ocr-09", "many-ocr-13", "many-ocr-14", "many-ocr-16", "many-ocr-17", "many-ocr-18", "no diffusion")    # in the table, not in the chart
SHORT = (" reader", " latin mobile", " latin", " spa+eng")
PW, PH, X0, Y0, LO, HI, MS = 400, 330, 50, 76, 40, 95, (1, 40)


def main():
    rows = list(csv.DictReader(open(R / "results/lines.csv", encoding="utf-8")))
    last = max(r["system"] for r in rows if r["system"].startswith("many-ocr-") and not r["system"].endswith(SKIP))
    W = len(SETS) * PW + 10; o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 480" font-family="system-ui,sans-serif" font-size="12" fill="#555">',
                                  f'<rect width="{W}" height="480" fill="#fff"/>',
                                  '<text x="20" y="32" font-size="20" font-weight="700" fill="#111">Acierto frente a latencia en un núcleo de CPU (i7-12700)</text>']
    for p, (key, title) in enumerate(SETS):
        x0 = X0 + p * PW; w = PW - 60; q = [r for r in rows if r["set"] == key and not r["system"].endswith(SKIP)]
        X = lambda v: x0 + w * math.log(v / MS[0]) / math.log(MS[1] / MS[0]); Y = lambda v: Y0 + PH * (HI - v) / (HI - LO)
        o.append(f'<text x="{x0}" y="{Y0 - 14}" font-size="14" font-weight="600" fill="#111">{title}</text>')
        for v in range(LO, HI, 10):
            o.append(f'<path d="M{x0} {Y(v):.0f}h{w}" stroke="#e8e8e8"/><text x="{x0 - 8}" y="{Y(v) + 4:.0f}" text-anchor="end">{v}</text>')
        for v in (1, 2, 5, 10, 20, 40): o.append(f'<text x="{X(v):.0f}" y="{Y0 + PH + 18}" text-anchor="middle">{v}</text>')
        o.append(f'<text x="{x0 + w / 2:.0f}" y="{Y0 + PH + 38}" text-anchor="middle">ms por línea (escala logarítmica)</text>')
        best, fr = -1, []                                       # frontier: nothing is both faster and more accurate
        for r in sorted(q, key=lambda r: (float(r["ms"]), -float(r["line_acc"]))):
            if float(r["line_acc"]) > best: best = float(r["line_acc"]); fr.append(r)
        o.append('<path fill="none" stroke="#bbb" stroke-dasharray="4 4" d="M' + "L".join(f'{X(float(r["ms"])):.1f} {Y(float(r["line_acc"])):.1f}' for r in fr) + '"/>')
        dots = [(X(float(r["ms"])), Y(float(r["line_acc"]))) for r in q]; boxes = []
        for (x, y), r in sorted(zip(dots, q), key=lambda t: t[1]["system"] != last):
            n = r["system"]; new = n == last
            for s in SHORT: n = n.replace(s, "")
            t = f'{n} {float(r["line_acc"]):.1f}'; c = next(v for k, v in COL.items() if n.startswith(k)); tw = (7.8 if new else 6.9) * len(t); cand = []
            for dy in (4, -10, 18, -24, 32, -38, 46, -52, 60):            # nearest free place; next to the dot first
                for x1 in (x + 10, x - 10 - tw) + ((x - tw / 2,) if dy != 4 else ()):
                    b = (x1, y + dy - 10, x1 + tw, y + dy + 3)
                    hit = 3 * sum(b[0] < u[2] and u[0] < b[2] and b[1] < u[3] and u[1] < b[3] for u in boxes) + sum(b[0] - 6 < u < b[2] + 6 and b[1] - 6 < v < b[3] + 6 for u, v in dots)
                    cand.append((hit + 5 * (b[0] < x0 - 4 or b[2] > x0 + w + 14), abs(dy - 4), len(cand), x1, y + dy, b))
            _, far, _, x1, ty, b = min(cand); boxes.append(b)
            if far > 20: o.append(f'<path d="M{x:.1f} {y:.1f}L{min(max(x, b[0]), b[2]):.1f} {(b[1] if ty > y else b[3]):.1f}" stroke="{c}" stroke-width=".8"/>')
            bold = ' font-weight="700"' if new else ""
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7 if new else 5}" fill="{c}"/><text x="{x1:.1f}" y="{ty:.1f}" fill="{c}"{bold}>{escape(t)}</text>')
    o.append('<text x="20" y="466">Líneas leídas sin ningún error (%). SROIE sin distinguir mayúsculas. Discontinua: frontera de Pareto entre los sistemas dibujados; el resto está en results/lines.csv.</text></svg>')
    (R / "docs").mkdir(exist_ok=True); (R / "docs/pareto.svg").write_text("\n".join(o) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
