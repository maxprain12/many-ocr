import json, numpy as np
from field import MONEY, ROOT, f1, files, load, score, truth
def make():
    R = load("srd"); W = {f.name: truth(f) for f in files("srd")}; w = [W[r["file"]] for r in R]; M = json.loads((ROOT / "results_field_srd_ms.json").read_text()); i = np.random.default_rng(0).integers(0, len(R), (4000, len(R))); c = lambda v, k=1: f"{float(v):.{k}f}".replace(".", ","); V = {n: score(w, [r["read"][n] for r in R]) for n in R[0]["read"]}
    t = "| 193 fotos, nunca entrenadas | Palabras, F1 | Importes, F1 | Segundos por foto |\n|---|---|---|---|\n" + "\n".join(f"| {n} | {c(f1(V[n]))} | {c(f1(score(w, [r['read'][n] for r in R], MONEY)))} | {c(np.median(M[n]) / 1000, 2)} |" for n in ("many-ocr-16", "many-ocr-12", "PP-OCRv6 small", "PP-OCRv6 tiny", "Tesseract 5"))
    a, b = V["many-ocr-16"], V["PP-OCRv6 small"]; d, s = float(f1(b) - f1(a)), float((f1(a, i) - f1(b, i)).std()); x = np.median(M["PP-OCRv6 small"]) / np.median(M["many-ocr-16"])
    return t, f"**Qué esperar.** En 193 fotos de tickets con las que no hemos entrenado, many-ocr-16 consigue {c(f1(a))} de F1 en palabras y PP-OCRv6 small {c(f1(b))}: PP-OCRv6 small lee mejor ({c(d)} ± {c(s)} puntos) y tarda unas {x:.0f} veces más. En el único ticket español real que hemos podido probar fallan la mayoría de los importes, así que revisa los resultados."
