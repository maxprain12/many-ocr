"""Real Spanish supermarket receipts, only to measure: the reviewed exam of Sr-Carlos/tickets-de-la-compra (photos of Open Prices, CC BY-SA 4.0).
  python tools/run.py tickets_es unpack        (.venv)      ../tickets_es/test/*.jpg and truth.json: country, words of every line
  python tools/run.py tickets_es ours          (.venv)      the installable package, both modes
  python tools/run.py tickets_es ocria         (.venv)      OCRia-nano-1.5 on the lines our detector finds
  python tools/run.py tickets_es rivals        (.venv-ref)  PP-OCRv6 small, tiny and Tesseract, set up as in field.py
  python tools/run.py tickets_es show          (.venv)      words and amounts, paired bootstrap over receipts, Spain and the rest apart
Nothing is chosen with these pictures and no reader trains on them. Score as in field.py: exact words, order ignored."""
import io, json, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; T = ROOT.parent / "tickets_es"; P = T / "test"


def names(): return sorted(f.name for f in P.glob("*.jpg"))


def picture(f):
    import numpy as np
    from PIL import Image, ImageOps
    return np.asarray(ImageOps.exif_transpose(Image.open(P / f)).convert("RGB"))


def ours(F):
    import cv2; cv2.setNumThreads(1)
    import field
    from many_ocr import Reader
    R = {n: Reader(m) for m, n in field.NAMES.items()}; o = {}
    for f in F:
        im = picture(f); o[f] = {}
        for n, r in R.items(): q = r.read(im); o[f][n] = [l.text for l in q.lines]; o[f][n + " all"] = [l.text for l in q.lines + q.doubtful]
    return o


def ocria(F):
    """OCRia-nano-1.5 on the lines OUR detector finds, as in ocria_pages.py. It gives no certainty: compare with our reading that hides nothing ("all")."""
    import cv2; cv2.setNumThreads(1)
    from bench import sess
    from cordbig import grow
    from detect import Detect, cut
    from engine_ocria import read
    from page_eval import grey
    d = Detect(sess("det2")); o = {}
    for f in F: g = grey(picture(f)); X = [cut(g, grow(b, "-0.08")) for b in d(g)]; o[f] = {"OCRia-nano-1.5": [read(x) for x in X if x is not None and x.shape[0] >= 6]}
    return o


def rivals(F):
    import field
    E = field.engines(False); return {f: {n: list(e(picture(f))) for n, e in E.items()} for f in F}


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "unpack":
        import pyarrow.parquet as pq
        P.mkdir(exist_ok=True); o = {}
        for r in pq.read_table(T / "test-00000-of-00001.parquet").to_pylist():
            f = "".join(c if c.isalnum() else "_" for c in str(r["id"])) + ".jpg"; b = r["image"]["bytes"]
            from PIL import Image
            Image.open(io.BytesIO(b)).convert("RGB").save(P / f, quality=97)
            o[f] = dict(country=r["country"], url=r["url"], situations=r["situations"], lines=[l["text"] for l in r["lines"]], sure=[l["sure"] for l in r["lines"]])
        (T / "truth.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
        from collections import Counter
        print(len(o), Counter(v["country"] for v in o.values()).most_common(8), "lines", sum(len(v["lines"]) for v in o.values()))
        v = next(v for v in o.values() if str(v["country"]).upper() in ("ES", "SPAIN", "ESPAÑA")); print(v)
    elif what in ("ours", "rivals", "ocria"):
        F = names(); J = [F[i::8] for i in range(8)]; o = {}
        with Pool(8) as p:
            for r in p.imap_unordered(dict(ours=ours, rivals=rivals, ocria=ocria)[what], J): o |= r
        (T / f"read_{what}.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8"); print("READDONE", len(o))
    else:
        import numpy as np
        import field
        W = json.loads((T / "truth.json").read_text(encoding="utf-8")); A, B = (json.loads((T / f"read_{k}.json").read_text(encoding="utf-8")) for k in ("ours", "rivals")); C = json.loads((T / "read_ocria.json").read_text(encoding="utf-8")); A = {f: A[f] | C[f] for f in A}
        import unicodedata
        for who, ok in (("Spain", lambda c: str(c).upper() in ("ES", "SPAIN", "ESPAÑA")), ("rest", lambda c: str(c).upper() not in ("ES", "SPAIN", "ESPAÑA"))):
            F = [f for f in names() if ok(W[f]["country"])]; w = [unicodedata.normalize("NFC", " ".join(W[f]["lines"])).split() for f in F]; i = np.random.default_rng(0).integers(0, len(F), (4000, len(F)))
            for label, only in (("words", None), ("amounts", field.MONEY)):
                V = {n: field.score(w, [(A[f] | B[f])[n] for f in F], only) for n in (A[F[0]] | B[F[0]])}; ref = field.f1(V["PP-OCRv6 small"], i)
                for n, v in V.items(): d = field.f1(v, i) - ref; print(f"{who:6} {len(F):3} {label:8} {n:16} F1 {field.f1(v):5.1f} recall {100 * v[:, 0].sum() / v[:, 1].sum():5.1f} precision {100 * v[:, 0].sum() / max(1, v[:, 2].sum()):5.1f}   against small {d.mean():+.2f} +- {d.std():.2f}")
