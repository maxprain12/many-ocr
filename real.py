"""Real text lines from openly licensed receipts. Nothing here is redistributed: the script reads the downloaded parquet files.

SROIE (CC BY 4.0, scans, line boxes, labels in capitals -> scored ignoring case) and CORD v2 (CC BY 4.0, photos, word boxes).
  real_test.npz   SROIE test split + CORD test split      only looked at when a version is registered
  real_val.npz    last 60 SROIE train receipts + CORD validation split
  real_train.npz  remaining SROIE train receipts          CORD is never trained on: it measures transfer
Crops keep their native resolution so that every engine can do its own resizing."""
import io, json, random
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from data import D, clean

R = D / "real"


def rows(f):
    for b in pq.ParquetFile(R / f).iter_batches(16):
        yield from b.to_pylist()


def crop(im, x0, y0, x1, y1):
    m = max(1, round((y1 - y0) * .06))
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(im.width, x1 + m), min(im.height, y1 + m)
    return np.asarray(im.crop((x0, y0, x1, y1)), np.uint8) if x1 - x0 >= 6 and y1 - y0 >= 8 else None


def sroie(f, lo=0, hi=None):
    for i, r in enumerate(rows(f)):
        if i < lo or (hi is not None and i >= hi): continue
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
        for t, b in zip(r["words"], r["bboxes"]):
            yield i, crop(im, *map(int, b)), t


def cord(f):
    for i, r in enumerate(rows(f)):
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
        for l in json.loads(r["ground_truth"])["valid_line"]:
            by = {}
            for w in l["words"]: by.setdefault(w["row_id"], []).append(w)
            for ws in by.values():
                ws.sort(key=lambda w: w["quad"]["x1"]); q = [w["quad"] for w in ws]
                if any(abs(a["y1"] - a["y2"]) > .25 * abs(a["y4"] - a["y1"]) for a in q): continue      # tilted photo
                xs = [a[k] for a in q for k in ("x1", "x2", "x3", "x4")]; ys = [a[k] for a in q for k in ("y1", "y2", "y3", "y4")]
                yield i, crop(im, min(xs), min(ys), max(xs), max(ys)), " ".join(w["text"] for w in ws)


def save(name, parts, cap=None):
    out = []
    for src, it in parts:
        k = [(src, i, a, t) for i, a, t in it if a is not None and t.strip() and clean(t) == t.strip()]   # only characters every system knows
        if cap and len(k) > cap: k = random.Random(11).sample(k, cap)
        print(name, src, len(k), "lines from", len({x[1] for x in k}), "receipts", flush=True); out += k
    sh = np.array([x[2].shape for x in out], np.int32)
    np.savez(D / f"{name}.npz", pix=np.concatenate([x[2].ravel() for x in out]), shape=sh, src=np.array([x[0] for x in out]),
             doc=np.array([x[1] for x in out], np.int32), text=np.array([x[3].strip() for x in out]))


def load(name):
    z = np.load(D / f"{name}.npz"); sh = z["shape"].astype(np.int64); o = np.r_[0, np.cumsum(sh.prod(1))]; p = z["pix"]
    f = D / f"{name}_whole.json"; T = json.load(open(f, encoding="utf-8")) if f.exists() else [str(t) for t in z["text"]]      # H146: whole transcripts (whole.py texts)
    return [p[o[i]:o[i + 1]].reshape(sh[i]) for i in range(len(sh))], T, z["src"]


if __name__ == "__main__":
    n = pq.ParquetFile(R / "sroie/train.parquet").metadata.num_rows
    save("real_test", [("sroie", sroie("sroie/test.parquet")), ("cord", cord("cord/test.parquet"))], 3000)
    save("real_val", [("sroie", sroie("sroie/train.parquet", n - 60)), ("cord", cord("cord/validation.parquet"))], 2000)
    save("real_train", [("sroie", sroie("sroie/train.parquet", 0, n - 60))])
    X, T, S = load("real_test")
    k = random.Random(1).sample(range(len(X)), 40); sh = Image.new("L", (1240, 20 * 46), 255)
    for j, i in enumerate(k):
        a = Image.fromarray(X[i]); a = a.resize((min(600, max(8, a.width * 36 // a.height)), 36)); sh.paste(a, (10 + 620 * (j % 2), 5 + 46 * (j // 2)))
    sh.save("real_sample.png")
    for i in k[:16]: print(S[i], T[i])
