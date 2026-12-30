"""Whole receipts with their true words. val: last 60 SROIE train pages + CORD validation. test: both official test splits (looked at once per version)."""
import io, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

R = Path(__file__).resolve().parents[2] / "data/real"
WHOLE = R / "sroie_full.json"                             # H146 (29-12): whole transcripts; the parquet cuts them at the first comma


def rows(f, lo=0):
    i = -1
    for b in pq.ParquetFile(R / f).iter_batches(16):
        for r in b.to_pylist():
            i += 1
            if i >= lo: yield r


def pages(split, files=()):
    """[(set, RGB array, dict(words, quads))]"""
    if split == "photo": return [("photo", np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), dict(words=[], quads=[])) for f in files]
    n = pq.ParquetFile(R / "sroie/train.parquet").metadata.num_rows; out = []
    F = json.load(open(WHOLE, encoding="utf-8"))["train" if split == "val" else "test"]
    for r in rows("sroie/train.parquet", n - 60) if split == "val" else rows("sroie/test.parquet"):
        q = [[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in r["bboxes"]]
        out.append(("sroie", np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")), dict(words=" ".join(F[r["key"]]).split(), quads=q)))
    for r in rows("cord/validation.parquet" if split == "val" else "cord/test.parquet"):
        w, q = [], []
        for l in json.loads(r["ground_truth"])["valid_line"]:
            by = {}
            for k in l["words"]: by.setdefault(k["row_id"], []).append(k)
            for ws in by.values():
                ws.sort(key=lambda k: k["quad"]["x1"]); a, b = ws[0]["quad"], ws[-1]["quad"]; w += " ".join(k["text"] for k in ws).split()
                q.append([[a["x1"], a["y1"]], [b["x2"], b["y2"]], [b["x3"], b["y3"]], [a["x4"], a["y4"]]])
        out.append(("cord", np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")), dict(words=w, quads=q)))
    return out
