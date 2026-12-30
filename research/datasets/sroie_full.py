"""H146. The copy of SROIE we use (jsdnrs/ICDAR2019-SROIE) cuts every transcript at its first comma: 0 commas in 53,012 lines. This puts the whole transcripts back, from the text files of the
original challenge (release of github.com/NjoyimPeguy/ICDAR-2019-RRC-SROIE; SROIE is CC BY 4.0), matched by receipt and by box. The pictures and the boxes do not change.
  python tools/run.py sroie_full build    -> data/real/sroie_full.json {train|test: {key: [text of every line, in the order of the parquet]}}
A line without a match keeps its old text and is counted."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; F = ROOT / "data/real/sroie_full.json"; TXT = ROOT.parent / "sroie-full/txt/sroie_txt.json"


def full():
    return json.load(open(F, encoding="utf-8"))


def build():
    import pyarrow.parquet as pq
    T = json.load(open(TXT, encoding="utf-8")); src = {"train": defaultdict(dict), "test": defaultdict(dict)}
    for n, t in T.items():
        if "task2train" in n or n.startswith("task3"): continue
        k = re.sub(r"\(\d+\)$", "", Path(n).stem); side = "test" if "task1_2-test" in n else "train"
        for l in t.replace("\ufeff", "").splitlines():
            p = l.split(",", 8)
            if len(p) == 9:
                try: q = [int(v) for v in p[:8]]
                except ValueError: continue
                src[side][k].setdefault((min(q[::2]), min(q[1::2]), max(q[::2]), max(q[1::2])), []).append(p[8].strip())
    out, ex = {}, []
    for side in ("train", "test"):
        c = Counter(); out[side] = {}
        for r in pq.ParquetFile(ROOT / f"data/real/sroie/{side}.parquet").read(columns=["key", "words", "bboxes"]).to_pylist():
            S = src[side].get(r["key"], {}); c["pages"] += 1; c["pages without file"] += not S; o = []
            for w, b in zip(r["words"], r["bboxes"]):
                g = S.get((min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])), []); c["lines"] += 1; w_ = w.strip()
                hit = [t for t in g if t.split(",")[0].strip() == w_] or [t for t in g if t.replace(" ", "").startswith(w_.replace(" ", ""))]
                if not g: c["no box"] += 1
                elif not hit: c["other text"] += 1; ex.append((w_, g[:2]))
                t = hit[0] if hit else w_; c["had a comma"] += "," in t; c["words lost"] += len(t.split()) - len(w_.split()); c["words"] += len(t.split()); o.append(t)
            out[side][r["key"]] = o
        print(side, dict(c), flush=True)
    print(ex[:12]); json.dump(out, open(F, "w", encoding="utf-8"), ensure_ascii=False); print("FULLDONE")


if __name__ == "__main__": build()
