"""Packs of the fast mode with the readers of v43 (globalread.py): attention (fr) and its control (mc), both with the big reader gx_b."""
from v36_prep import folder

if __name__ == "__main__":
    folder("now", {})
    for s in (10, 11):
        for k in ("fr", "mc", "gx"): folder(f"{k}_{s}", dict(read_a=f"{k}_{s}", big_a="gx_b"))
    print("V43PACK")
