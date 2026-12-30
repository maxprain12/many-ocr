"""Only the line transcripts (box .txt) of SROIE2019.zip, read by ranges: the pictures (almost 1 GB) are not needed, we already have them.
python tools/run.py sroie_txt ../sroie-full/txt        (then sroie_full.py build). Needs requests"""
import io, json, sys, time, zipfile
from pathlib import Path

import requests

U = "https://github.com/BlackStar1313/ICDAR-2019-RRC-SROIE/releases/download/v2.0/SROIE2019.zip"


class Far(io.RawIOBase):
    def __init__(s): s.s = requests.Session(); r = s.s.head(U, allow_redirects=True, timeout=30); s.n = int(r.headers["Content-Length"]); s.p = 0; s.a, s.buf = 0, b""; s.asks = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o + (0 if w == 0 else s.p if w == 1 else s.n); return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else min(k, s.n - s.p)
        if k <= 0: return b""
        if not (s.a <= s.p and s.p + k <= s.a + len(s.buf)):
            e = min(s.n, s.p + max(k, 1 << 19)) - 1
            for t in range(4):
                r = s.s.get(U, headers={"Range": f"bytes={s.p}-{e}"}, timeout=60); s.asks += 1
                if r.status_code == 206: break
                time.sleep(2)
            assert r.status_code == 206, r.status_code
            s.a, s.buf = s.p, r.content
        o = s.buf[s.p - s.a:s.p - s.a + k]; s.p += k; return o


f = Far(); z = zipfile.ZipFile(f); L = [i for i in z.infolist() if not i.is_dir()]
d = {}
for i in L: k = (str(Path(i.filename).parent), Path(i.filename).suffix.lower()); d[k] = d.get(k, 0) + 1
print(json.dumps({f"{a} {b}": n for (a, b), n in d.items()}, indent=1), flush=True)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); T = {}
for i in sorted((i for i in L if i.filename.lower().endswith(".txt") and i.file_size < 200000), key=lambda i: i.header_offset):
    T[i.filename] = z.read(i).decode("utf-8", errors="replace")
json.dump(T, open(out / "sroie_txt.json", "w", encoding="utf-8"), ensure_ascii=False); print("TXTDONE", len(T), "asks", f.asks)
