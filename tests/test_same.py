"""The package must read exactly what the research scripts read.   python tools/run.py test_same   (needs the data; 160 validation receipts, no exam page)
Compares many_ocr with team.py long19 / shk+ under OCR_QUANT=q8, line by line, in the detector's own order."""
import os, sys
from multiprocessing import Pool
from pathlib import Path
os.environ["OCR_QUANT"] = "q8"; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def job(lo):
    import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
    import team
    from bench import sess
    from detect import Detect
    from many_ocr import Reader
    from many_ocr.engine import DROP, detect
    from page_eval import grey
    from pages import pages
    d = Detect(sess("det2")); T = team.make(["long19", "shk+"]); R = {"long19": Reader("fast"), "shk+": Reader("accurate")}; o = []
    for _, im, _ in pages("val")[lo:lo + 20]:
        g = grey(im); a = team.read(im, d, T)
        for n, r in R.items():
            b = [r.line(g, q) for q in detect(r.det, g)]; b = [x[0] for x in b if x and x[1] > DROP]; o.append((n, len(b), a[n] == b))
    return o


if __name__ == "__main__":
    with Pool(8) as p: R = [x for v in p.map(job, range(0, 160, 20)) for x in v]
    for n in ("long19", "shk+"): v = [x for x in R if x[0] == n]; print(n, "receipts", len(v), "lines", sum(x[1] for x in v), "identical receipts", sum(x[2] for x in v))
    assert all(x[2] for x in R); print("SAMEDONE")
