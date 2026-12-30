"""THE EXAM ON WHOLE PAGES (official test splits: 361 SROIE + 100 CORD receipts), once per version. The SROIE test images that are also training images (dup_look.py) do not count.
  page_exam.py ours CONFIG...   (.venv)       accuracy, several processes          -> results_page_exam.json
  page_exam.py rivals           (.venv-ref)   the same for the rivals              -> results_page_exam_ref.json
  page_exam.py ms CONFIG        (.venv)       one pinned core, every 8th page, machine idle   -> results_page_exam_ms.json
  page_exam.py msref            (.venv-ref)   the same for the rivals
  page_exam.py show NEW OLD     (.venv)       table and paired differences; writes results/pages.csv"""
import csv, io, json, sys, time
from multiprocessing import Pool

import cordbig
from cordbig import ROOT, page, tally

N, STEP = 461, 12


def chunk(lo, hi=None, every=1):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    i = 0; hi = hi or lo + STEP
    for k in ("sroie", "cord"):
        f = pq.ParquetFile(ROOT / f"data/real/{k}/test.parquet"); n = f.metadata.num_rows
        if i + n > lo and i < hi:
            j = i
            for b in f.iter_batches(4):
                if j + b.num_rows > lo and j < hi:
                    for h, r in enumerate(b.to_pylist()):
                        if lo <= j + h < hi and (j + h) % every == 0:
                            if k == "cord": yield page(r)
                            else: yield np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")), " ".join(r["words"]).split(), []
                j += b.num_rows
        i += n


def kind(i): return "sroie" if i < 361 else "cord"
def ours(a): cordbig.chunk = chunk; return cordbig.ours(a)
def rival(lo): cordbig.chunk = chunk; return cordbig.rival(lo)


def pin():
    import ctypes
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; print("pinned", bool(k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))), flush=True)


def keep(d):
    f = ROOT / "results_page_exam_ms.json"; o = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}; o |= d; f.write_text(json.dumps(o), encoding="utf-8")


if __name__ == "__main__":
    import numpy as np
    how = sys.argv[1]
    if how == "ours":
        import bench_real, correct
        for c in sys.argv[2:]:
            _, s, b, h, *_ = c.split(","); bench_real.export(s, "small"); bench_real.export(b, "big"); correct.export(h)
        with Pool(8) as p: R = [x for v in p.imap(ours, [(i, sys.argv[2:]) for i in range(0, N, STEP)]) for x in v]
        assert len(R) == N; (ROOT / "results_page_exam.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("OURSDONE")
    elif how == "rivals":
        with Pool(8) as p: R = [x for v in p.imap(rival, range(0, N, STEP)) for x in v]
        assert len(R) == N; (ROOT / "results_page_exam_ref.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); print("RIVALSDONE")
    elif how == "ms":
        import cv2, torch; cv2.setNumThreads(1); torch.set_num_threads(1)
        from bench import sess
        from bench_real import prep
        from correct import Correct
        from detect import Detect, cut
        from page_eval import grey, grow
        pin(); d, s, b, h, m, _ = sys.argv[2].split(","); D = Detect(sess(d)); r = Correct(sess(s), sess(b), sess(h), 1); P = [p[0] for p in chunk(0, N, 8)]; t = []

        def f(im):
            g = grey(im)
            for q in D(g):
                x = cut(g, grow(q, float(m)))
                if x is not None and x.shape[0] >= 6: r(prep(x))
        f(P[0])
        for im in P: q = time.perf_counter(); f(im); t.append(1000 * (time.perf_counter() - q))
        keep({sys.argv[2]: t}); print(sys.argv[2], "median ms", round(float(np.median(t))), "pages", len(t), "MSDONE")
    elif how == "msref":
        src = (ROOT / "benchmark/page_ref.py").read_text(encoding="utf-8").split("P = pages(split")[0]; sys.argv = ["x", "val"]; g = {"__file__": str(ROOT / "benchmark/page_ref.py"), "__name__": "x"}; exec(src, g); P = [p[0] for p in chunk(0, N, 8)]
        for n, f in {"PP-OCRv6 small": g["rapid"]("PPOCRV6", "SMALL", "CH"), "PP-OCRv6 tiny": g["rapid"]("PPOCRV6", "TINY", "CH"), "Tesseract 5": g["tess"]()}.items():
            f(P[0]); t = []
            for im in P: q = time.perf_counter(); f(im); t.append(1000 * (time.perf_counter() - q))
            keep({n: t}); print(n, "median ms", round(float(np.median(t))), "pages", len(t), flush=True)
        print("MSREFDONE")
    else:
        R = json.loads((ROOT / "results_page_exam.json").read_text(encoding="utf-8")); Q = json.loads((ROOT / "results_page_exam_ref.json").read_text(encoding="utf-8")); M = json.loads((ROOT / "results_page_exam_ms.json").read_text(encoding="utf-8")); OUT = json.loads((ROOT / "results/sroie_test_in_train.json").read_text()); new, old = sys.argv[2:4]; rows, V = [], {}
        T = {c: [[t for t, k, _ in p["read"][c] if k > float(c.split(",")[5])] for p in R] for c in R[0]["read"]} | {n: [q[n] for q in Q] for n in Q[0]}
        for s in ("sroie", "cord"):
            I = [i for i in range(N) if kind(i) == s and i not in OUT]; u = (lambda w: w.upper()) if s == "sroie" else (lambda w: w)
            for c, t in T.items():
                v = V[s, c] = tally([[u(w) for w in R[i]["words"]] for i in I], [[u(x) for x in t[i]] for i in I]); h, a, b = v.sum(0); ms = M.get(c); rows.append(dict(system={new: "many-ocr-09", old: "many-ocr-08"}.get(c, c), set=s, recall=round(100 * h / a, 2), precision=round(100 * h / b, 2), f1=round(200 * h / (a + b), 2), ms_page_median=round(float(np.median(ms))) if ms else "")); print(rows[-1])
            f1 = lambda v, i: 200 * v[i, 0].sum(1) / (v[i, 1].sum(1) + v[i, 2].sum(1)); i = np.random.default_rng(0).integers(0, len(I), (4000, len(I))); al = np.arange(len(I))[None]
            for c in T:
                if c != new: print(f"   {s} new - {c}: {(f1(V[s, new], al) - f1(V[s, c], al))[0]:+.2f}+-{(f1(V[s, new], i) - f1(V[s, c], i)).std():.2f}")
        with open(ROOT / "results/pages.csv", "w", newline="\n", encoding="utf-8") as f: w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
        print("SHOWDONE")
