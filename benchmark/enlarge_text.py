"""After the answer of H156 (explains, does not change it): finding more lines in a small picture, does it give more TEXT? 141 pictures of WildReceipt at four sizes.
many-ocr-18 with the limit of the enlargement at 2 (today), 3 and 4, and PP-OCRv6 small (RapidOCR, factory settings, no angle classifier). Runs in .venv-ref.
  python tools/run.py enlarge_text read     results_enlargetext.json, ends with TEXTDONE
  python tools/run.py enlarge_text show"""
import json, sys
from multiprocessing import Pool

import numpy as np

SIZES = (.3536, .5, .7071, 1.); ARMS = ("2", "3", "4", "small")


def job(i):
    import cv2; cv2.setNumThreads(1)
    from enlarge import looker, rows
    from gapwhy import quads
    from many_ocr import Reader, engine as E
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    from realshake import files, picture
    if not hasattr(job, "r"):
        job.r = Reader("fast"); job.Q = quads(); job.W = files("train")[::3]
        job.p = RapidOCR(params={"Det.ocr_version": OCRVersion.PPOCRV6, "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.lang_type": LangRec.CH, "Det.model_type": ModelType.SMALL, "Rec.model_type": ModelType.SMALL, "EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error"})
    f, w = job.W[i]; assert job.Q[i][0] == f; a = picture(f); o = dict(i=i, words=w, side=max(a.shape[:2]), read={})
    for x, s in enumerate(SIZES):
        b = a if s == 1 else cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for z in ARMS[:3]: E.detect = looker(float(z)); o["read"][f"{z}|{x}"] = rows(job.r.read(b))
        t = job.p(np.ascontiguousarray(b[..., ::-1]), use_det=True, use_cls=False, use_rec=True); d = {}
        if t.txts is not None:
            B = np.asarray(t.boxes, np.float32)
            for k, _, y in sorted((r, float(q[0][0]), y) for r, q, y in zip(E.rows(B), B, t.txts)): d.setdefault(k, []).append("".join(y.split()))
        o["read"][f"small|{x}"] = ["".join(v) for _, v in sorted(d.items())]
    return o


def show():
    import realshake as S
    P = json.load(open("results_enlargetext.json", encoding="utf-8")); b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); side = np.median([r["side"] for r in P])
    print(len(P), "pictures; words found, by size; difference with limit 2")
    for x, s in enumerate(SIZES):
        V = {k: S.score(P, lambda r, k=k: r["read"][f"{k}|{x}"]) for k in ARMS}; F = {k: (float(S.found(v)), S.found(v, b)) for k, v in V.items()}
        print(f"  {s:.2f}x, long side about {side * s:.0f}: ", "  ".join(f"{k} {F[k][0]:.2f}" + ("" if k == "2" else f" ({F[k][0] - F['2'][0]:+.2f}+-{(F[k][1] - F['2'][1]).std():.2f})") for k in ARMS))
    print("TEXTSHOW")


if __name__ == "__main__":
    if sys.argv[1] == "show": show()
    else:
        with Pool(5) as p: R = list(p.imap(job, range(0, 423, 3)))
        json.dump(R, open("results_enlargetext.json", "w", encoding="utf-8"), ensure_ascii=False); print("TEXTDONE", len(R))
