"""H92, the outside opinion: PP-OCRv6 small (Apache 2.0) reads the 32 px strips of wild.py whose text has a comma or a dot between digits.
Run with .venv-ref:   python tools/run.py eye_real_ref   -> eye_real_ref.json {index of the line: text}.  No CORD, no SROIE."""
import json, re
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; SIGN = re.compile(r"\d[.,]\d")


def job(f):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    e = RapidOCR(params={"Rec.ocr_version": OCRVersion["PPOCRV6"], "Rec.model_type": ModelType["SMALL"], "Rec.lang_type": LangRec["CH"], "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                         "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.log_level": "error", "Global.text_score": 0.0})
    z = np.load(f, allow_pickle=True); X, W, T = z["X"], z["W"], z["T"]; o = {}
    for i, t in enumerate(T):
        if SIGN.search(t[1]) or SIGN.search(t[3]):
            r = e(np.repeat(X[i][:, :max(8, W[i])][..., None], 3, 2), use_det=False, use_cls=False, use_rec=True); o[i] = r.txts[0] if r.txts else ""
    return len(X), o


if __name__ == "__main__":
    F = sorted((ROOT / "wild_raw").glob("*.npz"), key=lambda f: int(f.stem)); O, at = {}, 0
    with Pool(8) as p:
        for n, o in p.imap(job, F): O |= {at + i: t for i, t in o.items()}; at += n
    (ROOT / "eye_real_ref.json").write_text(json.dumps(O, ensure_ascii=False), encoding="utf-8"); print("lines", at, "read", len(O), "REALREF")
