"""OCRia-nano-1.5 Latin line recognizer (LlamaIndex, 4.9 MB, int8, for CPU) on our lines: one pinned core, batch 1.
Preparation and CTC decoding follow LiteParse's rec.rs (Apache 2.0): grey, 48 px high, area resize down / linear up,
x/127.5-1, white padding to a multiple of 128 px. Only its line recognizer is measured, not its detector, router or layout.
Its licence allows benchmarking and publishing results; the weights are NOT part of this repository."""
import ctypes, json, time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]; M = ROOT / "data/rivals/ocria"
k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4)); cv2.setNumThreads(1)
chars = json.loads((M / "rec_latin.charset.json").read_text(encoding="utf-8"))
o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1
s = ort.InferenceSession(str(M / "rec_latin.onnx"), o, providers=["CPUExecutionProvider"])
stride = 64 // s.run(["ids"], {"x": np.ones((1, 1, 48, 64), np.float32)})[0].shape[1]


def read(g):
    w = int(np.clip(round(g.shape[1] * 48 / g.shape[0]), 8, 1920))
    a = cv2.resize(g, (w, 48), interpolation=cv2.INTER_AREA if g.shape[0] > 48 else cv2.INTER_LINEAR)
    x = np.ones((1, 1, 48, -(-w // 128) * 128), np.float32); x[0, 0, :, :w] = a / np.float32(127.5) - 1
    i = s.run(["ids"], {"x": x})[0][0][:w // stride]
    return "".join(chars[c - 1] for c in i[(i > 0) & np.r_[True, i[1:] != i[:-1]]])


def run(G, ys, src):
    [read(g) for g in G[:50]]; out, t = [], []
    for g in G:
        q = time.perf_counter(); out.append(read(g)); t.append(1000 * (time.perf_counter() - q))
    r = dict(ms_mean=float(np.mean(t)), ms_p90=float(np.quantile(t, .9)))
    for d in dict.fromkeys(src):
        i = [j for j in range(len(G)) if src[j] == d]; u = str.upper if d == "sroie" else str
        ed = np.array([Levenshtein.distance(u(out[j].strip()), u(ys[j])) for j in i])
        r[str(d)] = dict(line_acc=100 * float((ed == 0).mean()), cer=100 * float(ed.sum()) / sum(len(ys[j]) for j in i), n=len(i))
    print(r, list(zip(out, ys))[:6], flush=True); return dict(r, out=out)


if __name__ == "__main__":
    z = np.load(ROOT / "data/real_test.npz"); sh = z["shape"].astype(np.int64); f = np.r_[0, np.cumsum(sh.prod(1))]; p = z["pix"]
    res = {"real": run([p[f[i]:f[i + 1]].reshape(sh[i]) for i in range(len(sh))], [str(t) for t in z["text"]], [str(t) for t in z["src"]])}
    z = np.load(ROOT / "ref_test.npz"); X = z["X"]
    res["synthetic"] = run([((X[i][:, :w] / 2 + .5) * 255).round().astype(np.uint8) for i, w in enumerate(z["W"])], [str(t) for t in z["T"]], ["synthetic"] * len(X))
    (ROOT / "results_ocria.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8"); print("DONE", flush=True)
