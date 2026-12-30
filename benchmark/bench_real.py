"""Our models on REAL receipt lines: python tools/run.py bench_real val|test NAME[:arch] ...   (NAME = ckpt/NAME.pt, a plain reader)
"NAME@look" looks again at doubtful lines (relook.py); "NAME@BIG" gives that second look to the big reader BIG (cascade.py); "NAME@BIG~vote" settles each clash between both letter by letter (vote.py); "NAME@BIG~CORRECTOR:K" corrects the doubtful letters (correct.py). "NAME+REFINER" adds a refiner with the gate chosen in bench.py. One pinned core, batch 1; resizing to 32 px is charged to us.
SROIE is scored ignoring case (its labels are all capitals), CORD exactly."""
import ctypes, json, sys, time

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein

from bench import Sys, sess
from data import ROOT
from model import load_reader, nparams
from real import load
from relook import Relook

WLIM = 960          # the reader is convolutional: long lines are read wider than in training instead of being squashed


def prep(a):
    w = int(np.clip(round(a.shape[1] * 32 / a.shape[0]), 8, WLIM - 24))
    x = np.asarray(Image.fromarray(a).resize((w, 32), Image.BILINEAR), np.float32) / 127.5 - 1
    o = np.full((1, 1, 32, (w + 16 + 7) // 8 * 8), np.float32(np.median(x[:, [0, -1]])), np.float32); o[0, 0, :, :w] = x
    return o


def export(name, arch):
    m = load_reader(ROOT / f"ckpt/{name}.pt", arch)
    torch.onnx.export(m, (torch.zeros(1, 1, 32, 256),), str(ROOT / f"onnx/{name}.onnx"), input_names=["x"], output_names=["h", "lg"],
                      dynamic_axes={"x": {3: "w"}, "h": {1: "t"}, "lg": {1: "t"}}, opset_version=17, dynamo=False)
    return nparams(m)


def main(split, names):
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4)); torch.set_num_threads(1)
    X, T, S = load(f"real_{split}"); f = ROOT / f"results_real_{split}.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for full in names:
        base, _, ref = full.partition("+"); base, _, look = base.partition("@"); look, _, how = look.partition("~"); name, _, arch = base.partition(":"); arch = arch or "small"
        p = export(name, arch); sy = Sys(sess(name))
        if look and look != "look": p += export(look, "big")
        if look: sy = Relook(sess(name), second=None if look == "look" else sess(look), letters=how == "vote")
        if how and how != "vote": import correct; sy, q = correct.load(name, look, how); p += q
        if ref: sy = Sys(sess(name), sess(ref), "plain" if ref.startswith("plain") else "diffusion", 0.2 if ref.startswith("plain") else 0.5, 1, True)
        [sy(prep(a)) for a in X[:50]]; sy.calls = 0
        out, t = [], []
        for a in X:
            q = time.perf_counter(); out.append(sy(prep(a))); t.append(1000 * (time.perf_counter() - q))
        r = dict(ms_mean=float(np.mean(t)), ms_p90=float(np.quantile(t, .9)), params=p, extra_reads=sy.calls / len(X))
        for s in ("sroie", "cord"):
            i = np.flatnonzero(S == s); u = (lambda v: v.upper()) if s == "sroie" else (lambda v: v)
            tm = np.array(t)[i]; ed = np.array([Levenshtein.distance(u(out[j].strip()), u(T[j])) for j in i])
            r[s] = dict(line_acc=100 * float((ed == 0).mean()), cer=100 * float(ed.sum()) / sum(len(T[j]) for j in i), n=len(i), ms_mean=float(tm.mean()))
        res[full] = dict(r, out=out); print(full, r, flush=True)
        f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
