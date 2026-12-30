"""H117: a reader where every piece of the line sees the whole line. Convolutions only look a few letters around; SVTR-like readers also attend to all.

  python tools/run.py globalread zero                        the new blocks start as "no change": same output as v8_long, in PyTorch and in ONNX
  python tools/run.py globalread speed NAME[:big] ...        one pinned core, whole numbers where they exist: ms per line, interleaved
  python tools/run.py globalread stamp ARCH ...              untrained readers of each shape (v8_long inside), exported, to match their ms before training

Three shapes, all born from v8_long.pt, same lines, same seeds, one pass (nearby.py, recipe gx):
  fr   two attention blocks over the frames of the line, CTC to read
  fg   the same, and while training a letter-by-letter decoder reads the same features; it is thrown away afterwards
  mc   the control: ten extra local blocks (1 x 9), the same ms on one core (attention in whole numbers 1.13 ms per line, ten blocks about 1.14; today 0.78)
DECIDES (written 28-12 before looking): "found" on the 423 WildReceipt pictures (wildread.py), two seeds: fr - mc and fg - mc of +0.4 or more and over 2.5 standard
errors, two comparisons. ADOPT also asks for no loss over 0.3 on CORD 800, and the worn receipts are read before any version. fr - gx only says what size plus attention
give together: it is not evidence for attention."""
import sys, time

import numpy as np
import onnxruntime as ort
import torch

from bench import OUT
from model import READERS, Reader

BASE = "ckpt/v8_long.pt"


def born(arch):
    m = Reader(**READERS[arch]); miss, extra = m.load_state_dict(torch.load(BASE, map_location="cpu"), strict=False); assert not extra; return m.eval()


def sess(n):
    f = OUT / f"{n}_q8.onnx"; f = f if "_q8" not in n else OUT / f"{n}.onnx"; o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1
    return ort.InferenceSession(str(f if f.exists() else OUT / f"{n}.onnx"), o, providers=["CPUExecutionProvider"])


def main():
    what, names = sys.argv[1], sys.argv[2:]
    if what == "zero":
        x = torch.randn(2, 1, 32, 320); a = born("small")(x)[1]
        for k in ("far2", "more3"): print(k, "max |difference| with v8_long", float((born(k)(x)[1] - a).abs().max()))
    elif what == "stamp":
        from bench_real import export
        for k in names: torch.manual_seed(0); m = born(k); [torch.nn.init.normal_(p, std=.02) for q, p in m.named_parameters() if q.startswith(("far", "more")) and p.abs().max() == 0]; torch.save(m.state_dict(), f"ckpt/stamp_{k}.pt"); print(k, export(f"stamp_{k}", k), "parameters")
    else:
        from int8 import lines
        from page_exam import pin
        pin(); S = {n: sess(n.partition(":")[0]) for n in names}; X = {b: lines(200, 11, b) for b in (False, True)}; T = {n: [] for n in names}
        for _ in range(7):
            for j in range(200):
                for n, s in S.items(): x = X[n.endswith(":big")][j]; t = time.perf_counter(); s.run(["lg"], {"x": x}); T[n].append(1000 * (time.perf_counter() - t))
        for n, v in T.items(): print(f"{n:16s} {np.array(v).reshape(7, -1).min(0).mean():.3f} ms per line")
    print("GLOBALREAD", what)


if __name__ == "__main__": main()
