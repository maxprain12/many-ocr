"""H118, first half: does one core read several lines at once faster than one by one? Nothing is trained, nothing is scored.
  python tools/run.py batch_ms NAME[:big] ...     onnx/NAME_q8.onnx, one pinned core, ms per line at equal width, batches of 1, 2, 4 and 8, interleaved
Equal widths is the best case: on a page, lines of different width would also need padding. If the best case saves little, batches are closed.
The exported files take one line, so the first axis is freed on a copy in memory; every batch must give the letters of the single lines."""
import sys, time

import numpy as np
import onnx
import onnxruntime as ort

from bench import OUT
from int8 import lines
from page_exam import pin

pin()
for full in sys.argv[1:]:
    n, big = full.partition(":")[0], full.endswith(":big"); m = onnx.load(str(OUT / f"{n}_q8.onnx"))
    for v in (*m.graph.input, *m.graph.output): v.type.tensor_type.shape.dim[0].ClearField("dim_value"); v.type.tensor_type.shape.dim[0].dim_param = "b"
    del m.graph.value_info[:]
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; s = ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])
    X = lines(200, 11, big); w = int(np.median([x.shape[3] for x in X])); X = [x[..., :w] for x in X if x.shape[3] >= w][:96]; X = X[:len(X) // 8 * 8]; T = {b: [] for b in (1, 2, 4, 8)}; same = {}
    one = np.concatenate([s.run(["lg"], {"x": x})[0] for x in X]).argmax(-1)
    for r in range(9):
        for b in T:
            G = [np.concatenate(X[i:i + b]) for i in range(0, len(X), b)]; t = time.perf_counter(); Y = [s.run(["lg"], {"x": g})[0] for g in G]; T[b].append(1000 * (time.perf_counter() - t) / len(X))
            same[b] = 100 * (np.concatenate(Y).argmax(-1) == one).mean()
    print(f"{full:10s} width {w}, {len(X)} lines  " + "  ".join(f"batch {b}: {min(v):.3f} ms ({same[b]:.2f}% same)" for b, v in T.items()), flush=True)
print("BATCHMS")
