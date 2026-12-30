"""H67: the same weights in whole numbers of 8 bits. Nothing is trained.
  python tools/run.py int8 make NAME[:big] ... [--calib minmax|percentile] [--tag q8]     onnx/NAME.onnx -> onnx/NAME_TAG.onnx
  python tools/run.py int8 speed NAME[:big] ... [--tag q8]                                one pinned core: ms per line, original and INT8, interleaved
The scales come from TRAINING lines (boxes of our detector on SROIE, thermal commas, CORU photos). No validation or test line is used.
Reading with them: set OCR_QUANT=q8, and bench.sess() opens NAME_q8.onnx wherever it exists."""
import argparse, time

import numpy as np

from bench import OUT
from data import D


def lines(k, seed, big):
    """k training lines, as the readers get them: prep() has already happened in the data, only the width is trimmed."""
    from bench_real import prep
    from relook import wider
    r = np.random.default_rng(seed); o = []
    for f, share in (("pbox", .4), ("foot", .2), ("comma", .2), ("coru", .2)):
        z = np.load(D / f"{f}.npz"); W = z["W"]; i = np.sort(r.choice(len(W), int(k * share), replace=False)); X = z["X"][i]
        for x, w in zip(X, W[i]): v = prep(np.ascontiguousarray(x[:, :max(8, int(w))])); o.append(wider(v) if big else v)
    return [o[i] for i in r.permutation(len(o))]


def make(name, big, calib, tag):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Feed(CalibrationDataReader):
        def __init__(s): s.i = iter(lines(300, 7, big))
        def get_next(s): x = next(s.i, None); return None if x is None else {"x": x}
    pre = OUT / f"{name}_pre.onnx"; quant_pre_process(str(OUT / f"{name}.onnx"), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(OUT / f"{name}_{tag}.onnx"), Feed(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "Add", "Relu"] + (["MatMul"] if tag == "q8m" else []),
                    calibrate_method=CalibrationMethod.Percentile if calib == "percentile" else CalibrationMethod.MinMax, extra_options={"CalibPercentile": 99.99} if calib == "percentile" else {})
    pre.unlink(); a, b = (OUT / f"{name}.onnx").stat().st_size, (OUT / f"{name}_{tag}.onnx").stat().st_size; print("MADE", name, tag, f"{a / 1e6:.2f} -> {b / 1e6:.2f} MB", flush=True)


def make_net(name, tag):
    """The corrector: only its matrix products, scales computed on the fly (dynamic), so no calibration."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(OUT / f"{name}.onnx"), str(OUT / f"{name}_{tag}.onnx"), op_types_to_quantize=["MatMul"], per_channel=True, weight_type=QuantType.QInt8); print("MADE", name, tag, flush=True)


def make_det(name, tag):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from detect import Detect, sroie_pages
    got = []

    class Spy:
        def run(s, o, d): got.append(d["x"]); return [np.full((1, 32, 32), -9., np.float32)]
    d = Detect(Spy()); [d(im) for im, _ in sroie_pages(0, 40)]

    class Feed(CalibrationDataReader):
        def __init__(s): s.i = iter(got)
        def get_next(s): x = next(s.i, None); return None if x is None else {"x": x}
    quantize_static(str(OUT / f"{name}.onnx"), str(OUT / f"{name}_{tag}.onnx"), Feed(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["Conv", "Add"]); print("MADE", name, tag, flush=True)


def speed(names, tag):
    import onnxruntime as ort
    from page_exam import pin
    pin()

    def sess(n): o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; return ort.InferenceSession(str(OUT / f"{n}.onnx"), o, providers=["CPUExecutionProvider"])
    for n, big in names:
        X = lines(200, 11, big); S = {"fp32": sess(n), tag: sess(f"{n}_{tag}")}; T = {k: [] for k in S}; same = 0; d = []
        for x in X:
            a, b = (s.run(["lg"], {"x": x})[0][0] for s in S.values()); same += (a.argmax(-1) == b.argmax(-1)).mean(); d.append(np.abs(a - b).mean())
        for _ in range(5):
            for x in X:
                for k, s in S.items(): t = time.perf_counter(); s.run(None, {"x": x}); T[k].append(1000 * (time.perf_counter() - t))
        m = {k: np.array(v).reshape(5, -1).min(0).mean() for k, v in T.items()}; print(f"{n:8s} " + "  ".join(f"{k} {v:.3f} ms" for k, v in m.items()) + f"   x{m['fp32'] / m[tag]:.2f}   same label in {100 * same / len(X):.2f}% of frames, mean |difference| {np.mean(d):.3f}", flush=True)
    print("SPEEDDONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("names", nargs="+"); p.add_argument("--calib", default="minmax"); p.add_argument("--tag", default="q8"); a = p.parse_args()
    N = [(n.partition(":")[0], n.endswith(":big")) for n in a.names]
    if a.cmd == "make": [make(n, b, a.calib, a.tag) for n, b in N]
    elif a.cmd == "net": [make_net(n, a.tag) for n, _ in N]
    elif a.cmd == "det": [make_det(n, a.tag) for n, _ in N]
    else: speed(N, a.tag)
