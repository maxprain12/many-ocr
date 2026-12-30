"""One reader on the synthetic test set, one pinned core: python tools/run.py bench_synth NAME | NAME@look | NAME@BIG   (run bench_real.py first: it exports the ONNX files)"""
import ctypes, json, sys, time
import numpy as np
from rapidfuzz.distance import Levenshtein
from bench import Sys, sess
from data import ROOT
from relook import Relook
k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))
z = np.load(ROOT / "ref_test.npz"); X, W, T = z["X"], z["W"], [str(t) for t in z["T"]]; (name, _, look) = sys.argv[1].partition("@"); look, _, how = look.partition("~"); s = Relook(sess(name), second=None if look == "look" else sess(look), letters=how == "vote") if look else Sys(sess(name)); out, t = [], []
if how and how != "vote": import correct; s = correct.load(name, look, how)[0]
xs = [X[i][None, None, :, :w].copy() for i, w in enumerate(W)]; [s(x) for x in xs[:50]]
for x in xs:
    q = time.perf_counter(); out.append(s(x)); t.append(1000 * (time.perf_counter() - q))
ed = np.array([Levenshtein.distance(a, b) for a, b in zip(out, T)]); f = ROOT / "results_synth.json"; d = json.loads(f.read_text()) if f.exists() else {}
d[sys.argv[1]] = dict(line_acc=100 * float((ed == 0).mean()), cer=100 * float(ed.sum()) / sum(map(len, T)), ms_mean=float(np.mean(t)), ms_p90=float(np.quantile(t, .9)))
f.write_text(json.dumps(d, indent=1)); print(d)
