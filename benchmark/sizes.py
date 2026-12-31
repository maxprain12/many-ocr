"""H152, queue v60. A line detector that studies receipts at sizes 0.35x to 2.83x, against the recipe of today with the same minutes. Accepted by the owner on 30-12.
  python tools/run.py sizes go        waits for V57DONE, V58DONE and V59DONE (touches none of them), then everything in order; done steps are skipped. Ends with v60_all.log = V60DONE or V60FAIL
  python tools/run.py sizes plan      the steps and which are done
  python tools/run.py sizes smoke     the code without the card: sample sheet, one batch from a worker, a few pictures with the published detector, the rules on made-up numbers
  python tools/run.py sizes show      the comparison (only once everything is read)

WHY  At 0.35x our detector loses 13.4 points against PP-OCRv6 small (ppbench.py). The page reader enlarges a small picture at most twice, so it sees lines that are both smaller and
softer than anything in training, where every line is drawn 10 to 38 pixels high and sharp, and lines under 8 pixels are neither right nor wrong.
TREATMENT (z)  the same sample() of detect.py with three changes, made on its own source so that nothing else can differ:
  1 each crop pretends to come from a picture of long side L (600 to 2600, log) sent at s times its size (0.35 to 2.83, log). It gets the zoom and the softness that Detect() would give it:
    shrunk to its real pixels, noise and JPEG before or after that (half and half), and enlarged as the page reader does. Above 1x most pictures come out as in the control:
    the page reader brings them to 1280 pixels anyway
  2 lines of 5 pixels or more are text (7 in the control)
CONTROL (c)  detect.py as it is. Both sides: 14 minutes, seeds 10 and 11, order c z z c, the same SROIE pages (0 to 565) and drawn paragraphs, public-domain texts of data_pd.
  No new source. det2, the published detector (same recipe, Wikipedia paragraphs, seed 0), is shown as a reference and decides nothing.
Same minutes, not same steps: if z makes its crops more slowly it takes fewer steps. Both counts are in the logs; say them.

Written before training anything (30-12). The bar was fixed by Tony the same day, not by the owner. Validation only; the exam is not opened; nothing is published, the package is not changed.
  small   Hmean of the boxes at IoU 0.5 on the 141 pictures of ppbench.py "scale", at 0.35x. z - c of the same seed
  five    word score of the whole fast mode (package, only lines.onnx changed) on wildreceipt, cord800, sroie60, srd, wear2; mean of the two seeds of each side
  ms      median per page on one pinned core, machine idle, 33 pages of srd; mean of the two z over mean of the two c
  Errors: paired bootstrap over pages (receipts in wear2). Two seeds a side: the luck between seeds is shown, not inside the error.
YES           small >= +5 with BOTH seeds, and mean of the five >= -0.3, and none of the five < -0.5, and ms <= 1.10
NO            the margin rules the 5 points out (mean of the seeds + 2 errors < 5), or the mean of the five + 2 errors < -0.3
INCONCLUSIVE  anything else. The bar is not moved.
Shown, not deciding: the seven sizes one by one, find on the 423 pictures, amounts.
Limits to say: 141 pictures of WildReceipt, a set also used to choose our readers; the small pictures are large ones shrunk by us, not photographs that were born small."""
import inspect, json, math, os, random, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import detect
from stack import PY, ROOT, done

sys.path.append(str(ROOT / ".venv-ref/Lib/site-packages"))                              # last in the queue: only shapely, for matched() of ppbench.py, comes from there

SEEDS = (10, 11); ARMS = dict(c10="v60_c10", c11="v60_c11", z10="v60_z10", z11="v60_z11", det2="det2"); SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); OUT = "results_v60"; MIN = 14
SCALES = [2 ** (k / 2) for k in range(-3, 4)]; S = detect.S


# ---------------------------------------------------------------- the treatment
def draw(r):
    """-> zoom against the picture at 1x, side in real pixels of a crop of S, is the noise born small"""
    long, s = (math.exp(r.uniform(math.log(a), math.log(b))) for a, b in ((600, 2600), (.35, 2.83))); Z = lambda d: min(detect.LONG / d, 2.)
    return s * Z(long * s) / Z(long), round(S / max(1., Z(long * s))), r.random() < .5


def shrunk(x, n): return cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA) if n < S else x


def grown(x): return cv2.resize(x, (S, S), interpolation=cv2.INTER_LINEAR) if len(x) < S else x


def remake():
    t = inspect.getsource(detect.sample)
    for a, b in (("def sample(r, n, im, Q, photo):\n", "def sample(r, n, im, Q, photo):\n    rel, low, born = draw(r)\n"), ("/ max(lh, 4)\n", "/ max(lh, 4) * rel\n"),
                 ("cv2.fillPoly(y if k > 7 else m, [e], 1 if k > 7 else 0, shift=4)", "cv2.fillPoly(y if k > 5 else m, [e], 1 if k > 5 else 0, shift=4)"),
                 ("    x = x * r.uniform(.8, 1.15) + r.uniform(-25, 15) + n.normal(0, r.choice([1, 3, 8]), (S, S))\n", "    x = shrunk(x, low) if born else x\n    x = x * r.uniform(.8, 1.15) + r.uniform(-25, 15) + n.normal(0, r.choice([1, 3, 8]), x.shape)\n"),
                 ("    return x, y, m\n", "    return grown(x if born else shrunk(x, low)), y, m\n")):
        assert t.count(a) == 1, a; t = t.replace(a, b)
    g = dict(vars(detect)) | dict(draw=draw, shrunk=shrunk, grown=grown); exec(t, g); return g["sample"]


sample = remake()


def feed(q, seed, photo): detect.sample = sample; plain_feed(q, seed, photo)


plain_feed = detect.feed


def train(arm):
    side, seed = arm[0], int(arm[1:]); assert detect.D.name == "data_p0" and (detect.D / "corpus.json").read_bytes() == (ROOT / "data_pd/corpus.json").read_bytes()
    if side == "z": detect.feed = feed
    detect.train(ARMS[arm], MIN, True, seed)


# ---------------------------------------------------------------- measuring
def folders(arms=ARMS, tag="v60"):
    for n, f in arms.items(): p = ROOT / f"models_x/{tag}_{n}"; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True); assert (p / "lines.onnx").exists(); shutil.copyfile(ROOT / f"onnx/{f}.onnx", p / "lines.onnx")


def wild_job(a):
    """a picture of WildReceipt: labels and boxes matched at every size, and the text of the whole mode"""
    cv2.setNumThreads(1)
    from gapwhy import quads
    from many_ocr import Reader, engine as E
    from ppbench import matched
    from realshake import files, picture
    names, tag, lo, n = a; Q = quads(); L = files("train")[::3]; R = {k: Reader("fast", models=f"models_x/{tag}_{k}") for k in names}; out = []
    for i in range(lo, min(lo + n, len(Q))):
        f, w = L[i]; assert Q[i][0] == f; im = picture(f); o = dict(i=i, words=w, read={}, hit={})
        for k, r in R.items():
            d = {}
            for l in r.read(im).lines: d.setdefault(l.row, []).append("".join(l.text.split()))
            o["read"][k] = ["".join(v) for _, v in sorted(d.items())]; o["hit"][k] = {}
            for x, s in enumerate(SCALES):
                if x != 3 and i % 3: continue
                b = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if x != 3 else im
                o["hit"][k][x] = matched(Q[i][2], (E.detect(r.det, E.lamp(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY))) / s).round(1).tolist())
        out.append(o)
    return out


def page_job(a):
    import blend
    names, tag, s, lo, how = a; P = blend.job(([f"{tag}_{k}" for k in names], ("fast",), s, lo, how))
    for r in P: r["read"] = {k: r["read"][f"{tag}_{k}|fast"] for k in names}
    return P


def read():
    from blend import KINDS
    folders(); N = tuple(ARMS); J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as p:
        W = [x for v in p.imap(wild_job, [(N, "v60", i, 9) for i in range(0, 423, 9)]) for x in v]; json.dump(W, open(ROOT / f"{OUT}wild.json", "w", encoding="utf-8"), ensure_ascii=False); print("wild", len(W), flush=True)
        R = [x for v in p.imap(page_job, [(N, "v60", *j) for j in J]) for x in v]; json.dump(R, open(ROOT / f"{OUT}pack.json", "w", encoding="utf-8"), ensure_ascii=False)
    assert len(W) == 423; print("READDONE", len(W), len(R))


def ms(names=tuple(ARMS), tag="v60", every=6, turns=5, wait=True):
    from PIL import Image, ImageOps
    from field import files
    from many_ocr import Reader
    from vlm import load, pin, quiet, smi
    cv2.setNumThreads(1); P = [np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in files("srd")[::every]]; R = {n: Reader("fast", models=f"models_x/{tag}_{n}") for n in names}
    while True:
        if wait: quiet()
        pin(); T = {n: [] for n in R}; [r.read(P[0]) for r in R.values()]
        for t in range(turns):
            for im in P:
                for n in list(R)[t % len(R):] + list(R)[:t % len(R)]: a = time.perf_counter(); R[n].read(im); T[n].append(1000 * (time.perf_counter() - a))
        if not wait: return T
        b, g = load(), smi("utilization.gpu"); print(f"load after {b:.2f}, card {g} %", flush=True)
        if b < .15 and g < 15: break
    for n, t in T.items(): print(n, "median ms", round(float(np.median(t))), "readings", len(t))
    json.dump(T, open(ROOT / f"{OUT}ms.json", "w")); print("MSDONE")


# ---------------------------------------------------------------- the comparison
def verdict(small, e, five, m, em, slow):
    """small: z - c of each seed, error of their mean; five: {set: difference}, m their mean, em its error"""
    if min(small) >= 5 and m >= -.3 and min(five.values()) >= -.5 and slow <= 1.10: return "YES"
    return "NO" if np.mean(small) + 2 * e < 5 or m + 2 * em < -.3 else "INCONCLUSIVE"


def show(tag=OUT, names=tuple(ARMS)):
    import jury18
    jury18.ARMS = dict.fromkeys(names); V = jury18.values(tag); W = json.load(open(ROOT / f"{tag}wild.json", encoding="utf-8")); H = {}
    hm = lambda v, i=slice(None): 200 * v[i][..., 0].sum(-1) / v[i][..., 1:].sum((-1, -2)); P = [r for r in W if r["i"] % 3 == 0]; b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); X = lambda k, x, L=P: np.array([r["hit"][k][str(x)] for r in L], float)
    print("FIND at every size,", len(P), "pictures;", " ".join(f"{s:.2f}x" for s in SCALES), "; last, 1x on", len(W))
    for k in names: H[k] = [float(hm(X(k, x))) for x in range(7)]; print(f"  {k:5s}", " ".join(f"{h:.1f}" for h in H[k]), f"| mean {np.mean(H[k]):.2f} |", f"{hm(X(k, 3, W)):.2f}")
    B = {k: hm(X(k, 0), b) for k in names}; small = [H[f"z{s}"][0] - H[f"c{s}"][0] for s in SEEDS]; each = [float((B[f"z{s}"] - B[f"c{s}"]).std()) for s in SEEDS]; e = float(np.mean([B[f"z{s}"] - B[f"c{s}"] for s in SEEDS], 0).std())
    print("SMALL 0.35x, z - c:", "  ".join(f"seed {s} {d:+.2f}+-{q:.2f}" for s, d, q in zip(SEEDS, small, each)), f"  mean {np.mean(small):+.2f}+-{e:.2f}")
    D = {}; q = []
    for g in SETS:
        v = V[g]; D[g] = float(np.mean([v[f"z{s}"][0] - v[f"c{s}"][0] for s in SEEDS])); x = float(np.mean([v[f"z{s}"][1] - v[f"c{s}"][1] for s in SEEDS], 0).std()); q.append(x)
        print(f"  {g:12s}", "  ".join(f"{k} {v[k][0]:.2f} [{v[k][2]:.1f}]" for k in names), f"  z - c {D[g]:+.2f}+-{x:.2f}")
    m, em = float(np.mean(list(D.values()))), float(sum(x * x for x in q) ** .5 / len(q)); T = {k: float(np.median(t)) for k, t in json.load(open(ROOT / f"{tag}ms.json")).items()}; slow = (T["z10"] + T["z11"]) / (T["c10"] + T["c11"])
    print(f"MEAN of the five {m:+.2f}+-{em:.2f}   ms", {k: round(t) for k, t in T.items()}, f"z / c {slow:.3f}"); a = verdict(small, e, D, m, em, slow); print("\nANSWER", a)
    json.dump(dict(answer=a, small=small, small_each=each, small_err=e, sizes=H, five=D, five_err=q, mean=m, mean_err=em, ms=T, slow=slow, scores={g: {k: [v[k][0], v[k][2]] for k in names} for g, v in V.items()}), open(ROOT / f"{tag}table.json", "w"), indent=1); print("SHOWDONE"); return H


def smoke():
    import multiprocessing as mp
    r, n = random.Random(5), np.random.default_rng(5); d = [draw(r) for _ in range(20000)]; print("zoom, tenths:", np.quantile([x[0] for x in d], [0, .1, .25, .5, .75, .9, 1]).round(2), "crops made softer: %.2f" % np.mean([x[1] < S for x in d]))
    P = [p for p in detect.sroie_pages(0, 24) if len(p[1])]; docs, fs = detect.corpus(), detect.fonts(); T = []
    for name, f in (("control", detect.sample), ("sizes", sample)):
        r, n = random.Random(7), np.random.default_rng(7); t = 0.; on = []; row = []
        for i in range(60):
            im, Q = P[i % len(P)] if i % 5 < 3 else detect.synth(r, docs, fs); a = time.perf_counter(); x, y, m = f(r, n, im, Q, i % 4 < 3); t += time.perf_counter() - a; on.append(y.mean()); assert x.shape == (S, S) and x.dtype == np.uint8 and y.shape == m.shape == (S // 2, S // 2)
            if i < 5: v = np.stack([x] * 3, -1); v[cv2.resize(y, (S, S), interpolation=0) > 0, 0] = 255; row.append(v)
        T.append(np.hstack(row)); print(f"{name}: {1000 * t / 60:.0f} ms a crop, text {np.mean(on):.3f} of the map")
    cv2.imwrite("v60_sample.png", cv2.resize(np.vstack(T)[..., ::-1], None, fx=.6, fy=.6, interpolation=3))
    q = mp.Queue(2); w = mp.Process(target=feed, args=(q, 1000, True), daemon=True); w.start(); x, y, k = q.get(timeout=300); w.terminate(); print("one batch from a worker", x.shape, y.shape, k.shape)
    N = tuple(ARMS); folders(dict.fromkeys(N, "det2"), "smoke60"); W = wild_job((N, "smoke60", 0, 4)); R = [x for j in (("srd", 0, "as it is"), ("wear2", 0, "blur"), ("big", 0, ""), ("val", 0, ""), ("val", 60, "")) for x in page_job((N, "smoke60", *j))]
    assert all(set(r["read"]) == set(N) for r in W + R); t = ms(N, "smoke60", 60, 1, False)
    for x, v in (("wild", W), ("pack", R), ("ms", t)): json.dump(v, open(ROOT / f"smoke60{x}.json", "w", encoding="utf-8"))
    H = show("smoke60", N); assert all(H[k] == H["det2"] for k in N)
    five = lambda *v: dict(zip(SETS, v)); ok = five(0, 0, 0, 0, 0)
    for a, y in ((((6, 5), 1, ok, 0, .1, 1.05), "YES"), (((9, 4.9), 1, ok, 0, .1, 1.), "INCONCLUSIVE"), (((2, 2), 1, ok, 0, .1, 1.), "NO"), (((2, 2), 1.6, ok, 0, .1, 1.), "INCONCLUSIVE"), (((8, 8), 1, ok, 0, .1, 1.11), "INCONCLUSIVE"),
                 (((8, 8), 1, five(-.6, .5, 0, 0, 0), 0, .1, 1.), "INCONCLUSIVE"), (((8, 8), 1, ok, -.6, .1, 1.), "NO"), (((8, 8), 1, ok, -.4, .1, 1.), "INCONCLUSIVE")): assert verdict(*a) == y, (a, y)
    [shutil.rmtree(ROOT / f"models_x/smoke60_{k}") for k in N]; [f.unlink() for f in ROOT.glob("smoke60*.json")]; print("SMOKEDONE")


def same():
    """this file must give the 44.0 of ppbench.py at 0.35x with the published detector"""
    folders(dict(det2="det2"), "same60")
    with Pool(4) as p: v = np.array([h for o in p.imap(same_job, range(0, 423, 3)) for h in o], float)
    print("pictures", len(v), f"Hmean at 0.35x {200 * v[:, 0].sum() / v[:, 1:].sum():.2f}"); shutil.rmtree(ROOT / "models_x/same60_det2"); print("SAMEDONE")


def same_job(i):
    from gapwhy import quads
    from many_ocr import Reader, engine as E
    from ppbench import matched
    from realshake import picture
    cv2.setNumThreads(1); q = quads()[i]; b = cv2.resize(picture(q[0]), None, fx=SCALES[0], fy=SCALES[0], interpolation=cv2.INTER_AREA)
    return [matched(q[2], (E.detect(Reader("fast", models="models_x/same60_det2").det, E.lamp(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY))) / SCALES[0]).round(1).tolist())]


# ---------------------------------------------------------------- the queue
def steps():
    q, one = dict(OCR_DATA="data_p0"), dict(OMP_NUM_THREADS="1"); m = lambda *a: ["benchmark/sizes.py", *a]
    return [(f"v60_{a}", m("train", a), q, "DETDONE") for a in ("c10", "z10", "z11", "c11")] + [("v60_read", m("read"), one, "READDONE"), ("v60_ms", m("ms"), one, "MSDONE"), ("v60_show", m("show"), {}, "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v60.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already waiting or working"); sys.exit(2)
    before = lambda: all(done(f"v{k}_all", f"V{k}DONE") for k in (57, 58, 59))
    if not before(): out("waiting for V57DONE, V58DONE and V59DONE; a FAIL has to be mended first, those queues go before")
    while not before(): time.sleep(20)
    end = ROOT / "v60_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, env, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 4: end.write_text(f"V60FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V60FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V60DONE\n"); out(f"V60DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c)) for l, c, e, x in steps()]
    elif w == "train": train(sys.argv[2])
    else: dict(go=go, read=read, ms=ms, show=show, smoke=smoke, same=same)[w]()
