"""H149, queue v58. An accurate mode whose four readers were all trained like the one of many-ocr-18 (long.py: 16 million lines, whole SROIE labels). Asked by the owner on 30-12.
  python tools/run.py jury18 go        waits for V57DONE (never touches that queue), then everything in order; done steps are skipped, so it can be started again. Ends with v58_all.log = V58DONE or V58FAIL
  python tools/run.py jury18 plan      the steps and which are done
  python tools/run.py jury18 smoke     the measuring code on a few pictures with OLD readers standing in for the new ones; prints no score
  python tools/run.py jury18 show      the comparison (only once everything is read)

The jury keeps the shape of many-ocr-16 (two cuts, two readings, two more if they differ, vote letter by letter), its two correctors and the detector. No net of the vote exists to be trained.
  cut 1 (both edges trimmed)  lfo_11 (made: it IS the 18) and lfo_12 (new, seed 12), big reader gx_b (made: that of the 18)
  cut 2 (keeps the foot)      lff_11, lff_12 (new): the sources of lfo with footf in place of pboxf; big reader gy_b (new): the recipe of gx_b with foot in place of pbox
  footf = foot.npz made again with whole labels (PBOX_WHOLE), as pboxf was from pbox. Only sources already allowed: SROIE and CORU (CC BY 4.0) and our own drawn lines. Nothing downloaded.
  The big readers studied labels cut at the first comma, on purpose: that is the big reader of the 18.
ARMS, all read by the unchanged package with other model files:
  f18      fast mode of today = many-ocr-18                                 CONTROL 1
  a16      accurate mode of today = many-ocr-16                             CONTROL 2
  j18      THE CANDIDATE: lfo_11, lff_11, then lfo_12, lff_12
  f18b     fast mode with lfo_12        \\ the same question with the other seeds in front.
  j18b     lfo_12, lff_12, then lfo_11, lff_11  / Same four readers as j18: not independent evidence, a check that the answer does not hang on who goes first
  half     a16 with only lfo_11 and gx_b changed: what is had without training. Shown, never adopted from here

Written before looking (30-12, before any of the new readers existed). Validation only: the exam is not opened, nothing is published, the package is not changed.
Five sets: WildReceipt ("found", 423 pictures), and word F1 on CORD 800, SROIE (60 pages), srd (193) and wear2 (256 spoiled pictures, 64 receipts counted once each).
M(X - Y) = plain mean of the five differences; e = its error, paired bootstrap over pictures, sets independent.
  BEATS 18   M(j18 - f18) >= +0.5 and >= 3 e, no set below -0.3, and M(j18b - f18b) >= 2 of its e.   Half a point: for less nobody should wait longer for each photograph
  BEATS 16   M(j18 - a16) >= 3 e and no set below -0.3
  TIME       median per picture on one core not over 2.5 times that of f18
RECOMMENDATION given to the owner, who decides:
  REPLACE    all three
  RETIRE     M(j18 - f18) + 2 e < +0.5: a jury of the best readers we can train does not reach half a point over the fast mode, so an accurate mode has no reason to be
  AS IT IS   anything else: not settled; the numbers are given and nothing is changed
No limit moves afterwards and no arm is swapped in for j18. Amounts are shown beside.
Limits to say with the result: every reader is born from the same training from nothing (v8_long), so this is ONE birth; the 18 was chosen on these same sets, which favours f18 a little;
the bootstrap knows about pictures, not about the luck of a training. Readers of the 18 studied Wikipedia texts: if H148 ends in a change, the jury would have to be made again with those."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from stack import PY, ROOT, done

F1 = "train,rcpt,real_train32f*3,comma,pboxf,gface,wild,coru*4"; F2 = F1.replace("pboxf", "footf")
ARMS = dict(f18=("fast", {}), a16=("accurate", {}),
            j18=("accurate", dict(read_a="lfo_11", read_c="lff_11", read_b="lfo_12", read_d="lff_12", big_a="gx_b", big_b="gy_b")),
            f18b=("fast", dict(read_e="lfo_12")),
            j18b=("accurate", dict(read_a="lfo_12", read_c="lff_12", read_b="lfo_11", read_d="lff_11", big_a="gx_b", big_b="gy_b")),
            half=("accurate", dict(read_a="lfo_11", big_a="gx_b")))
SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); OUT = "results_v58"
STAND = dict(lfo_12="lfb_11", lff_11="pf_10", lff_12="pf_11", gy_b="pf_b")                      # smoke only


# ---------------------------------------------------------------- model files
def finish():
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    for n in ("lfo_12", "lff_11", "lff_12"): export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(O / f"{n}_q8m.onnx", O / f"{n}_q8.onnx")
    export("gy_b", "big"); make("gy_b", True, "minmax", "q8"); folders(); print("FINISHDONE")


def folders(tag="v58", stand={}):
    from many_ocr.engine import FAST, JURY
    assert FAST == ("read_e", "big_c", "fix_a") and [j[0] for j in JURY] == ["read_a", "read_c", "read_b", "read_d"], "the package changed: look at ARMS again"
    for n, (_, swap) in ARMS.items():
        p = ROOT / "models_x" / f"{tag}_{n}"; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True)
        for f, x in swap.items(): assert (p / f"{f}.onnx").exists(); shutil.copyfile(ROOT / f"onnx/{stand.get(x, x)}_q8.onnx", p / f"{f}.onnx")
        print("FOLDER", n, swap, flush=True)


# ---------------------------------------------------------------- reading
def wr_job(a):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    from realshake import files, picture
    tag, lo, n = a; R = {k: Reader(m, models=f"models_x/{tag}_{k}") for k, (m, _) in ARMS.items()}; L = files("train")[::3]; out = []
    for r in json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8"))[lo:lo + n]:
        f, w = L[r["i"]]; assert w == r["words"]; im = picture(f); d = {}
        for k, q in R.items():
            o = {}
            for l in q.read(im).lines: o.setdefault(l.row, []).append("".join(l.text.split()))
            d[k] = ["".join(v) for _, v in sorted(o.items())]
        out.append(dict(i=r["i"], words=w, read=d))
    return out


def page_job(a):
    """the pages of blend.py, each arm in its own mode"""
    import blend
    tag, s, lo, how = a; R = None
    for m in ("fast", "accurate"):
        K = [k for k, v in ARMS.items() if v[0] == m]; P = blend.job(([f"{tag}_{k}" for k in K], (m,), s, lo, how))
        for r in P: r["read"] = {k: r["read"][f"{tag}_{k}|{m}"] for k in K}
        if R is None: R = P
        else:
            assert len(R) == len(P)
            for q, r in zip(R, P): assert (q["file"], q["how"], q["words"]) == (r["file"], r["how"], r["words"]); q["read"].update(r["read"])
    return R


def read():
    from blend import KINDS
    n = len(json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8")))
    J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as p:
        W = [x for v in p.imap(wr_job, [("v58", i, 12) for i in range(0, n, 12)]) for x in v]; json.dump(W, open(ROOT / f"{OUT}wild.json", "w", encoding="utf-8"), ensure_ascii=False); print("wild", len(W), flush=True)
        R = [x for v in p.imap(page_job, [("v58", *j) for j in J]) for x in v]; json.dump(R, open(ROOT / f"{OUT}pack.json", "w", encoding="utf-8"), ensure_ascii=False)
    assert len(W) == n and n == 423; print("READDONE", len(W), len(R))


# ---------------------------------------------------------------- time
def load(sec=5.):
    """share of the whole processor in use"""
    import ctypes
    k = ctypes.windll.kernel32

    def t(): a = [ctypes.c_ulonglong() for _ in range(3)]; k.GetSystemTimes(*map(ctypes.byref, a)); return [v.value for v in a]
    a = t(); time.sleep(sec); b = t(); i, q, u = (y - x for x, y in zip(a, b)); return 1 - i / max(q + u, 1)


def card():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def ms(tag="v58", every=6, turns=3, wait=True):
    """one pinned core, arms in turns, only with the machine idle"""
    import ctypes
    import cv2; cv2.setNumThreads(1)
    from PIL import Image, ImageOps
    from blend import KINDS
    from field import files, pictures
    from many_ocr import Reader
    calm = 0; t0 = time.time()
    while wait and calm < 6:
        calm = calm + 1 if load() < .08 and card() < 15 else 0
        if time.time() - t0 > 3 * 3600: print("never idle"); sys.exit(1)
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; assert k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))
    P = dict(srd=[np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in files("srd")[::every]], wear2=[im for h in KINDS for _, _, im in list(pictures("wear2", 0, h))[::max(1, every // 3)]])
    R = {n: Reader(ARMS[n][0], models=f"models_x/{tag}_{n}") for n in ("f18", "a16", "j18")}; T = {s: {n: [] for n in R} for s in P}
    for r in R.values(): r.read(P["srd"][0])
    b0 = load(1.)
    for _ in range(turns):
        for s, Q in P.items():
            for im in Q:
                for n, r in R.items(): t = time.perf_counter(); r.read(im); T[s][n].append(1000 * (time.perf_counter() - t))
    if tag != "v58": return
    for s in T:
        for n, t in T[s].items(): print(s, n, "median ms", round(float(np.median(t))), "p90", round(float(np.quantile(t, .9))), "pictures", len(P[s]), "readings", len(t))
    b1 = load(); g = card(); print(f"load before {b0:.2f} and after {b1:.2f}, card after {g} %")
    if b1 > .15 or g > 15: print("something else was working: measured again"); return ms(tag, every, turns, wait)
    json.dump(T, open(ROOT / f"{OUT}ms.json", "w")); print("MSDONE")


# ---------------------------------------------------------------- the comparison
def values(tag=OUT):
    import realshake as S
    from blend import by_receipt
    from field import MONEY, f1, score
    V = {}; R = json.load(open(ROOT / f"{tag}wild.json", encoding="utf-8")); b = np.random.default_rng(0).integers(0, len(R), (4000, len(R))); V["wildreceipt"] = {}
    for n in ARMS: v = S.score(R, lambda r, n=n: r["read"][n]); V["wildreceipt"][n] = (float(S.found(v)), S.found(v, b), float(S.trip(v)))
    Q = json.load(open(ROOT / f"{tag}pack.json", encoding="utf-8")); G = dict(cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie", srd=lambda r: r["set"] == "srd", wear2=lambda r: r["set"] == "wear2")
    for j, (g, ok) in enumerate(G.items()):
        P = [r for r in Q if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); W = [u(r["words"]) for r in P]; V[g] = {}
        for n in ARMS:
            T = [u(r["read"][n]) for r in P]; v = by_receipt(P, score(W, T)); b = np.random.default_rng(j + 1).integers(0, len(v), (4000, len(v))); V[g][n] = (float(f1(v)), f1(v, b), float(f1(score(W, T, MONEY))))
    return V


def minus(V, a, b):
    """-> {set: (difference, error)}, mean of the sets, its error"""
    D = {g: (V[g][a][0] - V[g][b][0], float((V[g][a][1] - V[g][b][1]).std())) for g in SETS}
    return D, float(np.mean([d for d, _ in D.values()])), sum(e * e for _, e in D.values()) ** .5 / len(SETS)


def verdict(A, B, C, slow):
    """A = j18 - f18, B = j18b - f18b, C = j18 - a16 (as given by minus), slow = times the time of f18"""
    low = lambda D: [g for g in SETS if D[g][0] < -.3]
    over = A[1] >= .5 and A[1] >= 3 * A[2] and not low(A[0]) and B[1] >= 2 * B[2]; old = C[1] >= 3 * C[2] and not low(C[0]); quick = slow <= 2.5
    r = "REPLACE" if over and old and quick else "RETIRE" if A[1] + 2 * A[2] < .5 else "AS IT IS"
    return r, dict(beats18=over, beats16=old, time=quick)


def show(tag=OUT):
    V = values(tag); T = json.load(open(ROOT / f"{tag}ms.json")); m = {n: float(np.median(t)) for n, t in T["srd"].items()}
    print(f"{'set':12s}" + "".join(f"{n:>8s}" for n in ARMS)); [print(f"{g:12s}" + "".join(f"{V[g][n][0]:8.2f}" for n in ARMS)) for g in SETS]
    print("\namounts (WildReceipt: triples)"); [print(f"{g:12s}" + "".join(f"{V[g][n][2]:8.2f}" for n in ARMS)) for g in SETS]; print(); M = {}
    for a, b in (("j18", "f18"), ("j18b", "f18b"), ("j18", "a16"), ("f18", "a16"), ("half", "f18"), ("half", "a16"), ("j18", "half"), ("f18b", "f18")):
        M[a, b] = D, d, e = minus(V, a, b); print(f"{a:>5s} - {b:5s} MEAN {d:+.2f}+-{e:.2f}   " + "  ".join(f"{g} {x:+.2f}+-{y:.2f}" for g, (x, y) in D.items()))
    print("\nmedian ms on one core, srd:", {n: round(v) for n, v in m.items()}, " times f18:", {n: round(v / m["f18"], 2) for n, v in m.items()})
    r, why = verdict(M["j18", "f18"], M["j18b", "f18b"], M["j18", "a16"], m["j18"] / m["f18"]); print("\nRECOMMENDATION", r, why)
    json.dump(dict(scores={g: {n: [x[0], x[2]] for n, x in v.items()} for g, v in V.items()}, minus={f"{a}-{b}": x for (a, b), x in M.items()}, ms=m, recommendation=r, why=why), open(ROOT / f"{tag}table.json", "w"), indent=1); print("SHOWDONE")


def smoke():
    """A few pictures of every set with old readers in the place of the new ones; the answers are not printed. Then the rules on made-up numbers."""
    folders("smoke58", STAND); W = wr_job(("smoke58", 0, 2)); R = [x for j in (("srd", 0, "as it is"), ("wear2", 0, "blur"), ("big", 0, ""), ("val", 0, "")) for x in page_job(("smoke58", *j))]
    assert all(set(r["read"]) == set(ARMS) for r in W + R); print("read", len(W), len(R), sorted({(r["set"], r["how"]) for r in R}), "same text j18 and a16:", sum(r["read"]["j18"] == r["read"]["a16"] for r in R), "f18 and a16:", sum(r["read"]["f18"] == r["read"]["a16"] for r in R), flush=True)
    json.dump(W, open(ROOT / "smoke58wild.json", "w", encoding="utf-8")); json.dump(R, open(ROOT / "smoke58pack.json", "w", encoding="utf-8")); V = values("smoke58"); assert all(set(V[g]) == set(ARMS) and np.isfinite(V[g]["j18"][0]) for g in SETS); minus(V, "j18", "f18")
    ms("smoke58", 60, 1, False)
    f = lambda d, e, bad=0.: ({g: (d if i or not bad else bad, e) for i, g in enumerate(SETS)}, d, e)
    for x, y in ((((f(1, .1), f(1, .1), f(2, .1), 2.)), "REPLACE"), ((f(1, .1), f(1, .1), f(2, .1), 2.6), "AS IT IS"), ((f(1, .1, -.4), f(1, .1), f(2, .1), 2.), "AS IT IS"), ((f(.1, .1), f(1, .1), f(2, .1), 2.), "RETIRE"), ((f(.4, .1), f(1, .1), f(2, .1), 2.), "AS IT IS"), ((f(1, .5), f(1, .1), f(2, .1), 2.), "AS IT IS"), ((f(1, .1), f(.1, .1), f(2, .1), 2.), "AS IT IS")): assert verdict(*x)[0] == y, (x, y)
    for n in ARMS: shutil.rmtree(ROOT / f"models_x/smoke58_{n}")
    [(ROOT / f"smoke58{x}.json").unlink() for x in ("wild", "pack")]; print("SMOKEDONE")


# ---------------------------------------------------------------- the queue
def steps():
    """(log, command, extra environment, word that ends it)"""
    long = lambda n, src, seed: (n, ["research/readers/long.py", "train", n, "--src", src, "--views", "16e6", "--seed", str(seed)], {}, "DONE")
    return [("v58_foot", ["research/datasets/pboxes.py", "build"], dict(PBOX_NAME="footf", PBOX_M="-0.12:0", PBOX_WHOLE="1"), "PBOXDONE"), ("v58_pack", ["research/readers/long.py", "pack", "footf"], {}, "PACKDONE"),
            ("gy_b", ["research/readers/nearby.py", "near", "gy_b", "--arch", "big", "--init", "v6_big.pt", "--rcpt", "--epochs", "1", "--lr", "5e-4", "--extra", "corux4", "--blind", "--also", "comma,foot,gface,wild", "--seed", "10"], {}, "DONE"),
            long("lff_11", F2, 11), long("lfo_12", F1, 12), long("lff_12", F2, 12),
            ("v58_finish", ["research/readers/jury18.py", "finish"], {}, "FINISHDONE"), ("v58_read", ["research/readers/jury18.py", "read"], dict(OMP_NUM_THREADS="1"), "READDONE"), ("v58_ms", ["research/readers/jury18.py", "ms"], dict(OMP_NUM_THREADS="1"), "MSDONE"), ("v58_show", ["research/readers/jury18.py", "show"], {}, "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v58.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already waiting or working"); sys.exit(2)
    if not done("v57_all", "V57DONE"): out("waiting for V57DONE; a V57FAIL has to be mended first, that queue goes before")
    while not done("v57_all", "V57DONE"): time.sleep(20)
    end = ROOT / "v58_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, env, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V58FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "a" if cmd[0] == "research/readers/long.py" else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V58FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min, free {shutil.disk_usage(ROOT).free / 2 ** 30:.1f} GB")
    end.write_text("V58DONE\n"); out(f"V58DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c), " ".join(f"{a}={b}" for a, b in e.items())) for l, c, e, x in steps()]
    else: dict(go=go, finish=finish, read=read, ms=ms, show=show, smoke=smoke)[w]()
