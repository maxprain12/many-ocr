"""H159, queue v63. Two small readers, and the height of the line in the photograph says which one reads it.
  python tools/run.py route go        everything in order; done steps are skipped and a cut training goes on. Ends with v63_all.log = V63DONE or V63FAIL and the step
  python tools/run.py route plan | smoke | show

WHY     v62 (tiny.py) ended SPLIT: a reader that studied lines of 7-16 pixels reads small pictures better (+2.31 in 423 of them) and pictures at their size worse (-1.05 in WildReceipt,
        -1.16 in CORD). The package knows how many pixels high each line is before it reads it. So the reader of few pixels is called only for the low lines; the others keep theirs.
        One network runs per line, as today: no more time, 1.4 MB more of weights.
ARMS    seeds 11 and 12
  cm    CONTROL: the small reader of many-ocr-19 (cm_11; its twin cm_12) for every line
  ro    the same cm, and px for the lines of T pixels or fewer
  px    the reader of few pixels for every line. Shown, decides nothing
  px_11 and px_12 go on from ti_11 and ti_12 (v62) with the 2 million lines of commas that made cm out of lfo (comma_train.py, same sources, rate and seed): without that the 19 would lose its commas
T       chosen once, on 210 pictures of the training part of WildReceipt that v62 did not read (every third one from the second), at 1x, 0.71x and 0.5x: among never, 8, 9, 10, 11, 12, 13, 14, 16,
        20 and always, the one that finds most labels in the mean of the three sizes and the two seeds; if two tie, the lower. Written in route_T.json and not touched afterwards

Written on 1-1-2027 after reading v62 and before training px or reading anything with two readers. Validation only; the exam is not opened, nothing is published, the package is not changed.
BETTER     ro - cm on the 423 pictures at 0.5x and 0.71x, mean of the two: 3 errors or more with EACH seed and 2 points or more in the mean of the seeds (the bar of v62);
           and mean of the seeds not under -0.3 on any of the five sets at their size (WildReceipt, CORD 800, SROIE, srd, wear2);
           and in the 68 Spanish receipts, mean of the seeds, amounts not under -0.5
SPLIT      the first holds and one of the others does not. Not adopted
otherwise NOT BETTER, and few pixels is closed.
Limits to say: large pictures shrunk by us, not photographs born small; the training damage is of the family of the test; the 423 and the 68 have been looked at before, and v62, read on those 423,
is what suggested this; one birth (v8_long), two seeds."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from stack import PY, ROOT, done

SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); OUT = "results_v63"; SIZES = (.5, .7071); GRID = (0, 8, 9, 10, 11, 12, 13, 14, 16, 20, 999); SEEDS = (11, 12)
ARMS = tuple(f"{a}_{s}" for a in ("cm", "ro", "px") for s in SEEDS); BASE = ROOT / "models_x/pkg18"                          # only read_e changes between the 18 and the 19


def train(name):
    import argparse, long
    import comma_train as C
    s = int(name[-2:]); long.main(argparse.Namespace(what="train", name=name, src=f"{C.SRC},cma", blindsrc="coru", views="2e6", init=f"ti_{s}.pt", arch="far2", bs=256, lr=2.5e-4, prune=.5, seed=s, twin=0., choose="blind"))


def folder(n, tag="v63"): return ROOT / f"models_x/{tag}_{n}"


def folders(src, tag="v63"):
    for n, o in src.items():
        p = folder(n, tag); shutil.copytree(BASE, p, dirs_exist_ok=True); shutil.copyfile(ROOT / f"onnx/{o}_q8.onnx", p / "read_e.onnx")


def finish():
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    for s in SEEDS: n = f"px_{s}"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(O / f"{n}_q8m.onnx", O / f"{n}_q8.onnx")
    folders({n: n for s in SEEDS for n in (f"cm_{s}", f"px_{s}")}); print("FINISHDONE")


# ---------------------------------------------------------------- the reader with two readers
def height(q):
    """pixels of the strip that cut() takes for the first cut, before it is brought to 32"""
    from many_ocr import engine as E
    v = ((q[3] - q[0]) + (q[2] - q[1])) / 2; t, b = E.CUTS[0]; q = q + np.stack([-v * t, -v * t, v * b, v * b]); return int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))


def both(base, small, T, turn=True):
    """Reader of the package with the small reader of `small` for the lines of T pixels or fewer. Turning the picture is decided by the one of always."""
    from many_ocr import Reader
    r = Reader("fast", models=base, turn=turn); m = r.m[0]; A, B = m.r, Reader("fast", models=small).m[0].r; plain = r.line; r.T = T; r.low = 0; r.all = 0

    def line(g, q):
        low = height(q) <= r.T; r.low += low; r.all += 1; m.r = B if low else A
        try: return plain(g, q)
        finally: m.r = A
    r.line = line; return r


def cut_at():
    if TAG != "v63": return 12
    return json.load(open(ROOT / "route_T.json"))["T"]


TAG = os.environ.get("ROUTE_TAG", "v63")


def readers():
    from many_ocr import Reader
    T = cut_at(); R = {}; f = lambda n: folder(n, TAG)
    for t in (True, False):
        e = "" if t else "_off"
        for s in SEEDS: R[f"cm_{s}{e}"] = (Reader("fast", models=f(f"cm_{s}"), turn=t), 2.); R[f"ro_{s}{e}"] = (both(f(f"cm_{s}"), f(f"px_{s}"), T, t), 2.); R[f"px_{s}{e}"] = (Reader("fast", models=f(f"px_{s}"), turn=t), 2.)
    return R


# ---------------------------------------------------------------- T
def remember(r):
    """a network that answers the same strip from memory: the heights tried share almost everything"""
    class Keep:
        d = {}

        def run(s, o, x):
            k = x["x"].tobytes()
            if k not in s.d: s.d[k] = r.run(o, x)
            return s.d[k]
    k = Keep(); k.d = {}; return k


def pick_job(a):
    import cv2; cv2.setNumThreads(1)
    from enlarge import rows
    from many_ocr import Reader, engine as E
    from realshake import files, picture
    lo, n = a; L = files("train")[1::3][:210]; out = []; plain = E.detect; seen = {}

    def look(net, g, *k):
        q = (g.shape, g.tobytes())
        if q not in seen: seen[q] = plain(net, g, *k)
        return seen[q]
    E.detect = look; R = {}
    for s in SEEDS:
        r = Reader("fast", models=folder(f"cm_{s}", TAG)); A, B = remember(r.m[0].r), remember(Reader("fast", models=folder(f"px_{s}", TAG)).m[0].r); r.m[0].r = A; R[s] = (r, A, B, r.line)
    for i in range(lo, min(lo + n, len(L))):
        f, w = L[i]; im = picture(f); o = dict(i=i, words=w, read={}, heights=[])
        for z in (1., *SIZES[::-1]):
            b = im if z == 1. else cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
            for s, (r, A, B, line) in R.items():
                for T in GRID:
                    def two(g, q, r=r, A=A, B=B, line=line, T=T):
                        h = height(q); r.m[0].r = B if h <= T else A
                        if T == 0 and s == SEEDS[0]: o["heights"].append((z, h))
                        try: return line(g, q)
                        finally: r.m[0].r = A
                    r.line = two; o["read"][f"{s}|{z}|{T}"] = rows(r.read(b))
                A.d.clear(); B.d.clear()
            seen.clear()
        out.append(o)
    E.detect = plain; return out


def pick():
    import realshake as S
    with Pool(8) as p: P = [x for v in p.imap(pick_job, [(i, 5) for i in range(0, 210, 5)]) for x in v]
    assert len(P) == 210; json.dump(P, open(ROOT / f"{OUT}pick.json", "w", encoding="utf-8"), ensure_ascii=False); choose_T(P)


def choose_T(P, write=True):
    import realshake as S
    Z = (1., *SIZES[::-1]); M = {T: {(s, z): float(S.found(S.score(P, lambda r: r["read"][f"{s}|{z}|{T}"]))) for s in SEEDS for z in Z} for T in GRID}; m = {T: float(np.mean(list(v.values()))) for T, v in M.items()}; T = max(GRID, key=lambda t: (round(m[t], 6), -t))
    if write:
        print("the 210 pictures that choose T; mean of the seeds at", Z)
        for t in GRID: print(f"  T {t:3d}  " + "  ".join(f"{np.mean([M[t][s, z] for s in SEEDS]):.2f}" for z in Z) + f"   mean {m[t]:.3f}")
        H = [h for r in P for h in r["heights"]]; print("  median height of the boxes", {z: float(np.median([h for y, h in H if y == z])) for z in Z})
        json.dump(dict(T=T, mean=m), open(ROOT / "route_T.json", "w")); print("T =", T); print("PICKDONE")
    return T


# ---------------------------------------------------------------- reading what decides
def wild_job(a):
    import cv2; cv2.setNumThreads(1)
    from enlarge import all_read, looker, rows
    from realshake import files, picture
    lo, n = a; L = files("train")[::3]; R = readers(); Z = {2.: looker(2.)}; S = {k: v for k, v in R.items() if not k.endswith("_off")}; two = R[f"ro_{SEEDS[0]}"][0]; out = []
    for i in range(lo, min(lo + n, len(L), 423)):
        f, w = L[i]; im = picture(f); two.low = two.all = 0; P, t = all_read(R, Z, im); o = dict(i=i, words=w, turned=t, low=[(two.low, two.all)], read={k: rows(p) for k, p in P.items()})
        for x, s in enumerate(SIZES): two.low = two.all = 0; P, _ = all_read(S, Z, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)); o["read"] |= {f"{k}|{x}": rows(p) for k, p in P.items()}; o["low"].append((two.low, two.all))
        out.append(o)
    return out


def page_job(a):
    import enlarge
    enlarge.readers = readers; return enlarge.page_job(a)


def es_job(F):
    import cv2; cv2.setNumThreads(1)
    import comma as C
    R = {k: r for k, (r, _) in readers().items() if not k.endswith("_off")}; return {f: {k: [l.text for l in r.read(C.shot(f)).lines] for k, r in R.items()} for f in F}


def read():
    import comma as C
    from blend import KINDS
    J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]; F = C.names(); w = lambda n, v: json.dump(v, open(ROOT / f"{OUT}{n}.json", "w", encoding="utf-8"), ensure_ascii=False)
    with Pool(8) as p:
        W = [x for v in p.imap(wild_job, [(i, 9) for i in range(0, 423, 9)]) for x in v]; w("wild", W); print("wild", len(W), flush=True)
        E = {f: d for v in p.imap(es_job, [F[i:i + 6] for i in range(0, len(F), 6)]) for f, d in v.items()}; w("es", E); R = [x for v in p.imap(page_job, J) for x in v]; w("pack", R)
    assert len(W) == 423 and len(E) == 68; print("READDONE", len(W), len(E), len(R))


# ---------------------------------------------------------------- the answer
def verdict(seeds, five, spain):
    if not (all(d >= 3 * e and d > 0 for d, e in seeds) and np.mean([d for d, _ in seeds]) >= 2): return "NOT BETTER"
    return "BETTER" if all(five[g] >= -.3 for g in SETS) and spain >= -.5 else "SPLIT"


def small(P):
    import realshake as S
    b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); o = {}
    for k in ARMS: v = [S.score(P, lambda r, k=k, x=x: r["read"][f"{k}|{x}"]) for x in range(len(SIZES))]; o[k] = ([float(S.found(y)) for y in v], np.mean([S.found(y, b) for y in v], 0))
    return o


def show(tag=OUT):
    import comma as C
    import jury18
    P = json.load(open(ROOT / f"{tag}wild.json", encoding="utf-8")); V = small(P); print("T =", cut_at(), "\nSMALL PICTURES, text read,", len(P), "pictures at", SIZES, "- this decides")
    print("  lines read by the reader of few pixels, at 1x and at those sizes:", " ".join(f"{100 * sum(r['low'][x][0] for r in P) / max(1, sum(r['low'][x][1] for r in P)):.0f} %" for x in range(3)))
    for k in ARMS: print(f"  {k:6s}", " ".join(f"{x:.2f}" for x in V[k][0]), f"  mean {np.mean(V[k][0]):.2f}")
    A = [(float(np.mean(V[f"ro_{s}"][0]) - np.mean(V[f"cm_{s}"][0])), float((V[f"ro_{s}"][1] - V[f"cm_{s}"][1]).std())) for s in SEEDS]
    for s, (d, e) in zip(SEEDS, A): print(f"  ro - cm seed {s}  {d:+.2f}+-{e:.2f}   by size", " ".join(f"{x - y:+.2f}" for x, y in zip(V[f"ro_{s}"][0], V[f"cm_{s}"][0])))
    print(f"  mean of the seeds {np.mean([d for d, _ in A]):+.2f}"); jury18.ARMS = dict.fromkeys(f"{k}{t}" for t in ("", "_off") for k in ARMS); V = jury18.values(tag); K = {}
    for t, w in (("", "AT THEIR SIZE, as it is: this decides"), ("_off", "never turned, shown")):
        print(w); K[w] = {}
        for g in SETS:
            v = V[g]; d = [v[f"ro_{s}{t}"][0] - v[f"cm_{s}{t}"][0] for s in SEEDS]; e = float(np.mean([v[f"ro_{s}{t}"][1] - v[f"cm_{s}{t}"][1] for s in SEEDS], 0).std()); K[w][g] = (float(np.mean(d)), e)
            print(f"  {g:12s}", "  ".join(f"{k} {v[k + t][0]:.2f} [{v[k + t][2]:.1f}]" for k in ARMS), "  ro - cm:", " ".join(f"{x:+.2f}" for x in d), f"  mean {np.mean(d):+.2f}+-{e:.2f}")
        if not t: five = {g: K[w][g][0] for g in SETS}
    E = C.spain(json.load(open(ROOT / f"{tag}es.json", encoding="utf-8")), ARMS); print("THE 68 SPANISH RECEIPTS, against cm_11"); C.table(E, ARMS, "cm_11"); es = float(np.mean([E[f"ro_{s}"]["money"] - E[f"cm_{s}"]["money"] for s in SEEDS])); print(f"  ro - cm amounts, mean of the seeds {es:+.2f}: this decides")
    a = verdict(A, five, es); json.dump(dict(answer=a, T=cut_at(), small=A, tables=K, spain=es), open(ROOT / f"{tag}table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def smoke():
    """the measuring code on a few pictures, with old readers standing in; prints no score"""
    global TAG
    TAG = "smoke63"; folders(dict(cm_11="cm_11", cm_12="cm_12", px_11="ti_11", px_12="ti_12"), TAG); import io; from contextlib import redirect_stdout
    P = pick_job((0, 2)); assert all(len(r["read"]) == 2 * 3 * len(GRID) for r in P); choose_T(P, False)
    from enlarge import rows
    from many_ocr import Reader
    from realshake import files, picture
    for i, r in enumerate(P):
        im = picture(files("train")[1::3][i][0])
        for T, k in ((0, "cm_11"), (999, "px_11")):                                                                          # never and always are the plain package but for the turn, which cm decides
            x = Reader("fast", models=folder(k, TAG), turn=False).read(im)
            if r["read"][f"11|1.0|{T}"] != rows(x): print("  differs from the plain reader (turned?)", i, T, Reader("fast", models=folder("cm_11", TAG)).read(im).turned)
        assert rows(both(folder("cm_11", TAG), folder("px_11", TAG), 12).read(im)) == r["read"]["11|1.0|12"]
    W = wild_job((0, 2)); R = [x for j in (("srd", 0, "as it is"), ("wear2", 0, "blur"), ("big", 0, ""), ("val", 0, "")) for x in page_job(j)]; import comma as C; F = C.names(); es = es_job(F[:2]); es = {f: es[F[i % 2]] for i, f in enumerate(F)}
    assert all(set(r["read"]) == {f"{k}{t}" for t in ("", "_off") for k in ARMS} for r in R) and any(r["read"]["ro_11|0"] != r["read"]["cm_11|0"] for r in W)
    for x, v in (("wild", W), ("pack", R), ("es", es)): json.dump(v, open(ROOT / f"smoke63{x}.json", "w", encoding="utf-8"))
    with redirect_stdout(io.StringIO()): show("smoke63")
    ok = dict.fromkeys(SETS, 0.)
    for a, y in ((([(3, .8), (2.5, .8)], ok, 0), "BETTER"), (([(3, .8), (2, .8)], ok, 0), "NOT BETTER"), (([(1.9, .2), (1.9, .2)], ok, 0), "NOT BETTER"), (([(3, .8), (2.5, .8)], ok | dict(cord800=-.4), 0), "SPLIT"), (([(3, .8), (2.5, .8)], ok, -.6), "SPLIT")): assert verdict(*a) == y
    [f.unlink() for f in ROOT.glob("smoke63*.json")]; [shutil.rmtree(folder(n, TAG)) for n in ("cm_11", "cm_12", "px_11", "px_12")]; print("SMOKEDONE")


# ---------------------------------------------------------------- the queue
def steps():
    one = dict(OMP_NUM_THREADS="1"); t = lambda n: (n, ["research/readers/route.py", "train", n], {}, "DONE"); s = lambda log, cmd, word, env={}: (log, ["research/readers/route.py", cmd], env, word)
    return [t("px_11"), t("px_12"), s("v63_finish", "finish", "FINISHDONE"), s("v63_pick", "pick", "PICKDONE", one), s("v63_read", "read", "READDONE", one), s("v63_show", "show", "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v63.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    assert done("v62_all", "V62DONE"), "v62 has not ended"; end = ROOT / "v63_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, env, word in steps():
        if cmd[1] == "train" and (ROOT / f"{log}.log").exists(): assert f'"init": "ti_{log[-2:]}.pt"' in (ROOT / f"{log}.log").read_text(encoding="utf-8"), f"{log} is the name of another reader"
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V63FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "a" if cmd[1] == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V63FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V63DONE\n"); out(f"V63DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c)) for l, c, e, x in steps()]
    elif w == "train": train(sys.argv[2])
    else: dict(go=go, finish=finish, pick=pick, read=read, show=show, smoke=smoke)[w]()
