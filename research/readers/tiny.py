"""H157, queue v62. In small photographs it is the READER that fails (enlarge_text.py): let it study lines of few pixels.
  python tools/run.py tiny go        everything in order; done steps are skipped and a cut training goes on from its last copy. Ends with v62_all.log = V62DONE or V62FAIL and the step
  python tools/run.py tiny plan      the steps and which are done
  python tools/run.py tiny sample    tiny_sample.png: left the training line, right the same line at 16, 12, 10, 8 and 7 pixels. No torch
  python tools/run.py tiny check     the same picture made by torch and by numpy must agree (needs the card free)
  python tools/run.py tiny show      the comparison (only once everything is read)

WHAT  40 % of the lines of each batch are taken down to 7-16 pixels high (each line its own height and its own phase of the pixel grid, average over the area, as a small photograph does)
and back to 32 (straight interpolation, as cut() does), after the neighbours of nearby.py and before the contrast, blur and noise of always. The other 60 % are not touched.
Why 7 to 16: labelled lines of the 423 pictures measure 8 pixels (median) at 0.5x and 11.3 at 0.71x; the package does not read lines under 6. Only the heights were looked at, no reading.
ARMS, 16 million lines studied, seeds 11 and 12, same sources as the reader of the 18, nothing new downloaded:
  ti   with few pixels
  ct   the same without them        CONTROL. It is not trained again: it is the arm of v61 with the same --choose (bl_11, bl_12 with blind; sl_11, sl_12 with seen)
RULE FOR --choose, fixed before v61 ended: seen if v61 answers BETTER, blind if not. ti uses the same as its control.
  f18 the reader of the 18, shown as a reference, decides nothing

Written on 31-12 before training anything and before v61 ended. Validation only; the exam is not opened, nothing is published, the package is not changed.
Whole fast mode of the package, only the small reader changed. Text READ, not boxes: labels found in the 423 pictures of WildReceipt shrunk to 0.5x and 0.71x, mean of the two sizes.
BETTER    ti - ct on that mean: 3 errors or more with EACH of the two seeds, and 2 points or more in the mean of the two seeds (small was 9 ahead in 141 of them),
          and mean of the two seeds not under -0.3 on any of the five sets at their size (WildReceipt, CORD 800, SROIE, srd, wear2)
SPLIT     the first holds and the second does not: it helps small pictures and costs elsewhere. Not adopted
otherwise NOT BETTER, and few pixels in the training is closed (shake.py was the first try, with one pass).
Shown, not deciding: 0.35x is not measured (half of its lines are under 6 pixels); each size alone; amounts; without turning pictures.
Limits to say: large pictures shrunk by us, not photographs born small; the training damage is of the same family as the test; the set also served to choose readers; one birth (v8_long), two seeds."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from jury18 import F1 as SRC
from stack import PY, ROOT, done

SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); OUT = "results_v62"; TAG = "v62"; SIZES = (.5, .7071); LOW, HIGH, PART = 7, 16, .4


# ---------------------------------------------------------------- the damage
def halves(n, s, phase):
    """two matrices, down (coarse x n) and up (n x coarse): n pixels averaged over a grid of pixels 1/s wide that starts `phase` (0-1) of a pixel early, then straight interpolation back to n."""
    z = 1 / s; m = int(np.ceil(n * s + phase)) + 1; e = (np.arange(m + 1) - phase) * z                                      # edges of the coarse pixels
    A = np.clip(np.minimum(e[1:, None], np.arange(n) + 1) - np.maximum(e[:-1, None], np.arange(n)), 0, None); keep = A.sum(1) > 1e-6; A, c = A[keep], ((e[1:] + e[:-1]) / 2)[keep]
    A /= A.sum(1, keepdims=True); x = np.arange(n) + .5; i = np.clip(np.searchsorted(c, x) - 1, 0, max(len(c) - 2, 0)); t = np.clip((x - c[i]) / (c[i + 1] - c[i]), 0, 1); U = np.zeros((n, len(c)))
    U[np.arange(n), i] = 1 - t; U[np.arange(n), i + 1] += t; return A.astype(np.float32), U.astype(np.float32)


def kernel(n, s, phase): A, U = halves(n, s, phase); return U @ A


def few_np(x, h, p, q):
    """one line, h pixels high, phases p and q"""
    return kernel(x.shape[0], h / 32, p) @ x.astype(np.float32) @ kernel(x.shape[1], h / 32, q).T


def few(x, rng, part=PART):
    """uint8 B,32,w (card) -> uint8 B,32,w"""
    import torch
    B, H, w = x.shape; i = np.flatnonzero(rng.random(B) < part); h = rng.integers(LOW, HIGH + 1, len(i)); o = x.clone()
    for k in np.unique(h):                                                                                                   # one phase per height and batch
        j = torch.from_numpy(i[h == k]).to(x.device); (a, u), (b, v) = ([torch.from_numpy(m).to(x.device) for m in halves(n, k / 32, rng.random())] for n in (H, w)); o[j] = (u @ (a @ x[j].float() @ b.T) @ v.T).clamp(0, 255).round().to(torch.uint8)
    return o


def train(name, choose):
    """long.py as it is; only what `augment` receives changes. `keep` validates with clean lines, as always (train2 took its own augment before)"""
    import train2  # noqa: F401  its validation keeps the plain augmentation
    import long
    old, rng = long.augment, np.random.default_rng([int(name[-2:]), 157, time.time_ns() % 2 ** 31 if (long.CK / f"{name}.state.pt").exists() else 0]); long.augment = lambda x: old(few(x, rng))
    import argparse
    long.main(argparse.Namespace(what="train", name=name, src=SRC, blindsrc="coru", views="16e6", init="v8_long.pt", arch="far2", bs=256, lr=1e-3, prune=.5, seed=int(name[-2:]), twin=0., choose=choose))


def lines(n=12):
    from data import D
    z = np.load(D / "real_train32.npz"); i = np.flatnonzero((z["W"] > 200) & (z["W"] < 370))[:n]; return z["X"][i][:, :, :384]


def sample():
    from PIL import Image
    r = np.random.default_rng(0); X = lines(); Image.fromarray(np.vstack([np.hstack([np.pad(v, 2) for v in [x, *(few_np(x, h, r.random(), r.random()).clip(0, 255).round().astype(np.uint8) for h in (16, 12, 10, 8, 7))]]) for x in X])).save("tiny_sample.png"); print("SAMPLEDONE")


def check():
    import torch
    X = lines(); x = torch.from_numpy(X).cuda(); y = few(x, np.random.default_rng(5), 1.).cpu().numpy(); r = np.random.default_rng(5); r.random(len(X)); h = r.integers(LOW, HIGH + 1, len(X)); d = 0
    for k in np.unique(h):
        p, q = r.random(), r.random()
        for j in np.flatnonzero(h == k): d = max(d, np.abs(few_np(X[j], k, p, q).clip(0, 255) - y[j]).max())
    assert d <= .51, d
    assert torch.equal(few(x, r, 0.), x); print("CHECKDONE %.3f" % d)


# ---------------------------------------------------------------- the readers
def choice(): return "seen" if json.load(open(ROOT / "results_v61table.json"))["answer"] == "BETTER" else "blind"
def names(): c = dict(seen="sl", blind="bl")[choice()]; return dict(f18=None, ti_11="ti_11", ti_12="ti_12", ct_11=f"{c}_11", ct_12=f"{c}_12")
ARMS = ("f18", "ti_11", "ti_12", "ct_11", "ct_12")


def folders(N):
    for n, src in N.items():
        p = ROOT / f"models_x/{TAG}_{n}"; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True); assert (p / "read_e.onnx").exists()
        if src: shutil.copyfile(ROOT / f"onnx/{src}_q8.onnx", p / "read_e.onnx")


def finish():
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    for n in ("ti_11", "ti_12"): export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(O / f"{n}_q8m.onnx", O / f"{n}_q8.onnx")
    folders(names()); print("FINISHDONE")


def readers():
    from many_ocr import Reader
    R = {k: (Reader("fast", models=f"models_x/{TAG}_{k}"), 2.) for k in ARMS}; return R | {f"{k}_off": (Reader("fast", models=f"models_x/{TAG}_{k}", turn=False), 2.) for k in ARMS}


def wild_job(a):
    import cv2; cv2.setNumThreads(1)
    from enlarge import all_read, looker, rows
    from realshake import files, picture
    lo, n = a; L = files("train")[::3]; R = readers(); Z = {2.: looker(2.)}; S = {k: v for k, v in R.items() if not k.endswith("_off")}; out = []
    for i in range(lo, min(lo + n, len(L), 423)):
        f, w = L[i]; im = picture(f); P, t = all_read(R, Z, im); o = dict(i=i, words=w, turned=t, read={k: rows(p) for k, p in P.items()})
        for x, s in enumerate(SIZES): P, _ = all_read(S, Z, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)); o["read"] |= {f"{k}|{x}": rows(p) for k, p in P.items()}
        out.append(o)
    return out


def page_job(a):
    import enlarge
    enlarge.readers = readers; return enlarge.page_job(a)


def read():
    from blend import KINDS
    J = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as p:
        W = [x for v in p.imap(wild_job, [(i, 9) for i in range(0, 423, 9)]) for x in v]; json.dump(W, open(ROOT / f"{OUT}wild.json", "w", encoding="utf-8"), ensure_ascii=False); print("wild", len(W), flush=True)
        R = [x for v in p.imap(page_job, J) for x in v]; json.dump(R, open(ROOT / f"{OUT}pack.json", "w", encoding="utf-8"), ensure_ascii=False)
    assert len(W) == 423; print("READDONE", len(W), len(R))


# ---------------------------------------------------------------- the answer
def verdict(seeds, five):
    """seeds: (difference, error) in small pictures of each seed; five: {set: mean difference at its size}"""
    if not (all(d >= 3 * e and d > 0 for d, e in seeds) and np.mean([d for d, _ in seeds]) >= 2): return "NOT BETTER"
    return "BETTER" if all(five[g] >= -.3 for g in SETS) else "SPLIT"


def small(P):
    """{arm: (points at each size, bootstrap of the mean of the sizes)}"""
    import realshake as S
    b = np.random.default_rng(0).integers(0, len(P), (4000, len(P))); o = {}
    for k in ARMS: v = [S.score(P, lambda r, k=k, x=x: r["read"][f"{k}|{x}"]) for x in range(len(SIZES))]; o[k] = ([float(S.found(y)) for y in v], np.mean([S.found(y, b) for y in v], 0))
    return o


def show(tag=OUT):
    import jury18
    P = json.load(open(ROOT / f"{tag}wild.json", encoding="utf-8")); V = small(P); print("control:", names() if tag == OUT else "stand-in", "\nSMALL PICTURES, text read,", len(P), "pictures at", SIZES, "- this decides")
    for k in ARMS: print(f"  {k:6s}", " ".join(f"{x:.2f}" for x in V[k][0]), f"  mean {np.mean(V[k][0]):.2f}")
    A = [(float(np.mean(V[f"ti_{s}"][0]) - np.mean(V[f"ct_{s}"][0])), float((V[f"ti_{s}"][1] - V[f"ct_{s}"][1]).std())) for s in (11, 12)]
    for s, (d, e) in zip((11, 12), A): print(f"  ti - ct seed {s}  {d:+.2f}+-{e:.2f}   by size", " ".join(f"{x - y:+.2f}" for x, y in zip(V[f"ti_{s}"][0], V[f"ct_{s}"][0])))
    print(f"  mean of the seeds {np.mean([d for d, _ in A]):+.2f}"); N = [f"{k}{t}" for t in ("", "_off") for k in ARMS]; jury18.ARMS = dict.fromkeys(N); V = jury18.values(tag); K = {}
    for t, w in (("", "AT THEIR SIZE, as it is: this decides"), ("_off", "never turned, shown")):
        print(w); K[w] = {}
        for g in SETS:
            v = V[g]; d = [v[f"ti_{s}{t}"][0] - v[f"ct_{s}{t}"][0] for s in (11, 12)]; e = float(np.mean([v[f"ti_{s}{t}"][1] - v[f"ct_{s}{t}"][1] for s in (11, 12)], 0).std()); K[w][g] = (float(np.mean(d)), e)
            print(f"  {g:12s}", "  ".join(f"{k} {v[k + t][0]:.2f} [{v[k + t][2]:.1f}]" for k in ARMS), "  ti - ct:", " ".join(f"{x:+.2f}" for x in d), f"  mean {np.mean(d):+.2f}+-{e:.2f}")
        if not t: five = {g: K[w][g][0] for g in SETS}
    a = verdict(A, five); json.dump(dict(answer=a, small=A, tables=K), open(ROOT / f"{tag}table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def smoke():
    """the measuring code on a few pictures, with old readers standing in for the new ones; prints no score"""
    global TAG
    TAG = "smoke62"; folders(dict(f18=None, ti_11="lfo_12", ti_12="lfo_11", ct_11="lfo_11", ct_12="lfo_12"))
    W = wild_job((0, 2)); R = [x for j in (("srd", 0, "as it is"), ("wear2", 0, "blur"), ("big", 0, ""), ("val", 0, "")) for x in page_job(j)]; assert all(set(r["read"]) == {f"{k}{t}" for t in ("", "_off") for k in ARMS} for r in R)
    assert all(r["read"]["f18"] == r["read"]["ct_11"] for r in W + R) and any(r["read"]["ti_11"] != r["read"]["ct_11"] for r in W + R) and any(r["read"]["f18|0"] != r["read"]["f18"] for r in W)
    for x, v in (("wild", W), ("pack", R)): json.dump(v, open(ROOT / f"smoke62{x}.json", "w", encoding="utf-8"))
    from contextlib import redirect_stdout; import io
    with redirect_stdout(io.StringIO()): show("smoke62")
    ok = dict.fromkeys(SETS, 0.)
    for a, y in ((([(3, .8), (2.5, .8)], ok), "BETTER"), (([(3, .8), (2, .8)], ok), "NOT BETTER"), (([(1.9, .2), (1.9, .2)], ok), "NOT BETTER"), (([(3, .8), (2.5, .8)], ok | dict(cord800=-.4)), "SPLIT")): assert verdict(*a) == y
    [f.unlink() for f in ROOT.glob("smoke62*.json")]; [shutil.rmtree(ROOT / f"models_x/{TAG}_{n}") for n in ARMS]; print("SMOKEDONE")


# ---------------------------------------------------------------- the queue
def steps():
    one = dict(OMP_NUM_THREADS="1"); t = lambda n: (n, ["research/readers/tiny.py", "train", n, choice()], {}, "DONE")
    return [("v62_check", ["research/readers/tiny.py", "check"], {}, "CHECKDONE"), t("ti_11"), t("ti_12"), ("v62_finish", ["research/readers/tiny.py", "finish"], {}, "FINISHDONE"), ("v62_read", ["research/readers/tiny.py", "read"], one, "READDONE"), ("v62_show", ["research/readers/tiny.py", "show"], {}, "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v62.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    assert done("v61_all", "V61DONE"), "v61 has not ended"; end = ROOT / "v62_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out(f"START choose {choice()}")
    for log, cmd, env, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V62FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "a" if cmd[1] == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V62FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V62DONE\n"); out(f"V62DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c)) for l, c, e, x in steps()]
    elif w == "train": train(sys.argv[2], sys.argv[3])
    else: dict(go=go, finish=finish, read=read, show=show, smoke=smoke, sample=sample, check=check)[w]()
