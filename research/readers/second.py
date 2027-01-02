"""H167, queue v71. The big reader has never practised its real job.
  python tools/run.py second go        everything in order; done steps are skipped and a cut training goes on. Ends with v71_all.log = V71DONE or V71FAIL and the step
  python tools/run.py second plan | check | fit | train NAME | packs | read PAIR | show

WHY     in many-ocr the big reader only sees the lines the small one doubts, and sees them 25 % wider and with the contrast stretched (engine.py, wider). It has always studied every line alike, at its natural width
        (v6_big, gx_b, bg_*). Since H166 nobody stands behind it, so what it gains is kept. Cascades whose second model is tuned on what the first one hands over are known in other fields
        (Gatekeeper, NeurIPS 2025: https://papers.neurips.cc/paper_files/paper/2025/file/1c23f6ce43a7db43dfe31f26ceabfbfe-Paper-Conference.pdf); here the first model deals the lines live, after wear and crop
ARMS    two by two, from bg_11 and from bg_12 (seeds 21 and 22), 4 million lines studied, rate 2.5e-4, the sources of v67. Same network, same gate: the same milliseconds
  jc    goes on as it was. THE CONTROL OF THE TIME
  jd    DOUBTED LINES: twice as many lines are worn and shown to cm_11; those under the gate of the package (certainty < -.06) go first, up to three quarters of the batch, and lines it is sure of fill the rest
  jw    THE VIEW IT GETS: every line 25 % wider and stretched, as the package does
  jb    both
  p11 p12   the parents, for reference
Six sets and two small readers (cm_11, cm_12), as in H166, no corrector.

Written on 2-1-2027 after reading H166 and before training or reading any of this. Validation only; the exam is not opened, nothing is published, the package is not changed.
EFFECT COUNTS   D = mean(jd, jb) - mean(jc, jw);  W = mean(jw, jb) - mean(jc, jd).  Mean of the six sets 0.2 or more and 3 errors or more; positive in each of the four pairs parent x small reader; no set under -0.3 in
                words nor -0.5 in amounts; Spain not under -0.5 in amounts nor -0.3 in words
CANDIDATE       jb_11 if both count, jd_11 or jw_11 if only one does; and that arm, mean of its two seeds, must also beat the parents by 0.2 or more and 3 errors. Otherwise bg_11 stays, and the matter is closed
Errors: paired bootstrap over pictures; they do not know about the luck of a training. Limits to say: the gate is that of cm_11, and cm_12 tells whether it serves another one; the doubted lines are also where wrong labels hide, and the choice changes the mix of sources (seen in fit: 62 % of the CORU lines are doubted, 12 % of the drawn receipts; half a batch instead of a quarter);
one birth (v6_big); the sets have been looked at many times, 845 of the pictures are WildReceipt; two effects are tested, not one."""
import argparse, json, shutil, subprocess, sys, time, os

import numpy as np

import alone as A
from stack import PY, ROOT, done

KINDS = ("jc", "jd", "jw", "jb"); NEW = tuple(f"{k}_{s}" for s in (11, 12) for k in KINDS); PAR = ("p11", "p12"); SMALL = A.SMALL
NETS = dict(p11="bg_11", p12="bg_12") | {n: n for n in NEW}
# the reading and the tables are those of H166; the workers import this file first, so they see the same names
A.OUT = "results_v71"; A.ARMS = lambda p: (*PAR, *NEW); A.folder = lambda p, k: ROOT / f"models_x/v71_{p}_{k}"


def args(n, views="4e6"):
    import comma_train as C
    return argparse.Namespace(what="train", name=n, src=f"{C.SRC},cma", blindsrc="coru", views=views, init=f"bg_{n[-2:]}.pt", arch="big", bs=256, lr=2.5e-4, prune=.5, seed=10 + int(n[-2:]), twin=0., choose="blind",
                              job={"c": "", "d": "d", "w": "w", "b": "dw"}[n[1]], first="cm_11.pt")


def train(n):
    import long
    long.main(args(n))


def fit():
    """the widest batch of the heaviest arm fits in the card; and how many lines the small reader doubts"""
    import torch
    import long
    from nearby import around
    from train import augment
    a = args("jb_11"); S = long.Store(a.src, {"coru"}); J = long.Job(a); B = S.B[S.at]; rng = np.random.default_rng(5); net = long.Reader(**long.READERS["big"], ncls=J.ncls).cuda(); sc = torch.amp.GradScaler(); tot = np.zeros(2)
    u, c = np.unique(B, return_counts=True); print("widths", dict(zip(u.tolist(), c.tolist())), flush=True)
    for b in u[::-1]:
        if c[u == b][0] < 1024: print("few", b); continue
        i = S.at[rng.choice(np.flatnonzero(B == b), 512, False)]; x = augment(around(S.batch(int(b), i).cuda(), True)); d = J.doubt(x); k = J.pick(x); y = J.view(x[k])
        with torch.autocast("cuda", torch.float16): l = net(y)[1].float().square().mean()
        sc.scale(l).backward(); net.zero_grad(); tot += [float(d.float().sum()), 512]; print(f"width {b} -> {y.shape[3]} doubted {d.float().mean():.2f} in the batch {d[k].float().mean():.2f} card {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True)
    for q in a.src.split(","):
        s = a.src.split(",").index(q); i = rng.choice(np.flatnonzero((S.src == s)), 6000, False); d = []
        for b in np.unique(S.B[i]): d.append(J.doubt(augment(around(S.batch(int(b), i[S.B[i] == b]).cuda(), True))))
        print(f"  {q:16s} doubted {torch.cat(d).float().mean():.2f}", flush=True)
    print("FITDONE")


def packs():
    from bench_real import export
    from int8 import make
    base = ROOT / "many_ocr/models"; net = lambda n: ROOT / f"onnx/{n}.onnx"
    for n in NEW: export(n, "big"); make(n, True, "minmax", "q8"); assert abs(net(f"{n}_q8").stat().st_size / (base / "big_c.onnx").stat().st_size - 1) < .02
    for p, s in SMALL.items():
        for k, b in NETS.items(): A.pack(p, k, dict(lines=base / "lines.onnx", read_e=net(f"{s}_q8"), fix_a=net("fx_no"), big_c=net(f"{b}_q8")))
    assert all((A.folder("c11", "p11") / f"{f}.onnx").read_bytes() == (ROOT / f"models_x/v70_c11_b11/{f}.onnx").read_bytes() for f in ("lines", "read_e", "fix_a", "big_c")); print("PACKDONE")


# ---------------------------------------------------------------- the comparison
def counts(v, each, words, amounts, spain): return A.over(v, .2, 3) and min(each) > 0 and min(words) >= -.3 and min(amounts) >= -.5 and spain[0] >= -.5 and spain[1] >= -.3


def show():
    import comma as C
    T = A.Table(tuple(SMALL)); arm = lambda ks, ss=(11, 12): [f"{k}_{s}" for s in ss for k in ks]; print("AVERAGE OF THE SIX SETS"); E, got = {}, {}
    for t, X, Y in (("D", ("jd", "jb"), ("jc", "jw")), ("W", ("jw", "jb"), ("jc", "jd"))):
        v = T.line(t, arm(X), arm(Y)); each = [T.line(f"  {t} from {s}, {p}", arm(X, (s,)), arm(Y, (s,)), [p])[0] for s in (11, 12) for p in SMALL]; z = (arm(X), arm(Y)); E[t] = v; got[t] = counts(v, each, T.words(*z), T.amounts(*z), T.spain(*z))
    P = list(PAR); R = {k: T.line(f"{k} - parents", arm((k,)), P) for k in KINDS}; [T.line(f"{k} - jc", arm((k,)), arm(("jc",))) for k in KINDS[1:]]; [T.line(f"{n} - p{n[-2:]}", [n], [f"p{n[-2:]}"]) for n in NEW]
    k = {(True, True): "jb", (True, False): "jd", (False, True): "jw"}.get((got["D"], got["W"])); ok = bool(k) and A.over(R[k], .2, 3)
    a = " | ".join(f"{t} {'COUNTS' if got[t] else 'DOES NOT COUNT'}" for t in "DW") + " | " + (f"CANDIDATE cm_11 + {k}_11" if ok else "bg_11 STAYS")
    for p in T.P: print(f"THE 68 SPANISH RECEIPTS, {p}, against p11"); C.table(T.E[p], A.ARMS(p), "p11")
    json.dump(dict(answer=a, effects=E, parents=R), open(ROOT / "results_v71table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def check():
    ok = [(.3, .09), [.1, .2, .1, .1], [-.3], [-.5], (-.5, -.3)]; assert counts(*ok)
    for i, v in ((0, (.19, .01)), (0, (.3, .11)), (1, [.1, -.01]), (2, [-.31]), (3, [-.51]), (4, (-.51, 0)), (4, (0, -.31))): assert not counts(*[v if i == j else q for j, q in enumerate(ok)]), (i, v)
    assert all((ROOT / f"ckpt/{n}.pt").exists() for n in ("bg_11", "bg_12", "cm_11")); used = [n for n in NEW if (ROOT / f"onnx/{n}.onnx").exists() or ((ROOT / f"ckpt/{n}.pt").exists() and not (ROOT / f"{n}.log").exists())]; assert not used, used
    import torch, long                                                                  # the live gate says the same as the package, and so does the view
    from many_ocr.engine import SURE, soft, wider
    J = long.Job(args("jb_11")); z = np.load(long.D / "real_train32f.npz"); z = {k: z[k] for k in "XW"}; n = same = 0; far = 0.
    for i in range(0, 4000, 20):
        w = int(z["W"][i]); w = (min(w, 480) + 23) // 8 * 8; x = z["X"][i:i + 1, :, :w].astype(np.float32)[:, None] / 127.5 - 1; g = torch.from_numpy(x).cuda()
        with torch.no_grad(): l = J.net(g)[1][0].float().cpu().numpy()
        a = soft(l)[1][2]; b = float(J.sure(g)[0]); far = max(far, abs(a - b)); n += 1; same += (a < SURE) == (b < SURE); v = J.view(g).cpu().numpy(); y = wider(x); assert v.shape == y.shape and np.abs(v - y).mean() < .02, (v.shape, y.shape, np.abs(v - y).mean())
    print("gate the same in", same, "of", n, "largest gap %.4f" % far); assert same >= .99 * n; print("CHECKDONE")


def steps(): return [("v71_check", "check", "CHECKDONE"), ("v71_fit", "fit", "FITDONE"), *((n, f"train {n}", "DONE") for n in NEW), ("v71_packs", "packs", "PACKDONE"), *((f"v71_read_{p}", f"read {p}", "READDONE") for p in SMALL), ("v71_show", "show", "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v71.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v71_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 15: end.write_text(f"V71FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | dict(PYTHONIOENCODING="utf-8") | (dict(OMP_NUM_THREADS="1") if cmd[:4] == "read" else {})
        with open(ROOT / f"{log}.log", "a" if cmd[:5] == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + ["research/readers/second.py", *cmd.split()], cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V71FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V71DONE\n"); out(f"V71DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, c) for l, c, x in steps()]
    elif w == "train": train(sys.argv[2])
    elif w == "read": A.read(sys.argv[2])
    else: dict(go=go, check=check, fit=fit, packs=packs, show=show)[w]()
