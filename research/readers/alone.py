"""H166, queue v70. What H165 left open once the published corrector was found to be spare: two readings judged with a piece that was spoiling them.
  python tools/run.py alone go        everything in order; done steps are skipped and a cut training goes on. Ends with v70_all.log = V70DONE or V70FAIL and the step
  python tools/run.py alone plan | check | packs acc|fast | read PAIR | show acc|fast | train | ms

A. THE ACCURATE MODE has two correctors of the same age (fix_a, fix_b) and nobody has read it without them. Nothing to train
   a16   the package (many-ocr-16)      j18, j18b   the jury of the readers of the 18 that waits for its owner (H149), and the same four with the other seeds in front
   arms  now = with fix_a and fix_b     no = the vote of the readers stays
   SPARE IN THE JURY   no - now, mean of the SIX sets, is 0.3 or more and 3 errors or more in EACH of j18 and j18b, and, mean of the two, no set under -0.3 in words nor under -0.5 in amounts
   a16 is shown beside: it decides nothing, since H149 already asks to change or retire it
B. THE BIG READER. H163 closed the long big reader (bg) as NOT BETTER with the old corrector behind it, one that never saw its features, and said that this could only hold it back. Here nobody stands behind
   small  cm_11, cm_12 (16 million lines and the commas)        fast mode, no corrector in any arm but now
   g      gx_b, today's       s   sh_11, 2 million lines more: CONTROL OF THE DATA       b11 b12   the long ones of v67       b13   A NEW SEED, 16 million lines, trained here with the recipe of v67
   now    the same small reader with gx_b AND the corrector: with cm_11 it is many-ocr-19
   BIG COUNTS    for b12 and for b13, mean of the two small readers, b - g over the SIX sets is 0.3 or more and 3 errors or more; it is positive with each small reader; mean of the two seeds, no set under -0.3
                 in words nor under -0.5 in amounts, Spain not under -0.5 in amounts nor -0.3 in words; and b - s is positive and 2 errors or more.   b11 does not vote: H165 already showed it with cm_11
   CANDIDATE     if it counts: cm_11 with bg_11 and no corrector, named now and not the best of the three. It is a candidate only if it also beats many-ocr-19 by 0.5 or more and 3 errors over the six
                 sets, with the same floors against it. Otherwise the candidate is still that of H165: many-ocr-19 without its corrector
SIX SETS   WildReceipt (423), CORD 800, SROIE 60, srd, wear2, and NEW: the last pictures of the third of the WildReceipt training list that nobody has used to compare correctors or big readers ([1::3], from 210 on)

Written on 2-1-2027 after reading H165 and before reading or training any of this. Validation only; the exam is not opened, nothing is published, the package is not changed.
ms        package, candidate and both juries with and without, in turns, one pinned core, nothing else running. Shown, decides nothing
Errors: paired bootstrap over pictures; they do not know about the luck of a training. Limits to say: this reopens a closed question, for the reason written in H163 before its result; the three long big readers share one
birth (v6_big) and the small ones another (v8_long); the five sets have been looked at many times; WildReceipt again, new pictures but not a new kind of picture. Without corrector there is NO diffusion left: the owner decides."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from stack import PY, ROOT, done

OUT = "results_v70"; SIX = ("wildreceipt", "cord800", "sroie60", "srd", "wear2", "new"); ACC = ("a16", "j18", "j18b"); SMALL = dict(c11="cm_11", c12="cm_12"); BIGS = dict(g="gx_b", s="sh_11", b11="bg_11", b12="bg_12", b13="bg_13")
MODE = lambda p: "accurate" if p in ACC else "fast"
ARMS = lambda p: ("now", "no") if p in ACC else ("now", *BIGS)


def train():
    import bigread; assert not (ROOT / "ckpt/bg_13.pt").exists() or (ROOT / "ckpt/bg_13.state.pt").exists(); bigread.train("bg_13")


# ---------------------------------------------------------------- the packs
def folder(p, k): return ROOT / f"models_x/v70_{p}_{k}"


def pack(p, k, files):
    d = folder(p, k); shutil.rmtree(d, ignore_errors=True); d.mkdir()
    for f, src in files.items(): os.link(src, d / f"{f}.onnx")


def packs(what):
    from many_ocr import Reader
    from comma import names, shot
    base = ROOT / "many_ocr/models"; net = lambda n: ROOT / f"onnx/{n}.onnx"; none = net("fx_no"); x = [shot(n) for n in names()[:3]]; text = lambda m, d=None: [Reader(m, **(dict(models=d) if d else {})).read(i).text for i in x]
    if what == "acc":
        from jury18 import ARMS as J
        from many_ocr.engine import JURY
        need = sorted({f for j in JURY for f in j[:3]} | {"lines"})
        for p in ACC:
            F = {f: base / f"{f}.onnx" for f in need} | ({} if p == "a16" else {f: net(f"{n}_q8") for f, n in J[p][1].items()}); pack(p, "now", F); pack(p, "no", F | dict(fix_a=none, fix_b=none))
        a = text("accurate"); assert a == text("accurate", folder("a16", "now")) and a != text("accurate", folder("a16", "no")); print("a16 now reads as the package")
    else:
        from bench_real import export
        from int8 import make
        export("bg_13", "big"); make("bg_13", True, "minmax", "q8"); assert abs(net("bg_13_q8").stat().st_size / (base / "big_c.onnx").stat().st_size - 1) < .02
        for p, s in SMALL.items():
            F = dict(lines=base / "lines.onnx", read_e=net(f"{s}_q8"), fix_a=none)
            for k, b in BIGS.items(): pack(p, k, F | dict(big_c=net(f"{b}_q8")))
            pack(p, "now", F | dict(big_c=net("gx_b_q8"), fix_a=net("pb_diff_s0")))
        assert text("fast") == text("fast", folder("c11", "now")) and text("fast", ROOT / "models_x/v69_11_no") == text("fast", folder("c11", "g")); print("c11 now reads as the package, c11 g as the arm no of v69")
    print("PACKDONE", what)


# ---------------------------------------------------------------- reading
def light(r): return [[l.text, l.row, [], []] for l in r.lines]
def team(p):
    from many_ocr import Reader
    return {k: Reader(MODE(p), models=folder(p, k)) for k in ARMS(p)}


def new(a):
    import cv2; cv2.setNumThreads(1)
    from realshake import files, picture
    p, lo, n = a; L = files("train")[1::3][210:]; R = team(p); out = []
    for i in range(lo, min(lo + n, len(L))): f, w = L[i]; im = picture(f); out.append(dict(i=i, words=w, read={k: light(r.read(im)) for k, r in R.items()}))
    return out


def job(what, a):
    import comma as C
    p, a = a[0], a[1:]; C.readers = lambda K: team(p); C.keep = light; return getattr(C, what)((ARMS(p), *a))


def es_job(a): return job("es_job", a)
def wild_job(a): return job("wild_job", a)
def page_job(a): return job("page_job", a)


def read(p):
    import comma as C
    from blend import KINDS
    from realshake import files
    F = C.names(); n = len(files("train")[1::3][210:]); Q = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as w:
        f = [x for v in w.imap(new, [(p, i, 7) for i in range(0, n, 7)]) for x in v]; C.dump(f"{OUT}_{p}_new.json", f); print("new", len(f), flush=True)
        o = {}; [o.update(r) for r in w.imap(es_job, [(p, F[i::16]) for i in range(16)])]; C.dump(f"{OUT}_{p}_es.json", o)
        W = [x for v in w.imap(wild_job, [(p, i, 9) for i in range(0, 423, 9)]) for x in v]; C.dump(f"{OUT}_{p}_wild.json", W); R = [x for v in w.imap(page_job, [(p, *j) for j in Q]) for x in v]; C.dump(f"{OUT}_{p}_pack.json", R)
    assert len(f) == n and len(o) == 68 and len(W) == 423; print("READDONE", p, len(R))


def ms(turns=5):
    import cv2
    from many_ocr import Reader
    from realshake import files, picture
    from vlm import load, pin, quiet
    K = dict(now=("fast", "c11", "now"), alone=("fast", "c11", "g"), candidate=("fast", "c11", "b11"), a16=("accurate", "a16", "now"), j18=("accurate", "j18", "now"), j18_no=("accurate", "j18", "no"))
    cv2.setNumThreads(1); R = {k: Reader(m, models=folder(p, a)) for k, (m, p, a) in K.items()}; quiet(); pin(); T = {k: [] for k in R}; P = [picture(f) for f, _ in files("train")[1::3][210:][::9]]; [r.read(P[0]) for r in R.values()]
    for t in range(turns):
        for im in P:
            for k in (list(R) if t % 2 else list(R)[::-1]): a = time.perf_counter(); R[k].read(im); T[k].append(1000 * (time.perf_counter() - a))
    m = {k: np.array(v).reshape(turns, -1).min(0) for k, v in T.items()}; print("load after %.2f" % load(), "pictures", len(P))
    [print(f"  {k:10s} median {np.median(T[k]):.0f} mean {np.mean(T[k]):.0f} ms, times now {m[k].sum() / m['now'].sum():.2f}") for k in T]; print("MSDONE")


# ---------------------------------------------------------------- the comparison
over = lambda v, least, k: v[0] >= least and v[0] > 0 and v[0] >= k * v[1]
def spare(pairs, words, amounts): return all(over(v, .3, 3) for v in pairs) and min(words) >= -.3 and min(amounts) >= -.5
def counts(seeds, each, words, amounts, spain, control): return all(over(v, .3, 3) for v in seeds) and min(each) > 0 and min(words) >= -.3 and min(amounts) >= -.5 and spain[0] >= -.5 and spain[1] >= -.3 and over(control, 0, 2)
def chosen(v, words, amounts, spain): return over(v, .5, 3) and min(words) >= -.3 and min(amounts) >= -.5 and spain[0] >= -.5 and spain[1] >= -.3


class Table:
    """the readings of some pairs; less = (X - Y) set by set, mean of arms and pairs"""
    def __init__(s, P):
        import comma as C, realshake as S
        make = lambda r, a: (r[a], [l[0] for l in r[a]]); s.P, s.V, s.E = P, {}, {}
        for p in P:
            A = ARMS(p); s.V[p] = C.five(f"{OUT}_{p}", make, A); R = C.J(f"{OUT}_{p}_new.json"); b = np.random.default_rng(9).integers(0, len(R), (4000, len(R))); s.V[p]["new"] = {}
            for a in A: v = S.score(R, lambda r: C.rowed(r["read"][a], [l[0] for l in r["read"][a]])); s.V[p]["new"][a] = (float(S.found(v)), S.found(v, b), float("nan"), np.zeros(4000))
            s.E[p] = C.spain({f: {a: make(r, a)[1] for a in A} for f, r in C.J(f"{OUT}_{p}_es.json").items()}, A)
            print(f"{p}: words, and amounts where there are"); [print(f"  {g:12s}", "  ".join(f"{a} {s.V[p][g][a][j]:.2f}" for a in A)) for j, G in ((0, SIX), (2, SIX[1:5])) for g in G]

    def less(s, A, B, P=None, j=0):
        f = lambda X, g, j: np.mean([s.V[p][g][k][j] for p in P or s.P for k in X], 0); return {g: (float(f(A, g, j) - f(B, g, j)), f(A, g, j + 1) - f(B, g, j + 1)) for g in (SIX[1:5] if j else SIX)}

    def mean(s, *a): D = s.less(*a); return float(np.mean([d for d, _ in D.values()])), float(np.mean([e for _, e in D.values()], 0).std())
    def spain(s, A, B, P=None): return [float(np.mean([np.mean([s.E[p][k][w] for k in A]) - np.mean([s.E[p][k][w] for k in B]) for p in P or s.P])) for w in ("money", "words")]
    def words(s, *a): return [d for d, _ in s.less(*a).values()]
    def amounts(s, A, B, P=None): return [d for d, _ in s.less(A, B, P, 2).values()]

    def line(s, t, A, B, P=None):
        m = s.mean(A, B, P); e = s.spain(A, B, P); print(f"  {t:22s} {m[0]:+.2f}+-{m[1]:.2f} | " + "  ".join(f"{g} {d:+.2f}+-{x.std():.2f}" for g, (d, x) in s.less(A, B, P).items()) + " | amounts " + "  ".join(f"{g} {d:+.2f}" for g, d in zip(SIX[1:5], s.amounts(A, B, P))) + f" | Spain amounts {e[0]:+.2f} words {e[1]:+.2f}"); return m


def show(what):
    import comma as C
    T = Table(ACC if what == "acc" else tuple(SMALL)); print("AVERAGE OF THE SIX SETS")
    if what == "acc":
        r = {p: T.line(f"{p}: no - now", ["no"], ["now"], [p]) for p in ACC}; J = ["j18", "j18b"]; T.line("both j18: no - now", ["no"], ["now"], J); w, m = T.words(["no"], ["now"], J), T.amounts(["no"], ["now"], J)
        a = "SPARE IN THE JURY" if spare([r[p] for p in J], w, m) else "NOT SPARE IN THE JURY"; o = dict(answer=a, pairs=r, words=w, amounts=m)
    else:
        L = ["b12", "b13"]; [T.line(f"{k} - g, {p}", [k], ["g"], [p]) for p in SMALL for k in ("s", "b11", *L)]; seeds = [T.line(f"{k} - g", [k], ["g"]) for k in L]; T.line("b12 b13 - g", L, ["g"]); control = T.line("b12 b13 - s", L, ["s"])
        each = [T.mean([k], ["g"], [p])[0] for p in SMALL for k in L]; big = counts(seeds, each, T.words(L, ["g"]), T.amounts(L, ["g"]), T.spain(L, ["g"]), control)
        T.line("g - now, c11", ["g"], ["now"], ["c11"]); v = T.line("CANDIDATE b11 - now, c11", ["b11"], ["now"], ["c11"]); c = (["b11"], ["now"], ["c11"]); good = chosen(v, T.words(*c), T.amounts(*c), T.spain(*c)); [T.line(f"{k} - now, {p}", [k], ["now"], [p]) for p in SMALL for k in ("b11", *L)]
        a = ("BIG COUNTS" if big else "BIG DOES NOT COUNT") + " | CANDIDATE " + ("cm_11 + bg_11 without corrector" if big and good else "many-ocr-19 without its corrector, as in H165"); o = dict(answer=a, seeds=seeds, each=each, control=control, candidate=v)
    for p in T.P: print(f"THE 68 SPANISH RECEIPTS, {p}, against now"); C.table(T.E[p], ARMS(p), "now")
    json.dump(o, open(ROOT / f"{OUT}table_{what}.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def check():
    assert spare([(.3, .09), (.4, .1)], [-.3], [-.5]) and not spare([(.3, .11), (.4, .1)], [0], [0]) and not spare([(.4, .1)] * 2, [-.31], [0]) and not spare([(.4, .1)] * 2, [0], [-.51])
    ok = [[(.3, .09), (.4, .1)], [.1], [-.3], [-.5], (-.5, -.3), (.2, .1)]; assert counts(*ok)
    for i, v in ((0, [(.29, .01), (.4, .1)]), (0, [(.3, .11), (.4, .1)]), (1, [.1, -.1]), (2, [-.31]), (3, [-.51]), (4, (-.6, 0)), (4, (0, -.31)), (5, (.19, .1)), (5, (0., 0.))): assert not counts(*[v if j == i else q for j, q in enumerate(ok)]), (i, v)
    assert chosen((.5, .1), [0], [0], (0, 0)) and not chosen((.49, .1), [0], [0], (0, 0)) and not chosen((.5, .2), [0], [0], (0, 0)) and not chosen((.5, .1), [0], [-.6], (0, 0))
    from jury18 import ARMS as J
    need = {f"{n}_q8" for p in ACC[1:] for n in J[p][1].values()} | {f"{n}_q8" for n in (*SMALL.values(), *(b for b in BIGS.values() if b != "bg_13"))} | {"fx_no", "pb_diff_s0"}; gone = [n for n in need if not (ROOT / f"onnx/{n}.onnx").exists()]; assert not gone, gone
    base = ROOT / "many_ocr/models"; assert all((base / f"{a}.onnx").read_bytes() == (ROOT / f"onnx/{b}.onnx").read_bytes() for a, b in (("read_e", "cm_11_q8"), ("big_c", "gx_b_q8"), ("fix_a", "pb_diff_s0")))
    from realshake import files
    L = files("train"); n = len(L); print("new pictures", len(L[1::3][210:]), "of", n); assert len(L[1::3]) > 400; print("CHECKDONE")


def steps(): return [("v70_check", "check", "CHECKDONE"), ("v70_packs_acc", "packs acc", "PACKDONE"), *((f"v70_read_{p}", f"read {p}", "READDONE") for p in ACC), ("v70_show_acc", "show acc", "SHOWDONE"), ("bg_13", "train", "DONE"),
                     ("v70_packs_fast", "packs fast", "PACKDONE"), *((f"v70_read_{p}", f"read {p}", "READDONE") for p in SMALL), ("v70_show_fast", "show fast", "SHOWDONE"), ("v70_ms", "ms", "MSDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v70.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v70_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 15: end.write_text(f"V70FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | dict(PYTHONIOENCODING="utf-8") | (dict(OMP_NUM_THREADS="1") if cmd[:4] == "read" else {})
        with open(ROOT / f"{log}.log", "a" if cmd == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + ["research/readers/alone.py", *cmd.split()], cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V70FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V70DONE\n"); out(f"V70DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, c) for l, c, x in steps()]
    elif w in ("packs", "read", "show"): dict(packs=packs, read=read, show=show)[w](sys.argv[2])
    else: dict(go=go, check=check, train=train, ms=ms)[w]()
