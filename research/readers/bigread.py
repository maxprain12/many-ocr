"""H163, queue v67. The second opinion of many-ocr has been left behind: does the fast mode read better if its big reader studies as long as the small one did?
  python tools/run.py bigread go        everything in order; done steps are skipped and a cut training goes on. Ends with v67_all.log = V67DONE or V67FAIL and the step
  python tools/run.py bigread plan | train NAME | finish | read | show

WHY     when the small reader doubts a line, the big one reads it too. The small one of the 19 studied 16 million lines and then 2 million for the commas; the big one (gx_b, 24-12) made ONE pass, with the SROIE labels
        still cut at the first comma (H146) and before the drawn commas (H158). Long training is the only thing that has clearly helped the small one (H133, H139). It was on the list since then and never done.
ARMS    only big_c.onnx of the package changes: same shape, so the same milliseconds; the small reader, the corrector and the detector are those of the 19
  now     many-ocr-19 as published (big reader gx_b)
  sh_11   gx_b goes on for 2 million lines of today's sources, rate 2.5e-4: the recipe of the commas. CONTROL OF THE DATA: what the corrected labels and the commas give without the long training
  bg_11 bg_12    from v6_big, 16 million lines of the same sources, rate 1e-3, seeds 11 and 12: the recipe of the 18

Written on 1-1-2027 before training any of it. Validation only; the exam is not opened, nothing is published, the package is not changed.
BETTER    with EACH seed, bg - now averaged over the five sets (words) is 0.3 or more and 3 errors or more; and, mean of the two seeds, no set under -0.3, and in the 68 Spanish receipts amounts
          not under -0.5 and words not under -0.3
IT IS THE DATA    not BETTER, or bg - sh under 2 errors on that average, and sh - now passes the same bar with its only seed: then the cheap one is the candidate, and it needs a second seed
NOT BETTER        otherwise: the big reader stays, and the matter is closed
Errors: paired bootstrap over pictures; they do not know about the luck of a training. Shown, deciding nothing: amounts, and bg - sh set by set.
Limits to say: one birth (v6_big), two seeds; the corrector grew with the features of older readers and is not trained again, which can only hold the new ones back; the sets have been looked at many times.

Mended on 2-1-2027, before any picture was read: finish() made the whole numbers with the recipe of the SMALL reader (narrow lines, matrix products too); the size check stopped it. Now it is the one gx_b had
(wide lines, tag q8): repeated on gx_b it gives the published file byte for byte. Nothing else changed, neither the arms nor the criterion."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from stack import PY, ROOT, done

NEW = ("sh_11", "bg_11", "bg_12"); ARMS = ("now", *NEW); OUT = "results_v67"


def train(n):
    import argparse, long
    import comma_train as C
    s = n[:2] == "sh"; long.main(argparse.Namespace(what="train", name=n, src=f"{C.SRC},cma", blindsrc="coru", views="2e6" if s else "16e6", init="gx_b.pt" if s else "v6_big.pt", arch="big", bs=256, lr=2.5e-4 if s else 1e-3, prune=.5, seed=int(n[-2:]), twin=0., choose="blind"))


def finish():
    from bench_real import export
    from int8 import make
    base = ROOT / "many_ocr/models"; assert (base / "read_e.onnx").read_bytes() == (ROOT / "onnx/cm_11_q8.onnx").read_bytes()
    for n in NEW: export(n, "big"); make(n, True, "minmax", "q8"); d = ROOT / f"models_x/v67_{n}"; shutil.copytree(base, d, dirs_exist_ok=True); shutil.copyfile(ROOT / f"onnx/{n}_q8.onnx", d / "big_c.onnx"); assert abs((d / "big_c.onnx").stat().st_size / (base / "big_c.onnx").stat().st_size - 1) < .02
    print("FINISHDONE")


def same_shape(what, a):
    import comma as C
    from many_ocr import Reader
    C.readers = lambda K: {k: Reader("fast", **({} if k == "now" else dict(models=ROOT / f"models_x/v67_{k}"))) for k in K}; C.keep = lambda p: [[l.text, l.row, [], []] for l in p.lines]; return getattr(C, what)(a)


def es_job(a): return same_shape("es_job", a)
def wild_job(a): return same_shape("wild_job", a)
def page_job(a): return same_shape("page_job", a)


def read():
    import comma as C
    from blend import KINDS
    F = C.names(); Q = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as p:
        o = {}; [o.update(r) for r in p.imap(es_job, [(ARMS, F[i::16]) for i in range(16)])]; C.dump(f"{OUT}_es.json", o)
        W = [x for v in p.imap(wild_job, [(ARMS, i, 9) for i in range(0, 423, 9)]) for x in v]; C.dump(f"{OUT}_wild.json", W); R = [x for v in p.imap(page_job, [(ARMS, *j) for j in Q]) for x in v]; C.dump(f"{OUT}_pack.json", R)
    assert len(o) == 68 and len(W) == 423; print("READDONE", len(R))


def verdict(bg, sh, gap, sets, spain):
    """bg = (difference, error) of each seed on the average of the sets; sh = the same of the control; gap = bg - sh; sets = bg - now by set, mean of the seeds; spain = (amounts, words) of the 68"""
    bar = lambda v: v[0] >= .3 and v[0] >= 3 * v[1]
    if all(map(bar, bg)) and min(sets) >= -.3 and spain[0] >= -.5 and spain[1] >= -.3 and gap[0] >= 2 * gap[1]: return "BETTER"
    return "IT IS THE DATA" if bar(sh) else "NOT BETTER"


def show():
    import comma as C
    make = lambda r, a: (r[a], [l[0] for l in r[a]]); V = C.five(OUT, make, ARMS); E = C.spain({f: {a: make(r, a)[1] for a in ARMS} for f, r in C.J(f"{OUT}_es.json").items()}, ARMS); G = C.SETS
    print("THE FIVE SETS, words [amounts]"); [print(f"  {g:12s}", "  ".join(f"{a} {V[g][a][0]:.2f} [{V[g][a][2]:.1f}]" for a in ARMS)) for g in G]
    less = lambda A, b, g: (float(np.mean([V[g][a][0] for a in A]) - V[g][b][0]), np.mean([V[g][a][1] for a in A], 0) - V[g][b][1])
    def line(t, A, b):
        d = [less(A, b, g) for g in G]; m = (float(np.mean([x for x, _ in d])), float(np.mean([e for _, e in d], 0).std())); print(f"  {t:10s} average {m[0]:+.2f}+-{m[1]:.2f} | ", "  ".join(f"{g} {x:+.2f}+-{e.std():.2f}" for g, (x, e) in zip(G, d))); return m, [x for x, _ in d]
    o = [line(f"{a} - now", [a], "now")[0] for a in NEW]; bg = NEW[1:]; gap = line("bg - sh", bg, "sh_11")[0]; sets = line("bg - now", bg, "now")[1]; print("THE 68 SPANISH RECEIPTS, against now"); C.table(E, ARMS, "now")
    sp = [float(np.mean([E[a][k] for a in bg]) - E["now"][k]) for k in ("money", "words")]; a = verdict(o[1:], o[0], gap, sets, sp); json.dump(dict(answer=a, arms=dict(zip(NEW, o)), gap=gap, sets=dict(zip(G, sets)), spain=sp), open(ROOT / f"{OUT}table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def check():
    """the verdict obeys, and the big reader of the package is the one this file says"""
    ok = ([(.5, .1), (.4, .1)], (.1, .1), (.3, .1), [0.] * 5, (0., 0.)); put = lambda i, v: [v if i == j else q for j, q in enumerate(ok)]
    for i, v, y in ((0, ok[0], "BETTER"), (0, [(.5, .1), (.2, .05)], "NOT BETTER"), (0, [(.5, .1), (.5, .2)], "NOT BETTER"), (2, (.1, .1), "NOT BETTER"), (3, [0, 0, 0, 0, -.4], "NOT BETTER"), (4, (-.6, 0), "NOT BETTER"), (1, (.5, .1), "BETTER")): assert verdict(*put(i, v)) == y, (i, v)
    w = list(ok); w[1], w[2] = (.5, .1), (.1, .1); assert verdict(*w) == "IT IS THE DATA"
    b = (ROOT / "many_ocr/models/big_c.onnx").read_bytes(); print("big_c is", [f.name for f in (ROOT / "onnx").glob("*.onnx") if f.stat().st_size == len(b) and f.read_bytes() == b]); print("CHECKDONE")


def steps(): return [("v67_check", "check", "CHECKDONE"), *((n, f"train {n}", "DONE") for n in NEW), ("v67_finish", "finish", "FINISHDONE"), ("v67_read", "read", "READDONE"), ("v67_show", "show", "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v67.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v67_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, word in steps():
        if cmd[:5] == "train" and (ROOT / f"{log}.log").exists(): assert '"arch": "big"' in (ROOT / f"{log}.log").read_text(encoding="utf-8"), f"{log} is the name of another reader"
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V67FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | dict(PYTHONIOENCODING="utf-8") | (dict(OMP_NUM_THREADS="1") if cmd == "read" else {})
        with open(ROOT / f"{log}.log", "a" if cmd[:5] == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + ["research/readers/bigread.py", *cmd.split()], cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V67FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V67DONE\n"); out(f"V67DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, c) for l, c, x in steps()]
    elif w == "train": train(sys.argv[2])
    else: dict(go=go, finish=finish, read=read, show=show, check=check)[w]()
