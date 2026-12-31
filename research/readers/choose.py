"""H155, queue v61. Does it help a reader to study the lines it finds hard, or is dropping half of the lines blindly just as good?
  python tools/run.py choose go        everything in order; done steps are skipped and a cut training goes on from its last copy. Ends with v61_all.log = V61DONE or V61FAIL and the step
  python tools/run.py choose plan      the steps and which are done
  python tools/run.py choose smoke     the measuring code on a few pictures, with old readers standing in for the new ones; prints no score
  python tools/run.py choose show      the comparison (only once everything is read)

WHY  From its second pass on, long.py drops half of the easy lines and counts the other half twice. Easy meant "under the mean loss", but the lines left over from a batch keep a loss of 1e9, so the
mean was enormous and EVERY line was easy: half of them dropped blindly, until the pass in which nothing was left over. That pass hangs on the seed (prunejump.py): 25 for the reader of the 18, 7 for lfo_12.
ARMS, both the recipe of lfo (reader of many-ocr-18), 16 million lines studied, seeds 11 and 12, order sl bl bl sl:
  sl   --choose seen    the mean of the lines already studied: the rule works from the second pass
  bl   --choose blind   half of all the lines dropped blindly, always                             CONTROL
  f18  the reader of the 18 (blind for 24 passes, then the rule), shown as a reference, decides nothing
Same sources as lfo_11, nothing new downloaded. --choose late is the old behaviour, untouched, so that the old readers can be made again.

Written before training anything (the bar was in PLAN.md on 31-12 before v60 ended). Validation only; the exam is not opened, nothing is published, the package is not changed.
Whole fast mode of the package, only the small reader changed; five sets as in v58.
BETTER    sl - bl >= 3 errors on WildReceipt with EACH of the two seeds, and mean of the two seeds not under -0.3 on CORD 800, SROIE, srd and wear2
otherwise NOT BETTER: the repaired rule stays in long.py because it does what it says, and the matter is closed.
Errors: paired bootstrap over pictures (receipts in wear2); they do not know about the luck of a training. Shown, not deciding: amounts, and the same without turning pictures (H153).
Limit to say: one birth (v8_long), two seeds of the last training."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from jury18 import F1 as SRC
from stack import PY, ROOT, done

NEW = ("sl_11", "bl_11", "bl_12", "sl_12"); ARMS = ("f18", *NEW); SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); OUT = "results_v61"; TAG = "v61"
STAND = dict(sl_11="lfo_12", bl_11="lfo_11", bl_12="lfo_12", sl_12="lfo_11")                    # smoke only


def folders(stand={}):
    for n in ARMS:
        p = ROOT / f"models_x/{TAG}_{n}"; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True); assert (p / "read_e.onnx").exists()
        if n != "f18": shutil.copyfile(ROOT / f"onnx/{stand.get(n, n)}_q8.onnx", p / "read_e.onnx")


def finish():
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    for n in NEW: export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(O / f"{n}_q8m.onnx", O / f"{n}_q8.onnx")
    folders(); print("FINISHDONE")


def readers():
    from many_ocr import Reader
    R = {k: (Reader("fast", models=f"models_x/{TAG}_{k}"), 2.) for k in ARMS}; return R | {f"{k}_off": (Reader("fast", models=f"models_x/{TAG}_{k}", turn=False), 2.) for k in ARMS}


def wild_job(a):
    import cv2; cv2.setNumThreads(1)
    from enlarge import all_read, looker, rows
    from realshake import files, picture
    lo, n = a; L = files("train")[::3]; R = readers(); Z = {2.: looker(2.)}; out = []
    for i in range(lo, min(lo + n, len(L), 423)): f, w = L[i]; P, t = all_read(R, Z, picture(f)); out.append(dict(i=i, words=w, turned=t, read={k: rows(p) for k, p in P.items()}))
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


def verdict(one, five):
    """one: (difference, error) on WildReceipt of each seed; five: {set: mean difference}"""
    return "BETTER" if all(d >= 3 * e and d > 0 for d, e in one) and all(five[g] >= -.3 for g in SETS[1:]) else "NOT BETTER"


def show(tag=OUT):
    import jury18
    N = [f"{k}{t}" for t in ("", "_off") for k in ARMS]; jury18.ARMS = dict.fromkeys(N); V = jury18.values(tag); K = {}
    for t, w in (("", "AS IT IS, this decides"), ("_off", "never turned, shown")):
        print(w); D = {}
        for g in SETS:
            v = V[g]; d = [(v[f"sl_{s}{t}"][0] - v[f"bl_{s}{t}"][0], float((v[f"sl_{s}{t}"][1] - v[f"bl_{s}{t}"][1]).std())) for s in (11, 12)]; e = float(np.mean([v[f"sl_{s}{t}"][1] - v[f"bl_{s}{t}"][1] for s in (11, 12)], 0).std()); D[g] = (d, float(np.mean([x for x, _ in d])), e)
            print(f"  {g:12s}", "  ".join(f"{k} {v[k + t][0]:.2f} [{v[k + t][2]:.1f}]" for k in ARMS), "  sl - bl:", "  ".join(f"seed {s} {x:+.2f}+-{y:.2f}" for s, (x, y) in zip((11, 12), d)), f"  mean {D[g][1]:+.2f}+-{e:.2f}")
        K[w] = D
        if not t: a = verdict(D["wildreceipt"][0], {g: D[g][1] for g in SETS})
    json.dump(dict(answer=a, tables=K), open(ROOT / f"{tag}table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def smoke():
    global TAG
    folders(STAND); W = wild_job((0, 2)); R = [x for j in (("srd", 0, "as it is"), ("wear2", 0, "blur"), ("big", 0, ""), ("val", 0, "")) for x in page_job(j)]; N = {f"{k}{t}" for t in ("", "_off") for k in ARMS}; assert all(set(r["read"]) == N for r in W + R)
    assert all(r["read"]["f18"] == r["read"]["bl_11"] for r in W + R) and any(r["read"]["sl_11"] != r["read"]["bl_11"] for r in W + R), "a stand-in must read like the reader it is"
    for x, v in (("wild", W), ("pack", R)): json.dump(v, open(ROOT / f"smoke61{x}.json", "w", encoding="utf-8"))
    from contextlib import redirect_stdout; import io
    with redirect_stdout(io.StringIO()): show("smoke61")
    ok = dict.fromkeys(SETS, 0.)
    for a, y in ((([(1, .2), (.7, .2)], ok), "BETTER"), (([(1, .2), (.5, .2)], ok), "NOT BETTER"), (([(1, .2), (.7, .2)], ok | dict(srd=-.4)), "NOT BETTER"), (([(-1, .2), (-1, .2)], ok), "NOT BETTER")): assert verdict(*a) == y
    [f.unlink() for f in ROOT.glob("smoke61*.json")]; [shutil.rmtree(ROOT / f"models_x/{TAG}_{n}") for n in ARMS]; print("SMOKEDONE")


def steps():
    one = dict(OMP_NUM_THREADS="1"); long = lambda n: (n, ["research/readers/long.py", "train", n, "--src", SRC, "--views", "16e6", "--seed", n[-2:], "--choose", dict(sl="seen", bl="blind")[n[:2]]], {}, "DONE")
    return [*map(long, NEW), ("v61_finish", ["research/readers/choose.py", "finish"], {}, "FINISHDONE"), ("v61_read", ["research/readers/choose.py", "read"], one, "READDONE"), ("v61_show", ["research/readers/choose.py", "show"], {}, "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v61.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    assert done("v60_all", "V60DONE"); end = ROOT / "v61_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, env, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V61FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "a" if cmd[0] == "research/readers/long.py" else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V61FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V61DONE\n"); out(f"V61DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c)) for l, c, e, x in steps()]
    else: dict(go=go, finish=finish, read=read, show=show, smoke=smoke)[w]()
