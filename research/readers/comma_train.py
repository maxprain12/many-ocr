"""H158, SECOND PART: the reader studies amounts with a decimal comma. The first part (comma.py) ended NOT ENOUGH: TRAIN (swaps in the 68: 134 with the rule of today, 137 adding the evidence).
  python tools/run.py comma_train go       everything in order; done steps are skipped, a cut training goes on. Ends with comma_all.log = COMMADONE or COMMAFAIL and the step
  python tools/run.py comma_train show     the comparison

WHY     in the real lines of the recipe of the 18 there are 92 with a decimal comma and some 48,900 with a decimal dot. In the 68 the comma is plain to see and is still read as a dot; on Turkish
        cuts (not the 68) 191 of the 252 commas read as dots come from the small reader alone, sure of itself. So the small reader is the one that studies; the big one and the corrector stay.
ARMS    2 million lines studied (15 minutes), learning rate 2.5e-4, all the sources of the 18 plus one more set, everything else as in long.py --choose blind. Seed 11 goes on from lfo_11 (the
        reader of the 18), seed 12 from lfo_12
  cm    + cma: 25,112 real amounts (35,000 were planned; only these had room for a tail one can see) of those same sources whose dot has been given the tail of a comma, and the lines of wpt (Portuguese receipts, CC BY 4.0) that carry a decimal comma, 3 times
  ct    + cmc: THE CONTROL, as many lines: the same 25,112 as they were, and other amounts with a dot, 3 times
  f18   the package today, reference
Not used to train: any of tickets-de-la-compra, the Turkish receipts (their licence file is not clear), WildReceipt.

Written on 31-12 before training. By then the 68 HAD been read by the 18 (first part) and its worst photographs looked at: what was learnt there is only that the comma is visible and the labels right.
All arms with the rule of the package of today (NOW). Validation only: the exam is not opened, nothing is published, the package is not changed.
WORKS   in the 68, with EACH seed: swaps of cm not more than half of those of ct, and amounts F1 of cm - ct better by 2 errors; mean of the two seeds, 3 errors
HARMLESS in the five sets words not under -0.3 and amounts not under -0.5 in any, twice: mean of the two seeds cm - ct, and cm_11 - f18 (what a user would notice)
ANSWER  ADOPT if both (the owner decides, and the exam would be opened once afterwards); COSTS if it works and harms; NOT BETTER if it does not work
Shown, not deciding: SUM and ALONE with every arm; amounts with a comma of the Turkish validation, never studied; and ONEWAY, a rule thought of AFTER seeing the 68: a comma read is worth more than a
dot read, because this reader takes commas for dots and hardly ever the reverse (weights from Turkish training cuts and the labelled dots of srd and SROIE, never from the 68).
Limits to say: 68 receipts, a third of the swaps in few photographs; one birth (v8_long); the drawn tails are ours; 3 of the 5 sets chose readers before."""
import json, os, shutil, subprocess, sys, time

import numpy as np

import comma as C
from stack import PY, ROOT, done

SRC = "train,rcpt,real_train32f*3,comma,pboxf,gface,wild,coru*4"; NEW = ("cm_11", "cm_12", "ct_11", "ct_12"); K = ("now",) + tuple(f"comma_{n}" for n in NEW); OUT = "results_comma2"; HOWS = ("now", "alone", "sum", "oneway")


def train(name):
    import argparse, long
    s = int(name[-2:]); long.main(argparse.Namespace(what="train", name=name, src=f"{SRC},{'cma' if name[:2] == 'cm' else 'cmc'}", blindsrc="coru", views="2e6", init=f"lfo_{s}.pt", arch="far2", bs=256, lr=2.5e-4, prune=.5, seed=s, twin=0., choose="blind"))


def finish():
    from bench import OUT as O
    from bench_real import export
    from int8 import make
    for n in NEW:
        export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(O / f"{n}_q8m.onnx", O / f"{n}_q8.onnx"); p = ROOT / f"models_x/comma_{n}"; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True); assert (p / "read_e.onnx").exists(); shutil.copyfile(O / f"{n}_q8.onnx", p / "read_e.onnx")
    print("FINISHDONE")


def turk_job(k):
    """every amount with a comma of the Turkish validation: read right, read with a dot"""
    import io, zipfile
    import cv2; cv2.setNumThreads(1)
    import turk
    from PIL import Image
    from bench_real import prep
    m = C.reader(None if k == "now" else f"models_x/{k}").m[0]; z = zipfile.ZipFile(turk.RAW); n = [0, 0, 0]
    for f, t in json.load(open(ROOT / "turk_val.json", encoding="utf-8")):
        t = t.strip("* ")
        if turk.COMMA.match(t): s = str(m(prep(np.asarray(Image.open(io.BytesIO(z.read("Receipt-Dataset-main/OCR Dataset/" + f))).convert("L"), np.uint8)))[0]).strip("* "); n = [n[0] + 1, n[1] + (s == t), n[2] + (s == t[:-3] + "." + t[-2:])]
    return k, n


def read():
    from multiprocessing import Pool
    with Pool(5) as p: C.dump(f"{OUT}_turk.json", dict(p.map(turk_job, K)))
    C.read(K, OUT)


def weights():
    """what one amount read with a comma, and one read with a dot, say about the receipt: the 18 on Turkish cuts it never studied and on the labelled amounts of srd and SROIE"""
    f = ROOT / "results_comma_weights.json"
    if f.exists(): return json.load(open(f))
    import turk
    from bench_real import prep
    from data import CHARS, D
    m = C.reader().m[0]; z = np.load(D / "turk.npz"); X, W = z["X"], z["W"]; T = ["".join(CHARS[c - 1] for c in y[:l]).strip("* ") for y, l in zip(z["Y"], z["L"])]; c = [0, 0]
    for i in [i for i, t in enumerate(T) if turk.COMMA.match(t)][:1500]: s = str(m(prep(X[i][:, :W[i]]))[0]).strip("* "); c[0] += s == T[i]; c[1] += s == T[i][:-3] + "." + T[i][-2:]
    d = [0, 0]
    for r in C.J("results_comma_pack.json"):
        if r["set"] == "srd" or r["how"] == "sroie": g = C.flat(C.rule(r["read"]["now"], "alone")); d[1] += C.swaps(r["words"], g)[1]; d[0] += sum((C.Counter(C.money(r["words"])) & C.Counter(g)).values())
    pc, pd = (c[1] + 1) / (sum(c) + 2), (d[1] + 1) / (sum(d) + 2); o = dict(comma=float(np.log((1 - pc) / pd)), dot=float(np.log((1 - pd) / pc)), comma_as_dot=pc, dot_as_comma=pd, seen=[c, d]); json.dump(o, open(f, "w")); return o


def rule(L, how):
    if how != "oneway": return C.rule(L, how)
    from many_ocr import engine as E
    w = weights(); s = [m[1] for l in L for m in E.CENTS.findall(l[0])]; e = w["comma"] * s.count(",") - w["dot"] * s.count("."); return E.decimals([l[0] for l in L], "," if e > 0 else "." if e < 0 else None)


def show(tag=OUT):
    A = [(k, h) for k in K for h in HOWS]; n = lambda k, h="now": f"{'f18' if k == 'now' else k[6:]}{'' if h == 'now' else ' ' + h}"; arms = [n(*a) for a in A]; back = dict(zip(arms, A)); print("weights of ONEWAY", weights())
    R = C.J(f"{tag}_es.json"); E = C.spain({f: {n(k, h): rule(r[k], h) for k, h in A} for f, r in R.items()}, arms); print("THE 68 SPANISH RECEIPTS, against f18 with its rule"); C.table(E, arms, "f18"); works = []; both = np.zeros(4000); mean = 0.
    for s in (11, 12):
        a, b = E[f"cm_{s}"], E[f"ct_{s}"]; d, v = a["money"] - b["money"], a["moneyb"] - b["moneyb"]; both += v / 2; mean += d / 2; w = a["words"] - b["words"]; works += [a["swap"] <= b["swap"] / 2, d >= 2 * v.std() and d > 0]
        print(f"  cm - ct seed {s}: swaps {b['swap']} -> {a['swap']}, the other way {b['back']} -> {a['back']}, amounts {d:+.2f}+-{v.std():.2f}, words {w:+.2f}+-{(a['wordsb'] - b['wordsb']).std():.2f}")
    works.append(mean >= 3 * both.std()); print(f"  mean of the seeds: amounts {mean:+.2f}+-{both.std():.2f}", works)
    V = C.five(tag, lambda r, a: (r[back[a][0]], rule(r[back[a][0]], back[a][1])), arms); print("THE FIVE SETS, words [amounts]")
    for g in C.SETS: print(f"  {g:12s}", "  ".join(f"{a} {V[g][a][0]:.2f} [{V[g][a][2]:.1f}]" for a in arms if " " not in a)); print(" " * 14, "  ".join(f"{a} {V[g][a][0]:.2f} [{V[g][a][2]:.1f}]" for a in arms if "oneway" in a or "sum" in a))
    m = {g: tuple(np.mean([V[g][f"cm_{s}"][i] - V[g][f"ct_{s}"][i] for s in (11, 12)], 0) for i in range(4)) for g in C.SETS}; D = {"cm - ct": {g: (float(w), float(wb.std()), float(a), float(ab.std())) for g, (w, wb, a, ab) in m.items()}, "cm_11 - f18": C.less(V, "cm_11", "f18"), "shown: cm_12 - f18": C.less(V, "cm_12", "f18"), "shown: f18 oneway - f18": C.less(V, "f18 oneway", "f18"), "shown: cm_11 oneway - f18": C.less(V, "cm_11 oneway", "f18")}
    for k, d in D.items(): [print(f"  {k:26s} {g:12s} words {x[0]:+.2f}+-{x[1]:.2f}   amounts {x[2]:+.2f}+-{x[3]:.2f}") for g, x in d.items()]; print("   ", "harmless" if C.harmless(d) else "HARM")
    for k, (t, ok, dot) in C.J(f"{tag}_turk.json").items(): print(f"  Turkish amounts with a comma {n(k):6s} right {ok} with a dot {dot} of {t}")
    a = "NOT BETTER" if not all(works) else "ADOPT" if C.harmless(D["cm - ct"]) and C.harmless(D["cm_11 - f18"]) else "COSTS"
    json.dump(dict(answer=a, spain={k: {q: v for q, v in e.items() if not isinstance(v, np.ndarray)} for k, e in E.items()}, mean=[mean, float(both.std())], five=D, points={g: {k: [v[0], v[2]] for k, v in V[g].items()} for g in V}), open(ROOT / f"{tag}table.json", "w"), indent=1); print("\nANSWER", a); print("SHOWDONE")


def steps():
    one = dict(OMP_NUM_THREADS="1"); t = lambda n: (n, ["research/readers/comma_train.py", "train", n], {}, "DONE")
    return [("comma_build", ["research/datasets/comma_make.py", "build"], {}, "BUILDDONE"), *(t(n) for n in ("cm_11", "ct_11", "ct_12", "cm_12")), ("comma_finish", ["research/readers/comma_train.py", "finish"], {}, "FINISHDONE"), ("comma_read2", ["research/readers/comma_train.py", "read"], one, "READDONE"), ("comma_show2", ["research/readers/comma_train.py", "show"], {}, "SHOWDONE")]


def go():
    end = ROOT / "comma_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True); out("START")
    for log, cmd, env, word in steps():
        if done(log, word): continue
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "a" if cmd[1] == "train" else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"COMMAFAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("COMMADONE\n"); out(f"COMMADONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "train": train(sys.argv[2])
    else: dict(go=go, finish=finish, read=read, show=show)[w]()
