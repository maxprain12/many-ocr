"""H148, queue v57. The WHOLE fast mode without Wikipedia: big reader, corrector, detector and the labels of the CORU photographs (wild) made again with the public-domain texts of data_pd, same recipes.
  python tools/run.py stack go        everything, in order; steps already done are skipped, so it can be started again after a cut. Ends with v57_all.log = V57DONE (or V57FAIL and the step)
  python tools/run.py stack plan      the steps and which are done, nothing is run
  python tools/run.py stack show      the comparison (only once everything is read)

A STACK is one fast mode made from nothing. Its small and big readers, detector and corrector start from their own seeds, its own jury labels wild, and nothing is taken from another stack:
  small, from nothing (10 passes) -> pb_10 pb_11 pf_10 pf_11 \\                                       / big reader (recipe of gx_b)
  big, from nothing (6 passes)    -> pb_b pf_b                > + two correctors, detector -> wild ->
  detector, from nothing (14 min)                            /                                       \\ small reader (recipe of lfo_11, 16 million lines)
The corrector of the fast mode is the pb one of the same stack. It must be: it looks at the features of the readers it grew with.
  ws_10  Wikipedia      = many-ocr-18: v8_long, v6_big, det2, pb_diff_s0, wild, gx_b, lfo_11 (made before; nothing is trained again)
  ws_11  Wikipedia      stack w1: v8_long_s1, v6_big_s1, det2_s1 (made before) and all the rest new
  ps_10  public domain  stack p0: pd_v8 (made before) and all the rest new, seeds of ws_10
  ps_11  public domain  stack p1: pd_v8_s1 (made before) and all the rest new, seeds of ws_11
So: 2 trainings from nothing per side. Readers of one stack are NOT counted as more evidence.

Written before looking (30-12, morning, before any of these pieces existed). Nothing is measured until the last stack is finished. Validation only; the exam is not opened.
DECIDES: whole pages with the package, fast mode, on two sets: "found" on the 423 WildReceipt pictures, and word F1 on wear2 (256 spoiled receipts, 64 receipts counted once each).
  d = mean of ps - mean of ws.   e = square root of (error from the pictures^2 + error from the births^2); births: half the variance between the two stacks of each side, added.
  SAME      d - 2e > -1.0 on both sets: a version without Wikipedia texts loses less than one point
  COSTS     d + 2e < 0 on either set
  OPEN      anything else: two births a side do not settle it. Said so, with the births it would take; no reader is chosen by hand and no margin is moved
Alarm, whatever the answer: srd, CORD 800 or SROIE (60 pages) with d + 2e < -1.0. Amounts are shown beside.
Two births give a rough idea of the luck between births (one degree of freedom a side), so 2e covers less than 95 %. Say it with the result.
ws_10 is the birth the recipes were tuned on for a week, and that favours Wikipedia; ws_11 was not. Both are printed one by one.
Shown, not deciding, nothing trained for it:
  wd_10 wd_11  the Wikipedia stacks with the detector of the other side: what the detector alone does
  wc_11        ws_11 with the corrector of ws_10: what a corrector from another birth costs. The packs of H145 did that to every reader not born from v8_long, so part of
               "v8_long reads spoiled receipts better" may be the corrector and not the birth
What still has a trace of Wikipedia readers in ps: only whether a letter of SROIE labels is a capital (real_train32, real_train32f, pbox, pboxf, foot) and where the boxes of pbox, pboxf and foot
were cut (det2). The words are of SROIE. The four pieces asked for do not include them.
Same recipe also means same defects: the pieces that studied SROIE cut at the first comma (H146) do it again on every side; the last small reader studies whole labels, as lfo_11."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; PY = [sys.executable, "-W", "ignore", "-u"]
K = dict(p0=dict(src="data_pd", small="pd_v8", big=None, det=None, s=0, last=11), p1=dict(src="data_pd", small="pd_v8_s1", big=None, det=None, s=1, last=12), w1=dict(src="data", small="v8_long_s1", big="v6_big_s1", det="det2_s1", s=1, last=12))
SHARED = "train rcpt comma gface foot pbox coru real_val real_train32 rdocs".split(); PHOTOS = ("real_train32f", "pboxf")
F = "train,rcpt,real_train32f*3,comma,pboxf,gface,wild,coru*4"; PACKS = "train rcpt comma gface real_train32f pboxf coru".split()
OLD = dict(small="lfo_11_q8", big="gx_b_q8", fix="pb_diff_s0", det="det2")
NEW = lambda k: dict(small=f"{k}_lfo_q8", big=f"{k}_gxb_q8", fix=f"{k}_pbd", det=K[k]["det"] or f"{k}_det")
ARMS = dict(ws_10=OLD, ws_11=NEW("w1"), ps_10=NEW("p0"), ps_11=NEW("p1")); ARMS |= dict(wd_10=OLD | dict(det="p0_det"), wd_11=ARMS["ws_11"] | dict(det="p1_det"), wc_11=ARMS["ws_11"] | dict(fix="pb_diff_s0"))
SETS = ("wildreceipt", "wear2", "srd", "cord800", "sroie60"); DECIDE = SETS[:2]


# ---------------------------------------------------------------- small jobs of this file
def folders():
    """data_k: the same files as the source (hard links, never written), except wild.npz, which each stack makes for itself"""
    import _winapi
    for k, c in K.items():
        d = ROOT / f"data_{k}"; d.mkdir(exist_ok=True); link = lambda a, b: b.exists() or os.link(a, b)
        for n in SHARED: link(ROOT / c["src"] / f"{n}.npz", d / f"{n}.npz")
        for n in PHOTOS: link(ROOT / f"data/{n}.npz", d / f"{n}.npz")
        link(ROOT / c["src"] / "corpus.json", d / "corpus.json")
        if not (d / "real").exists(): _winapi.CreateJunction(str(ROOT / "data/real"), str(d / "real"))
        for n in PACKS:
            a, b = ROOT / c["src"] / "packs" / n, d / "packs" / n
            if not a.exists(): a = ROOT / "data/packs" / n; assert n in ("real_train32f", "pboxf", "coru"), n      # photographs only
            b.mkdir(parents=True, exist_ok=True); [link(f, b / f.name) for f in a.iterdir()]
    a, b, w = ((ROOT / f"data_{x}/corpus.json").read_bytes() for x in ("p0", "p1", "w1")); assert a == b == (ROOT / "data_pd/corpus.json").read_bytes() and w == (ROOT / "data/corpus.json").read_bytes() and a != w
    print("FOLDERSDONE")


def trace():
    """The new whole receipts hold no Wikipedia text; the old ones are the control (rules of pd.py check)."""
    import re
    from data import CHARS
    W = re.compile(r"[^\W\d_]+"); toks = lambda s: [w.lower() for w in W.findall(s)]; tri = lambda w: {hash(tuple(w[i:i + 3])) for i in range(len(w) - 2)}
    G = []
    for d in ("data", "data_pd"):
        o = set()
        for x in json.load(open(ROOT / d / "corpus.json", encoding="utf-8")): o |= tri(toks(x))
        G.append(o)
    only = G[0] - G[1]; R = []
    for d in ("data", "data_pd"):
        z = np.load(ROOT / d / "rdocs.npz"); Y, L = z["Y"], z["L"]; n = q = 0
        for y, l in zip(Y, L):
            g = tri(toks("".join(CHARS[c - 1] for c in y[:l])))
            if g: n += 1; q += bool(g & only)
        R.append(q / max(n, 1)); print(d, "lines", len(L), "with three words", n, "with Wikipedia text %.4f" % R[-1], flush=True)
    ok = R[1] < .02 and R[0] > .2 and R[0] > 20 * R[1]; print("TRACEDONE" if ok else "TRACEFAIL"); sys.exit(not ok)


def finish(k):
    """export and whole numbers of the two last readers; the scales come from the lines of the stack"""
    from bench import OUT
    from bench_real import export
    from data import D
    from int8 import make
    assert D.name == f"data_{k}"; n = f"{k}_lfo"; export(n, "far2"); make(n, False, "minmax", "q8m"); shutil.copy(OUT / f"{n}_q8m.onnx", OUT / f"{n}_q8.onnx"); export(f"{k}_gxb", "big"); make(f"{k}_gxb", True, "minmax", "q8"); print("FINISHDONE")


def jury(k):
    from bench_real import export
    from correct import export as net
    from data import D
    from int8 import make
    assert D.name == f"data_{k}"
    for n in ("pb10", "pb11", "pf10", "pf11"): export(f"{k}_{n}", "small"); make(f"{k}_{n}", False, "minmax", "q8")
    for n in ("pbb", "pfb"): export(f"{k}_{n}", "big"); make(f"{k}_{n}", True, "minmax", "q8")
    for n in ("pbd", "pfd"): net(f"{k}_{n}")
    print("JURYDONE")


def packs():
    """models_x/ARM: the package with the four files of its fast mode changed, whatever their names are in the package of that day"""
    from many_ocr.engine import FAST
    for n, a in ARMS.items():
        p = ROOT / "models_x" / n; shutil.copytree(ROOT / "many_ocr/models", p, dirs_exist_ok=True)
        for f, x in ((FAST[0], a["small"]), (FAST[1], a["big"]), (FAST[2], a["fix"]), ("lines", a["det"])): shutil.copyfile(ROOT / f"onnx/{x}.onnx", p / f"{f}.onnx")
        print("FOLDER", n, a, flush=True)
    print("ARMSDONE")


def wr_job(lo):
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    from realshake import files, picture
    R = {n: Reader("fast", models=f"models_x/{n}") for n in ARMS}; L = files("train")[::3]; out = []
    for r in json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8"))[lo:lo + 12]:
        f, w = L[r["i"]]; assert w == r["words"]; im = picture(f); d = {}
        for n, q in R.items():
            o = {}
            for l in q.read(im).lines: o.setdefault(l.row, []).append("".join(l.text.split()))
            d[n] = ["".join(v) for _, v in sorted(o.items())]
        out.append(dict(i=r["i"], words=w, read=d))
    return out


def wr():
    n = len(json.load(open(ROOT / "results_gapwhy.json", encoding="utf-8")))
    with Pool(10) as p: R = [x for v in p.imap(wr_job, range(0, n, 12)) for x in v]
    json.dump(R, open(ROOT / "results_v57wild.json", "w", encoding="utf-8"), ensure_ascii=False); print("WRDONE", len(R))


# ---------------------------------------------------------------- the comparison
def values():
    """{set: {arm: (score, bootstrap of the score, amounts)}}"""
    import realshake as S
    from blend import by_receipt
    from field import MONEY, f1, score
    V = {}; R = json.load(open(ROOT / "results_v57wild.json", encoding="utf-8")); b = np.random.default_rng(0).integers(0, len(R), (4000, len(R))); V["wildreceipt"] = {}
    for n in ARMS: v = S.score(R, lambda r, n=n: r["read"][n]); V["wildreceipt"][n] = (float(S.found(v)), S.found(v, b), float(S.trip(v)))
    Q = json.load(open(ROOT / "results_v57pack.json", encoding="utf-8")); G = dict(wear2=lambda r: r["set"] == "wear2", srd=lambda r: r["set"] == "srd", cord800=lambda r: r["how"] == "cord800", sroie60=lambda r: r["how"] == "sroie")
    for g, ok in G.items():
        P = [r for r in Q if ok(r)]; u = (lambda x: [w.upper() for w in x]) if g == "sroie60" else (lambda x: x); W = [u(r["words"]) for r in P]; V[g] = {}
        for n in ARMS:
            T = [u(r["read"][f"{n}|fast"]) for r in P]; v = by_receipt(P, score(W, T)); b = np.random.default_rng(0).integers(0, len(v), (4000, len(v))); V[g][n] = (float(f1(v)), f1(v, b), float(f1(score(W, T, MONEY))))
    return V


def judge(A, B):
    """A, B: [(score, bootstrap, _)] of the stacks of each side -> difference A - B, error of the pictures, error of the births, total"""
    d = np.mean([a[0] for a in A]) - np.mean([b[0] for b in B]); p = (np.mean([a[1] for a in A], 0) - np.mean([b[1] for b in B], 0)).std(); q = sum(np.var([x[0] for x in S], ddof=1) / len(S) for S in (A, B)) ** .5; return d, p, q, (p * p + q * q) ** .5


def answer(J):
    lo = {g: J[g][0] - 2 * J[g][3] for g in J}; hi = {g: J[g][0] + 2 * J[g][3] for g in J}
    a = "SAME" if all(lo[g] > -1 for g in DECIDE) else "COSTS" if any(hi[g] < 0 for g in DECIDE) else "OPEN"; return a, [g for g in SETS if g not in DECIDE and hi[g] < -1]


def show():
    V = values(); J = {}
    print(f"{'set':12s}" + "".join(f"{n:>9s}" for n in ("ws_10", "ws_11", "ps_10", "ps_11")) + "   ps - ws   pictures  births  total")
    for g in SETS: v = V[g]; J[g] = judge([v["ps_10"], v["ps_11"]], [v["ws_10"], v["ws_11"]]); d, p, q, e = J[g]; print(f"{g:12s}" + "".join(f"{v[n][0]:9.2f}" for n in ("ws_10", "ws_11", "ps_10", "ps_11")) + f"   {d:+.2f}     {p:.2f}     {q:.2f}    {e:.2f}")
    a, al = answer(J); print("\nDECIDES", a, "  alarms", al or "none", "  trainings from nothing: 2 a side")
    if a == "OPEN":
        for g in DECIDE:
            d, p, q, _ = J[g]; print(f"  {g}: births a side so that 2e = 1 point, if the spread stays as seen: " + (str(int(np.ceil(2 * q * q / (.25 - p * p)))) if p < .5 else "never, the pictures alone are too few"))
    print("\namounts (WildReceipt: triples)"); [print(f"{g:12s}" + "".join(f"{V[g][n][2]:9.2f}" for n in ("ws_10", "ws_11", "ps_10", "ps_11"))) for g in SETS]
    print("\nshown, not deciding (error of the pictures only)")
    for a_, b_, t in ((("wd_10", "wd_11"), ("ws_10", "ws_11"), "detector without Wikipedia, the rest with it"), (("wc_11",), ("ws_11",), "corrector of another birth")):
        print(f"  {t}: " + "  ".join(f"{g} {np.mean([V[g][n][0] for n in a_]) - np.mean([V[g][n][0] for n in b_]):+.2f}+-{(np.mean([V[g][n][1] for n in a_], 0) - np.mean([V[g][n][1] for n in b_], 0)).std():.2f}" for g in SETS))
    json.dump({g: {n: [x[0], x[2]] for n, x in v.items()} for g, v in V.items()}, open(ROOT / "results_v57table.json", "w")); print("SHOWDONE")


# ---------------------------------------------------------------- the queue
def steps():
    """(log, command, extra environment, word that ends it, files to delete afterwards)"""
    q = dict(OCR_DATA="data_pd"); o = [("v57_rdocs", ["research/datasets/receipt_docs.py", "11000"], q, "DOCSDONE", []), ("v57_trace", ["research/readers/stack.py", "trace"], {}, "TRACEDONE", []), ("v57_pack", ["research/readers/long.py", "pack", "train", "rcpt", "comma", "gface"], q, "PACKDONE", []), ("v57_folders", ["research/readers/stack.py", "folders"], {}, "FOLDERSDONE", [])]
    T = lambda also: ["--rcpt", "--epochs", "1", "--lr", "5e-4", "--extra", "corux4", "--blind", "--also", also]
    for k, c in K.items():
        E = dict(OCR_DATA=f"data_{k}"); s = str(c["s"]); big, det = c["big"] or f"{k}_v6", c["det"] or f"{k}_det"; near = lambda n, arch, init, also, seed: (f"{k}_{n}", ["research/readers/nearby.py", "near", f"{k}_{n}"] + (["--arch", "big"] if arch else []) + ["--init", f"{init}.pt"] + T(also) + ["--seed", str(seed)], E, "DONE", [])
        if not c["big"]: o.append((big, ["research/readers/train3.py", big, "--arch", "big", "--rcpt", "--epochs", "6", "--seed", s], E, "DONE", []))
        if not c["det"]: o.append((det, ["research/pages/detect.py", "train", det, "14", "--seed", s], E, "DETDONE", []))
        o += [near(f"{v}{r}", "", c["small"], f"comma,{b}", r) for v, b in (("pb", "pbox"), ("pf", "foot")) for r in (10, 11)] + [near("pbb", 1, big, "comma,pbox", 10), near("pfb", 1, big, "comma,foot", 10)]
        for v in ("pb", "pf"):
            S = E | dict(SLOT_SMALL=f"{k}_{v}10", SLOT_BIG=f"{k}_{v}b", SLOT_TAG=f"_{k}{v}"); o += [(f"{k}_{v}slots_{w}", ["research/correction/slots.py", w], S, "SLOTSDONE", []) for w in ("val", "sroie", "synth")] + [(f"{k}_{v}slots_data", ["research/correction/mixdoc.py", "data"], S, "DATADONE", []), (f"{k}_{v}d", ["research/correction/mixdoc.py", "train", f"{k}_{v}d", "diffusion", "--units", "line", "--seed", s], S, "DONE", [f"data_{k}/slots_{k}{v}_*.pt"])]
        W = E | dict(WILD_RAW=f"wild_raw_{k}", WILD_TEAM=f"t{k}", WILD_DET=det)
        o += [(f"{k}_jury", ["research/readers/stack.py", "jury", k], E, "JURYDONE", []), (f"{k}_wildread", ["research/datasets/wild.py", "read", "0", "99999"], W, "WILDREAD", []), (f"{k}_wild", ["research/datasets/wild.py", "build", "-0.1"], W, "WILDDONE", [f"wild_raw_{k}/*.npz", f"data_{k}/wild_self.npz"]), (f"{k}_wildpack", ["research/readers/long.py", "pack", "wild"], E, "PACKDONE", [])]
        o += [near("gxb", 1, big, "comma,pbox,gface,wild", 10 + c["s"]), (f"{k}_lfo", ["research/readers/long.py", "train", f"{k}_lfo", "--src", F, "--init", f"{c['small']}.pt", "--views", "16e6", "--seed", str(c["last"])], E, "DONE", []), (f"{k}_finish", ["research/readers/stack.py", "finish", k], E, "FINISHDONE", [])]
    one = dict(OMP_NUM_THREADS="1")
    return o + [("v57_arms", ["research/readers/stack.py", "arms"], {}, "ARMSDONE", []), ("v57_wr", ["research/readers/stack.py", "wr"], one, "WRDONE", []), ("v57_packread", ["research/readers/blend.py", "read", "results_v57pack.json", "fast", *ARMS], one, "BLREAD", []), ("v57_show", ["research/readers/stack.py", "show"], {}, "SHOWDONE", [])]


def done(log, word):
    p = ROOT / f"{log}.log"; return p.exists() and any(l.split()[:1] == [word] for l in p.read_text(encoding="utf-8", errors="replace").splitlines())


def go():
    import msvcrt
    lock = open(ROOT / "v57.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already waiting or working"); sys.exit(2)
    need = {"v56_all.log": "the queue in progress", "pack18.done": "the package with many-ocr-18, that goes first"}; said = None      # nothing of ours is touched or stopped: only waited for
    while (miss := [f for f in need if not (ROOT / f).exists()]):
        if miss != said: out("waiting for " + ", ".join(f"{f} ({need[f]})" for f in miss)); said = miss
        time.sleep(20)
    end = ROOT / "v57_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, env, word, drop in steps():
        if not done(log, word):
            if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 6: end.write_text(f"V57FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
            t = time.time(); e = {a: b for a, b in os.environ.items() if a not in ("OCR_DATA", "OCR_QUANT", "SLOT_SMALL", "SLOT_BIG", "SLOT_TAG", "PBOX_NAME", "PBOX_M")} | env | dict(PYTHONIOENCODING="utf-8")
            with open(ROOT / f"{log}.log", "a" if log.endswith("_lfo") else "w", encoding="utf-8") as f: r = subprocess.run(PY + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
            if r or not done(log, word): end.write_text(f"V57FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
            out(f"{log} {(time.time() - t) / 60:.1f} min, free {shutil.disk_usage(ROOT).free / 2 ** 30:.1f} GB")
        for g in drop: [f.unlink() for f in ROOT.glob(g)]
    end.write_text("V57DONE\n"); out(f"V57DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c), " ".join(f"{a}={b}" for a, b in e.items())) for l, c, e, x, _ in steps()]
    else: dict(go=go, folders=folders, trace=trace, arms=packs, wr=wr, show=show).get(w, lambda: dict(jury=jury, finish=finish)[w](sys.argv[2]))()
