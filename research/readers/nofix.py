"""H165, queue v69. Is the corrector, the piece of many-ocr grown with diffusion, worth having? In v68 (fixread.py) the fast mode read BETTER without it: now - no = -0.47+-0.05 in the five sets.
  python tools/run.py nofix go        everything in order; done steps are skipped. Ends with v69_all.log = V69DONE or V69FAIL and the step
  python tools/run.py nofix plan | check | train NAME | prep | pick | finish | read PAIR | ms | show

That number was shown, decided nothing and was not expected, so it does not count here as proof. This queue asks again with what v68 did not use:
FRESH     422 other pictures of the training part of WildReceipt (every third one from the third). Older versions have read them (confirm17.py); nobody has compared the corrector on them
PAIRS     11 = cm_11 + gx_b (many-ocr-19)   12 = cm_12 + gx_b (its twin)       and only for now and no:  18 = lfo_11 + gx_b (many-ocr-18)   b1 = cm_11 + bg_11 (the long big reader of v67)
ARMS      now   pb_diff_s0, as published          no    no corrector: the vote of the two readers stays
          fm    the recipe that passed in v68 (today's readers, three more sources, diffusion), THREE NEW SEEDS (3, 4, 5) for each pair
          pm    CONTROL: fm without diffusion, same seeds, lines and steps (v68 had no control for this recipe)
          gm    fm WITH A BAR: the letter of the vote gets B more in log-odds, so the corrector only speaks when it is sure. Bar 0 is fm, an endless bar is no
          gp    CONTROL: pm with its own bar
BAR       chosen once for gm and once for gp among 0, 1, 2, 3, 4, 6, on 210 pictures (every third one from the second) with the networks of v68 for fm (seeds 1, 2) and, for gp, those of fp
          (the plain ones v68 has): most labels found, mean of pairs and seeds; if two tie, the higher bar. Written in nofix_bar.json and not touched afterwards

Written on 2-1-2027 after reading v68 and before training or reading any of this. Validation only; the exam is not opened, nothing is published, the package is not changed.
WORTH     an arm (gm first, then fm) is worth its time if arm - no, mean of its three seeds over the SIX sets (the five and FRESH), is 0.3 or more and 3 errors or more in EACH of the pairs 11 and 12, and,
          mean of the two pairs, no set is under -0.3 and in the 68 Spanish receipts amounts are not under -0.5 and words not under -0.3
SPARE     the published corrector is spare if no - now on FRESH is 0.3 or more and 3 errors or more in EACH of 11 and 12, and no - now in the mean of the five sets is positive and 3 errors or more
          in 18 and in b1, and, mean of 11 and 12, amounts are not under -0.5 in any set nor in Spain (v68 already showed about -0.4 in SROIE and in the damaged ones)
ANSWER    WORTH gm or WORTH fm: a new corrector is the candidate.   Otherwise SPARE: the candidate is the fast mode without a corrector.   Otherwise THE CORRECTOR STAYS as it is
DIFFUSION HELPS  only if gm - gp and fm - pm are both positive in both pairs and 3 errors or more in the mean of the pairs. Otherwise it equals its control
ms        now and no in turns, one pinned core, nothing else running. Shown, decides nothing
Errors: paired bootstrap over pictures; they do not know about the luck of a training. Limits to say: WildReceipt again, so FRESH is new pictures and not a new kind of picture; the five sets have been
looked at many times; all the small readers share one birth (v8_long); 11 and b1 share the small reader. If the corrector goes, the fast mode has NO diffusion left: that is for the owner to decide."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

import fixread as X
from stack import PY, ROOT, done

SEEDS = (3, 4, 5); BARS = (0, 1, 2, 3, 4, 6); OUT = "results_v69"; MAIN = ("11", "12"); SIDE = ("18", "b1"); SIX = ("wildreceipt", "cord800", "sroie60", "srd", "wear2", "fresh")
NEWARMS = tuple(f"{a}_{s}" for a in ("fm", "pm", "gm", "gp") for s in SEEDS); READ = {"11": ("cm_11", "gx_b"), "12": ("cm_12", "gx_b"), "18": ("lfo_11", "gx_b"), "b1": ("cm_11", "bg_11")}
arms = lambda p: ("now", "no", *NEWARMS) if p in MAIN else ("now", "no")
TRAIN = [f"{a}{p}_{s}" for p in MAIN for a in ("fm", "pm") for s in SEEDS]


def train(n):
    """fixread.train, also without diffusion on the same sources"""
    import argparse
    a, s = n.split("_"); os.environ["SLOT_TAG"] = f"_fxr{a[2:]}"
    import mixdoc
    v = mixdoc.views; mixdoc.views = lambda N: v(N + list(X.MORE) if "synth" in N else N)
    mixdoc.train(argparse.Namespace(cmd="train", name=f"fx_{n}", mode="plain" if a[:2] == "pm" else "diffusion", units="line", seed=int(s), steps=3000, budget=26000))


# ---------------------------------------------------------------- the bar and the packs
def bar(src, dst, b):
    """the corrector src with b more for the letter of the vote (the highest of the prior, by construction of the package)"""
    import onnx
    from onnx import helper as H, numpy_helper as N
    m = onnx.load(str(ROOT / f"onnx/{src}.onnx")); g = m.graph; old = g.output[0].name; op = m.opset_import[0].version; assert op == 17 and old == "y"
    for n in g.node:
        for k, o in enumerate(n.output):
            if o == "y": n.output[k] = "y_free"
        for k, o in enumerate(n.input): assert o != "y"
    g.initializer.extend([N.from_array(np.array(117, np.int64), "bar_depth"), N.from_array(np.array([0., b], np.float32), "bar_values")])
    g.node.extend([H.make_node("ArgMax", ["prior"], ["bar_at"], axis=-1, keepdims=0), H.make_node("OneHot", ["bar_at", "bar_depth", "bar_values"], ["bar_add"], axis=-1), H.make_node("Add", ["y_free", "bar_add"], ["y"])])
    onnx.checker.check_model(m); onnx.save(m, str(ROOT / f"onnx/{dst}.onnx"))


def folder(p, k): return ROOT / f"models_x/v69_{p}_{k}"


def pack(p, k, fix):
    base = ROOT / "many_ocr/models"; d = folder(p, k); shutil.rmtree(d, ignore_errors=True); d.mkdir(); s, b = READ[p]
    for f, src in dict(read_e=f"{s}_q8", big_c=f"{b}_q8", fix_a=fix).items(): os.link(ROOT / f"onnx/{src}.onnx", d / f"{f}.onnx")
    os.link(base / "lines.onnx", d / "lines.onnx")


PICKS = {f"{a}_{s}_{b}": (f"f{'m' if a == 'gm' else 'p'}", s, b) for a in ("gm", "gp") for s in (1, 2) for b in BARS}


def prep():
    """packs for choosing the bar, with the networks of v68"""
    for p in MAIN:
        pack(p, "no", "fx_no")
        for k, (a, s, b) in PICKS.items(): bar(f"fx_{a}{p}_{s}", f"fx_bar_{p}_{k}", b); pack(p, f"pick_{k}", f"fx_bar_{p}_{k}")
    from many_ocr import Reader
    from comma import names, shot
    x = [shot(n) for n in names()[:3]]; t = lambda m: [Reader("fast", models=m).read(i).text for i in x]
    assert t(folder("11", "pick_gm_1_0")) == t(ROOT / "models_x/v68_11_fm_1"); bar("fx_fm11_1", "fx_bar_test", 99); pack("11", "test", "fx_bar_test"); assert t(folder("11", "test")) == t(folder("11", "no")) == t(ROOT / "models_x/v68_11_no")
    print("bar 0 reads as the corrector, bar 99 as no corrector"); print("PREPDONE")


def light(r): return [[l.text, l.row, [], []] for l in r.lines]


def photos(a):
    """[(pair, arms, first picture, step, limit, lo, n)] -> reading of pictures of the training part of WildReceipt"""
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    from realshake import files, picture
    p, K, start, top, lo, n = a; L = files("train")[start::3][:top]; R = {k: Reader("fast", models=folder(p, k)) for k in K}; out = []
    for i in range(lo, min(lo + n, len(L))): f, w = L[i]; im = picture(f); out.append(dict(i=i, words=w, read={k: light(r.read(im)) for k, r in R.items()}))
    return out


def rate(R, k):
    import comma as C, realshake as S
    return S.score(R, lambda r: C.rowed(r["read"][k], [l[0] for l in r["read"][k]]))


def pick():
    import comma as C, realshake as S
    K = ("no", *(f"pick_{k}" for k in PICKS)); V = {}
    with Pool(8) as w:
        for p in MAIN: R = [x for v in w.imap(photos, [(p, K, 1, 210, i, 7) for i in range(0, 210, 7)]) for x in v]; assert len(R) == 210; V[p] = {k: float(S.found(rate(R, k))) for k in K}; C.dump(f"{OUT}_pick_{p}.json", R)
    o = {}
    for a in ("gm", "gp"):
        m = {b: round(float(np.mean([V[p][f"pick_{a}_{s}_{b}"] for p in MAIN for s in (1, 2)])), 4) for b in BARS}; o[a] = max(BARS, key=lambda b: (m[b], b)); print(a, "found by bar", m, "->", o[a])
    print("no corrector", {p: round(V[p]["no"], 2) for p in MAIN}); (ROOT / "nofix_bar.json").write_text(json.dumps(o)); print("PICKDONE")


def finish():
    from correct import export
    B = json.load(open(ROOT / "nofix_bar.json"))
    for n in TRAIN: export(f"fx_{n}"); g = "gm" if n[:2] == "fm" else "gp"; bar(f"fx_{n}", f"fx_{g}{n[2:]}", B[g])
    for p in READ:
        for k in arms(p): pack(p, k, "pb_diff_s0" if k == "now" else "fx_no" if k == "no" else f"fx_{k[:2]}{p}_{k[-1]}")
    from many_ocr import Reader
    from comma import names, shot
    x = shot(names()[0]); a, b = (Reader("fast", **q).read(x).text for q in ({}, dict(models=folder("11", "now")))); assert a == b and a; print("the arm now reads as the package"); print("FINISHDONE")


# ---------------------------------------------------------------- reading
def job(what, a):
    import comma as C
    from many_ocr import Reader
    p, a = a[0], a[1:]; C.readers = lambda K: {k: Reader("fast", models=folder(p, k)) for k in K}; C.keep = light; return getattr(C, what)(a)


def es_job(a): return job("es_job", a)
def wild_job(a): return job("wild_job", a)
def page_job(a): return job("page_job", a)


def read(p):
    import comma as C
    from blend import KINDS
    from realshake import files
    A = arms(p); F = C.names(); n = len(files("train")[2::3]); Q = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as w:
        f = [x for v in w.imap(photos, [(p, A, 2, 9999, i, 7) for i in range(0, n, 7)]) for x in v]; C.dump(f"{OUT}_{p}_fresh.json", f); print("fresh", len(f), flush=True)
        o = {}; [o.update(r) for r in w.imap(es_job, [(p, A, F[i::16]) for i in range(16)])]; C.dump(f"{OUT}_{p}_es.json", o)
        W = [x for v in w.imap(wild_job, [(p, A, i, 9) for i in range(0, 423, 9)]) for x in v]; C.dump(f"{OUT}_{p}_wild.json", W); R = [x for v in w.imap(page_job, [(p, A, *j) for j in Q]) for x in v]; C.dump(f"{OUT}_{p}_pack.json", R)
    assert len(f) == n and len(o) == 68 and len(W) == 423; print("READDONE", p, len(R))


def ms(turns=5):
    import cv2
    from many_ocr import Reader
    from realshake import files, picture
    from vlm import load, pin, quiet
    cv2.setNumThreads(1); R = {k: Reader("fast", models=folder("11", k)) for k in ("now", "no")}; quiet(); pin(); T = {k: [] for k in R}; P = [picture(f) for f, _ in files("train")[2::3][::13]]; [r.read(P[0]) for r in R.values()]
    for t in range(turns):
        for im in P:
            for k in (list(R) if t % 2 else list(R)[::-1]): a = time.perf_counter(); R[k].read(im); T[k].append(1000 * (time.perf_counter() - a))
    m = {k: np.array(v).reshape(turns, -1).min(0) for k, v in T.items()}
    print("load after %.2f" % load(), "pictures", len(P), {k: f"median {np.median(T[k]):.0f} mean {np.mean(T[k]):.0f} ms" for k in T}, f"no / now, sum of the best turn of each picture: {m['no'].sum() / m['now'].sum():.3f}"); print("MSDONE")


# ---------------------------------------------------------------- the comparison
def worth(pairs, sets, spain): return all(d >= .3 and d >= 3 * e for d, e in pairs) and min(sets) >= -.3 and spain[0] >= -.5 and spain[1] >= -.3
def spare(fresh, side, amounts): return all(d >= .3 and d >= 3 * e for d, e in fresh) and all(d > 0 and d >= 3 * e for d, e in side) and min(amounts) >= -.5
def helps(rows): return "DIFFUSION HELPS" if all(min(d for d, _ in r) > 0 and m[0] >= 3 * m[1] for r, m in rows) else "DIFFUSION EQUALS ITS CONTROL"
def answer(gm, fm, sp): return "WORTH gm" if gm else "WORTH fm" if fm else "SPARE" if sp else "THE CORRECTOR STAYS"


def show():
    import comma as C, realshake as S
    make = lambda r, a: (r[a], [l[0] for l in r[a]]); V, E = {}, {}
    for p in READ:
        A = arms(p); V[p] = C.five(f"{OUT}_{p}", make, A); R = C.J(f"{OUT}_{p}_fresh.json"); b = np.random.default_rng(9).integers(0, len(R), (4000, len(R))); V[p]["fresh"] = {}
        for a in A: v = rate(R, a); V[p]["fresh"][a] = (float(S.found(v)), S.found(v, b), float("nan"), np.zeros(4000))
        E[p] = C.spain({f: {a: make(r, a)[1] for a in A} for f, r in C.J(f"{OUT}_{p}_es.json").items()}, A)
        print(f"PAIR {p}: words, and amounts where there are"); [print(f"  {g:12s}", "  ".join(f"{a} {V[p][g][a][0]:.2f}" for a in A)) for g in SIX]; [print(f"  {g:12s}", "  ".join(f"{a} {V[p][g][a][2]:.1f}" for a in A)) for g in SIX[1:5]]
    group = lambda a: [a] if a in ("now", "no") else [f"{a}_{s}" for s in SEEDS]

    def less(a, b, P, G, j=0):
        f = lambda j, x, g: np.mean([V[p][g][k][j] for p in P for k in group(x)], 0); return {g: (float(f(j, a, g) - f(j, b, g)), f(j + 1, a, g) - f(j + 1, b, g)) for g in G}

    def mean(D): return float(np.mean([d for d, _ in D.values()])), float(np.mean([e for _, e in D.values()], 0).std())
    def sp(a, b, P): return [float(np.mean([np.mean([E[p][k][w] for k in group(a)]) - np.mean([E[p][k][w] for k in group(b)]) for p in P])) for w in ("money", "words")]
    def line(a, b):
        r = [mean(less(a, b, [p], SIX)) for p in MAIN]; D = less(a, b, MAIN, SIX); m = mean(D); s = sp(a, b, MAIN)
        print(f"  {a} - {b:3s}  " + "  ".join(f"pair {p} {d:+.2f}+-{e:.2f}" for p, (d, e) in zip(MAIN, r)) + f"  both {m[0]:+.2f}+-{m[1]:.2f} | " + "  ".join(f"{g} {d:+.2f}+-{e.std():.2f}" for g, (d, e) in D.items()) + f" | Spain amounts {s[0]:+.2f} words {s[1]:+.2f}"); return r, m, [d for d, _ in D.values()], s
    print("AVERAGE OF THE SIX SETS, mean of the seeds"); ok = {}; keep = {}
    for a in ("gm", "fm", "gp", "pm"): r, m, s, e = line(a, "no"); ok[a] = worth(r, s, e); keep[a] = dict(pairs=r, both=m, sets=dict(zip(SIX, s)), spain=e, worth=bool(ok[a])); print("     ", "WORTH" if ok[a] else "not worth it")
    for a in ("gm", "fm"): line(a, "now")
    h = [line(a, b)[:2] for a, b in (("gm", "gp"), ("fm", "pm"))]; line("gm", "fm"); line("no", "now")
    fresh = [mean(less("no", "now", [p], ["fresh"])) for p in MAIN]; side = [mean(less("no", "now", [p], SIX[:5])) for p in SIDE]; am = less("no", "now", MAIN, SIX[1:5], 2); amounts = [*(d for d, _ in am.values()), sp("no", "now", MAIN)[0]]; z = spare(fresh, side, amounts)
    print("NO - NOW  fresh", "  ".join(f"pair {p} {d:+.2f}+-{e:.2f}" for p, (d, e) in zip(MAIN, fresh)), " five sets", "  ".join(f"pair {p} {d:+.2f}+-{e:.2f}" for p, (d, e) in zip(SIDE, side)), " amounts", "  ".join(f"{g} {d:+.2f}" for g, d in zip((*am, "Spain"), amounts)), " ", "SPARE" if z else "not spare")
    for p in READ: print(f"THE 68 SPANISH RECEIPTS, pair {p}, against no"); C.table(E[p], arms(p), "no")
    a, d = answer(ok["gm"], ok["fm"], z), helps(h); json.dump(dict(answer=a, diffusion=d, arms=keep, fresh=fresh, side=side, amounts=amounts, bars=json.load(open(ROOT / "nofix_bar.json"))), open(ROOT / f"{OUT}table.json", "w"), indent=1); print("\nANSWER", a, "|", d); print("SHOWDONE")


def check():
    assert worth([(.3, .09), (.4, .1)], [0, -.3], (0, 0)) and not worth([(.3, .11), (.4, .1)], [0], (0, 0)) and not worth([(.4, .1)] * 2, [-.31], (0, 0)) and not worth([(.4, .1)] * 2, [0], (-.6, 0)) and not worth([(.4, .1)] * 2, [0], (0, -.4))
    assert spare([(.3, .09)] * 2, [(.1, .03)] * 2, [-.5]) and not spare([(.29, .01), (.4, .1)], [(.1, .03)] * 2, [0]) and not spare([(.3, .09)] * 2, [(.1, .04), (.1, .03)], [0]) and not spare([(.3, .09)] * 2, [(.1, .03)] * 2, [-.51])
    assert answer(1, 1, 1) == "WORTH gm" and answer(0, 1, 1) == "WORTH fm" and answer(0, 0, 1) == "SPARE" and answer(0, 0, 0) == "THE CORRECTOR STAYS"
    assert helps([([(.1, .1)] * 2, (.3, .09))] * 2) == "DIFFUSION HELPS" and helps([([(.1, .1)] * 2, (.3, .1)), ([(-.1, .1), (.5, .1)], (.3, .1))]) != "DIFFUSION HELPS"
    from data import D
    assert all((D / f"slots_fxr{p}_{s}.pt").exists() for p in MAIN for s in ("synth", "gen", "sroie", "sroie_photo", *X.MORE)) and all((ROOT / f"onnx/{r}_q8.onnx").exists() for v in READ.values() for r in v)
    from realshake import files
    n = len(files("train")); I = [set(range(s, n, 3)) for s in range(3)]; assert not I[0] & I[2] and not I[1] & I[2]; print("fresh pictures", len(I[2])); print("CHECKDONE")


def steps(): return [("v69_check", "check", "CHECKDONE"), ("v69_prep", "prep", "PREPDONE"), ("v69_pick", "pick", "PICKDONE"), *((f"fx_{n}", f"train {n}", "DONE") for n in TRAIN), ("v69_finish", "finish", "FINISHDONE"), *((f"v69_read_{p}", f"read {p}", "READDONE") for p in READ), ("v69_show", "show", "SHOWDONE"), ("v69_ms", "ms", "MSDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v69.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v69_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 15: end.write_text(f"V69FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | dict(PYTHONIOENCODING="utf-8") | (dict(OMP_NUM_THREADS="1") if cmd[:4] in ("read", "pick") else {})
        with open(ROOT / f"{log}.log", "w", encoding="utf-8") as f: r = subprocess.run(PY + ["research/readers/nofix.py", *cmd.split()], cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V69FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V69DONE\n"); out(f"V69DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, c) for l, c, x in steps()]
    elif w in ("train", "read"): dict(train=train, read=read)[w](sys.argv[2])
    else: dict(go=go, check=check, prep=prep, pick=pick, finish=finish, ms=ms, show=show)[w]()
