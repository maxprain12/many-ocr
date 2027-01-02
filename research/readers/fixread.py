"""H164 (closes H116), queue v68. The corrector of the fast mode, the diffusion piece of many-ocr, grew with readers that are gone. Does a new one, grown with the readers of today, read better?
  python tools/run.py fixread go        everything in order; done steps are skipped. Ends with v68_all.log = V68DONE or V68FAIL and the step
  python tools/run.py fixread plan | slots SET | train NAME | finish | read 11|12 | show

WHY     where the readers doubt a letter, a small network looks at their features and decides. The one in the package (pb_diff_s0, 23-12) learned from the features of pb_10 and pb_b, and from SROIE texts cut at the
        first comma (H146). Today the fast mode reads with cm_11 and gx_b: another shape of reader, 18 million lines later. Nobody has shown it their features.
PAIRS   11 = cm_11 + gx_b (many-ocr-19)      12 = cm_12 + gx_b (its twin of another seed). Each pair is compared with itself; only fix_a.onnx changes, same shape, so the same milliseconds
  now     pb_diff_s0, as published
  no      no corrector: the vote of the two readers stays. What the piece is worth today
  fl      LABELS    the recipe and the old readers of pb_diff_s0, whole SROIE texts. One network for both pairs
  fd      FEATURES  the same, grown with the readers of its pair; trained with diffusion
  fp      CONTROL   fd without diffusion: same network, lines and steps
  fm      SOURCES   fd with three more sources that the readers did study: commas in real amounts (cma), 40,000 lines of gface and 40,000 of wild (photographs)
Two seeds of each (1 and 2), 3,000 steps as pb_diff_s0.

Written on 2-1-2027 before training any of it. Validation only; the exam is not opened, nothing is published, the package is not changed.
PASSES    an arm passes if in EACH pair, mean of its two seeds, arm - now averaged over the five sets (words) is 0.3 or more and 3 errors or more; and, mean of the two pairs, no set is under -0.3, and in the
          68 Spanish receipts amounts are not under -0.5 and words not under -0.3
BETTER    fd passes: it is the candidate. fm takes its place only if it passes too and fm - fd is 2 errors or more. If fd fails and another passes, that one is named and it is ONE OF FOUR: it needs new seeds first
NOT BETTER  none passes: the corrector stays, H116 and H47 are closed
DIFFUSION HELPS  only if fd - fp is positive in both pairs and 3 errors or more in their mean. Otherwise it is said that it equals its control
Errors: paired bootstrap over pictures; they do not know about the luck of a training. Shown, deciding nothing: amounts, now - no, and the marks of mixdoc.py (its SROIE texts are still cut).
Limits to say: the two pairs share the big reader and the birth (v8_long); gen, SROIE, cma, gface and wild were studied by the readers, so there they doubt less than in a new picture; the sets have been looked at many times."""
import json, os, shutil, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

from stack import PY, ROOT, done

KEYS = ("no", "fl_1", "fl_2", "fd_1", "fd_2", "fp_1", "fp_2", "fm_1", "fm_2"); ARMS = ("now", *KEYS); PAIRS = ("11", "12"); OUT = "results_v68"
READERS = dict(old=("pb_10", "pb_b", "small"), r11=("cm_11", "gx_b", "far2"), r12=("cm_12", "gx_b", "far2")); MORE = ("cma", "gface", "wild")
TRAIN = ["fl_1", "fl_2"] + [f"{a}{p}_{s}" for p in PAIRS for a in ("fd", "fp", "fm") for s in (1, 2)]
ck = lambda key, pair: f"fx_{key}" if key[:2] == "fl" else f"fx_{key[:2]}{pair}_{key[-1]}"


# ---------------------------------------------------------------- what the corrector studies
def setup(k):
    """slots.py with the readers of k, and SROIE with its whole texts"""
    small, big, arch = READERS[k]; os.environ.update(SLOT_SMALL=small, SLOT_BIG=big, SLOT_TAG=f"_fx{k}")
    import model, slots
    slots.load_reader = lambda p, a=None: model.load_reader(p, "big" if a == "big" else arch); assert (slots.SMALL, slots.BIG, slots.TAG) == (small, big, f"_fx{k}"); return slots


def whole():
    import io
    import real
    from PIL import Image
    from sroie_full import full

    def sroie(f, lo=0, hi=None):
        F = full()["test" if "test" in f else "train"]
        for i, r in enumerate(real.rows(f)):
            if i < lo or (hi is not None and i >= hi): continue
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"); T = F[r["key"]]; assert len(T) == len(r["bboxes"])
            for t, b in zip(T, r["bboxes"]): yield i, real.crop(im, *map(int, b)), t
    real.sroie = sroie


def make_slots(k):
    import torch
    from data import CHARS, D
    S = setup(k); torch.manual_seed(5); real_ = sys.argv
    import mixdoc
    z = np.load(D / "rdocs.npz"); X, W, Y, L, doc = (z[q] for q in ("X", "W", "Y", "L", "doc")); hold = set(np.unique(doc)[-600:].tolist())
    txt = lambda Y, L, i: "".join(CHARS[c - 1] for c in Y[i, :L[i]]); cut = lambda X, W, i: torch.from_numpy(X[i:i + 1, None, :, :min(384, (int(W[i]) + 23) // 8 * 8)])
    for nm, sel in (("synth_val", lambda q: q in hold), ("synth", lambda q: q not in hold)): S.build([(int(doc[i]), cut(X, W, i), txt(Y, L, i), True) for i in range(len(L)) if sel(int(doc[i]))], nm, False, True)
    del X, z
    sys.argv = ["research/correction/slots.py", "val"]; P = S.real; z = np.load(D / "real_val.npz"); sh = z["shape"].astype(np.int64)      # the marks of mixdoc.py, as always
    for s in ("sroie", "cord"):
        left = {}; out = []
        for d, h, t, q in zip(z["doc"], map(tuple, sh), z["text"], z["src"]):
            if q == s: left[(int(d), h, str(t))] = left.get((int(d), h, str(t)), 0) + 1
        for i, x, t, im in P(s, -60, None): q = (i, tuple(im.shape), t); e = left.get(q, 0) > 0; left[q] = left.get(q, 0) - 1; out.append((i, x, t, e))
        S.build(out, f"val_{s}", s == "sroie", False)
    mixdoc.data(); sys.argv = real_
    whole(); R = [(i, x, t, False) for i, x, t, _ in P("sroie", 0, -60)]; n = sum("," in (t or "") for _, _, t, _ in R); print("SROIE lines with a comma", n, flush=True); assert n > 1000
    S.build(R, "sroie", True, False); S.build([(i, ((x + 1) * 127.5).clamp(0, 255).to(torch.uint8), t, e) for i, x, t, e in R], "sroie_photo", True, True)
    if k != "old":
        for j, n in enumerate(MORE):
            z = np.load(D / f"{n}.npz"); X, W, Y, L = (z[q] for q in "XWYL"); ix = np.sort(np.random.default_rng(j).choice(len(W), min(40000, len(W)), replace=False))
            S.build([((6 + j) * 10 ** 8 + int(i), cut(X, W, i), txt(Y, L, i).strip(), True) for i in ix], n, False, True)
    print("SLOTSDONE", k)


def train(n):
    import argparse
    a, s = n.split("_"); os.environ["SLOT_TAG"] = "_fxold" if a == "fl" else f"_fxr{a[2:]}"
    import mixdoc
    v = mixdoc.views
    if a[:2] == "fm": mixdoc.views = lambda N: v(N + list(MORE) if "synth" in N else N)
    mixdoc.train(argparse.Namespace(cmd="train", name=f"fx_{n}", mode="plain" if a[:2] == "fp" else "diffusion", units="line", seed=int(s), steps=3000, budget=26000))


# ---------------------------------------------------------------- the packs
def finish():
    import onnx
    from onnx import TensorProto as T, helper as H
    from correct import export
    base = ROOT / "many_ocr/models"; same = lambda a, b: a.read_bytes() == b.read_bytes()
    assert same(base / "read_e.onnx", ROOT / "onnx/cm_11_q8.onnx") and same(base / "big_c.onnx", ROOT / "onnx/gx_b_q8.onnx") and same(base / "fix_a.onnx", ROOT / "onnx/pb_diff_s0.onnx")
    I = [H.make_tensor_value_info(n, t, s) for n, t, s in (("state", T.INT64, [1, "t"]), ("abw", T.INT64, [1, "t", 3]), ("d", T.INT64, [1, "t"]), ("feat", T.FLOAT, [1, "t", 1264]), ("prob", T.FLOAT, [1, "t", 117]), ("prior", T.FLOAT, [1, "t", 117]))]
    m = H.make_model(H.make_graph([H.make_node("Identity", ["prior"], ["y"])], "no", I, [H.make_tensor_value_info("y", T.FLOAT, [1, "t", 117])]), opset_imports=[H.make_opsetid("", 17)]); m.ir_version = 8; onnx.save(m, str(ROOT / "onnx/fx_no.onnx"))
    for n in TRAIN: export(f"fx_{n}")
    for p in PAIRS:
        for k in ARMS:
            d = ROOT / f"models_x/v68_{p}_{k}"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
            for f, src in dict(read_e=f"cm_{p}_q8", big_c="gx_b_q8", fix_a="pb_diff_s0" if k == "now" else "fx_no" if k == "no" else ck(k, p)).items(): os.link(ROOT / f"onnx/{src}.onnx", d / f"{f}.onnx")
            os.link(base / "lines.onnx", d / "lines.onnx")
    from many_ocr import Reader
    from comma import names, shot
    x = shot(names()[0]); a, b = (Reader("fast", **q).read(x).text for q in ({}, dict(models=ROOT / "models_x/v68_11_now"))); assert a == b and a; print("the arm now reads as the package"); print("FINISHDONE")


def job(what, a):
    import comma as C
    from many_ocr import Reader
    p, a = a[0], a[1:]; C.readers = lambda K: {k: Reader("fast", models=ROOT / f"models_x/v68_{p}_{k}") for k in K}; C.keep = lambda q: [[l.text, l.row, [], []] for l in q.lines]; return getattr(C, what)(a)


def es_job(a): return job("es_job", a)
def wild_job(a): return job("wild_job", a)
def page_job(a): return job("page_job", a)


def read(p):
    import comma as C
    from blend import KINDS
    F = C.names(); Q = [("srd", i, "as it is") for i in range(0, 193, 8)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("big", i, "") for i in range(0, 800, 20)] + [("val", i, "") for i in range(0, 160, 20)]
    with Pool(8) as w:
        o = {}; [o.update(r) for r in w.imap(es_job, [(p, ARMS, F[i::16]) for i in range(16)])]; C.dump(f"{OUT}_{p}_es.json", o)
        W = [x for v in w.imap(wild_job, [(p, ARMS, i, 9) for i in range(0, 423, 9)]) for x in v]; C.dump(f"{OUT}_{p}_wild.json", W); R = [x for v in w.imap(page_job, [(p, ARMS, *j) for j in Q]) for x in v]; C.dump(f"{OUT}_{p}_pack.json", R)
    assert len(o) == 68 and len(W) == 423; print("READDONE", p, len(R))


# ---------------------------------------------------------------- the comparison
def passes(pairs, sets, spain): return all(d >= .3 and d >= 3 * e for d, e in pairs) and min(sets) >= -.3 and spain[0] >= -.5 and spain[1] >= -.3


def verdict(ok, gap):
    """ok {arm: passes}; gap = (fm - fd, its error)"""
    if ok["fd"]: return "BETTER fm" if ok["fm"] and gap[0] >= 2 * gap[1] else "BETTER fd"
    o = [a for a in ("fm", "fl", "fp") if ok[a]]; return f"ONE OF FOUR {o[0]}" if o else "NOT BETTER"


def helps(pairs, mean): return "DIFFUSION HELPS" if min(d for d, _ in pairs) > 0 and mean[0] >= 3 * mean[1] else "DIFFUSION EQUALS ITS CONTROL"


def show():
    import comma as C
    make = lambda r, a: (r[a], [l[0] for l in r[a]]); G = C.SETS; V = {p: C.five(f"{OUT}_{p}", make, ARMS) for p in PAIRS}; E = {p: C.spain({f: {a: make(r, a)[1] for a in ARMS} for f, r in C.J(f"{OUT}_{p}_es.json").items()}, ARMS) for p in PAIRS}
    for p in PAIRS: print(f"PAIR {p}, words"); [print(f"  {g:12s}", "  ".join(f"{a} {V[p][g][a][0]:.2f}" for a in ARMS)) for g in G]; print("  amounts"); [print(f"  {g:12s}", "  ".join(f"{a} {V[p][g][a][2]:.1f}" for a in ARMS)) for g in G[1:]]
    arm = lambda a: [a] if a in ARMS else [f"{a}_1", f"{a}_2"]

    def less(a, b, P):
        """{set: (difference, draws)} of the mean of the seeds, mean of the pairs P"""
        f = lambda j, x, g: np.mean([V[p][g][k][j] for p in P for k in arm(x)], 0); return {g: (float(f(0, a, g) - f(0, b, g)), f(1, a, g) - f(1, b, g)) for g in G}

    def mean(D): return float(np.mean([d for d, _ in D.values()])), float(np.mean([e for _, e in D.values()], 0).std())
    def line(a, b):
        r = [mean(less(a, b, [p])) for p in PAIRS]; D = less(a, b, PAIRS); m = mean(D); print(f"  {a} - {b:3s}  " + "  ".join(f"pair {p} {d:+.2f}+-{e:.2f}" for p, (d, e) in zip(PAIRS, r)) + f"  both {m[0]:+.2f}+-{m[1]:.2f} | " + "  ".join(f"{g} {d:+.2f}+-{e.std():.2f}" for g, (d, e) in D.items())); return r, m, [d for d, _ in D.values()]
    print("AVERAGE OF THE FIVE SETS, mean of the seeds"); ok = {}; keep = {}
    for a in ("fl", "fd", "fp", "fm"):
        r, m, s = line(a, "now"); sp = [float(np.mean([np.mean([E[p][k][w] for k in arm(a)]) - E[p]["now"][w] for p in PAIRS])) for w in ("money", "words")]; ok[a] = passes(r, s, sp); keep[a] = dict(pairs=r, both=m, sets=dict(zip(G, s)), spain=sp, passes=bool(ok[a])); print(f"      Spain amounts {sp[0]:+.2f} words {sp[1]:+.2f}   {'PASSES' if ok[a] else 'no'}")
    line("fd", "fl"); _, gap, _ = line("fm", "fd"); r, m, _ = line("fd", "fp"); n = line("now", "no")
    for p in PAIRS: print(f"THE 68 SPANISH RECEIPTS, pair {p}, against now"); C.table(E[p], ARMS, "now")
    a, h = verdict(ok, gap), helps(r, m); json.dump(dict(answer=a, diffusion=h, arms=keep, fm_fd=gap, fd_fp=dict(pairs=r, both=m), now_no=n[:2]), open(ROOT / f"{OUT}table.json", "w"), indent=1); print("\nANSWER", a, "|", h); print("SHOWDONE")


def check():
    assert passes([(.4, .1), (.3, .09)], [0, -.3], (0, 0)) and not passes([(.4, .1), (.2, .01)], [0], (0, 0)) and not passes([(.4, .2), (.4, .1)], [0], (0, 0)) and not passes([(.4, .1)] * 2, [-.31], (0, 0)) and not passes([(.4, .1)] * 2, [0], (-.6, 0)) and not passes([(.4, .1)] * 2, [0], (0, -.4))
    no = dict(fl=False, fd=False, fp=False, fm=False); assert verdict(no, (1, .1)) == "NOT BETTER" and verdict(no | dict(fd=True), (1, .1)) == "BETTER fd" and verdict(no | dict(fd=True, fm=True), (.1, .1)) == "BETTER fd" and verdict(no | dict(fd=True, fm=True), (.2, .1)) == "BETTER fm" and verdict(no | dict(fl=True, fp=True), (0, 1)) == "ONE OF FOUR fl"
    assert helps([(.1, .1), (.5, .1)], (.3, .09)) == "DIFFUSION HELPS" and helps([(-.1, .1), (.9, .1)], (.4, .1)) != "DIFFUSION HELPS" and helps([(.1, .1)] * 2, (.1, .1)) != "DIFFUSION HELPS"
    assert all((ROOT / f"ckpt/{r}.pt").exists() for v in READERS.values() for r in v[:2]); print("CHECKDONE")


def steps():
    return [("v68_check", "check", "CHECKDONE"), *((f"v68_slots_{k}", f"slots {k}", "SLOTSDONE") for k in READERS), *((f"fx_{n}", f"train {n}", "DONE") for n in TRAIN), ("v68_finish", "finish", "FINISHDONE"), *((f"v68_read_{p}", f"read {p}", "READDONE") for p in PAIRS), ("v68_show", "show", "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v68.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v68_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 15: end.write_text(f"V68FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | dict(PYTHONIOENCODING="utf-8") | (dict(OMP_NUM_THREADS="1") if cmd[:4] == "read" else {})
        with open(ROOT / f"{log}.log", "w", encoding="utf-8") as f: r = subprocess.run(PY + ["research/readers/fixread.py", *cmd.split()], cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V68FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V68DONE\n"); out(f"V68DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, c) for l, c, x in steps()]
    elif w in ("slots", "train", "read"): dict(slots=make_slots, train=train, read=read)[w](sys.argv[2])
    else: dict(go=go, finish=finish, show=show, check=check)[w]()
