"""H162, queue v66. Second and last attempt at the letters many-ocr cannot write (letters.py, v65): the reader is not touched, a small piece beside it learns only the 41 new letters.
  python tools/run.py side go        everything in order; done steps are skipped. Ends with v66_all.log = V66DONE or V66FAIL and the step
  python tools/run.py side smoke | build | train NAME | read | show

WHY     v65 taught the whole reader and read 320 and 316 of 356 pounds (the 19: none), but it printed 11 pounds where there are none (limit 10) and lost 0.71+-0.30 on the worn receipts. Looked at afterwards
        (letters_why.py): several of the false pounds are dollars.
HOW     the reader of the 19 is frozen. Beside it, a piece of 57,000 weights looks at the same features (544 per frame) and answers only for the new letters. A frame changes only where a new letter has
        probability .5 or more against everything else; in every other frame, and in every line with no such frame, the reading is that of the 19, number by number.
        It studies the lines of v65 (sg x3, and sn: the same with twins) plus sq: 40,000 drawn lines of amounts with the pound changed for a dollar (x3). 2 million views, rate 2e-3.
ARMS    two births; the names are those of letters.py so that its comparison is used as it is
  al_11, al_12    cm_11 and cm_12 with the piece beside them
  an_11, an_12    THE CONTROL: cm_11 (many-ocr-19 itself, so an_11 = now) and cm_12 alone

Written on 1-1-2027 after reading v65 and before drawing, training or reading any of this. The criterion and its limits are those of v65 without a change (letters.verdict):
WORKS      half of the pounds or more with each birth, and no more than 10 printed, per birth, in the 423 pictures where the label has none
HARMLESS   al - an (mean) and al_11 - now: words not under -0.3 in any of the five sets; in the 68 Spanish receipts amounts not under -0.5, words not under -0.3, accented words not under 97 %
ANSWER     ADOPT if both; COSTS if it works and harms; NOT BETTER if it does not work. Whatever comes out, the idea is closed: two attempts.
Limits to say: these pictures were already read once by v65 and the dollars were added after looking at its errors, so a yes here is worth less than a yes at first sight: it needs the exam.
Accents are only measured on drawn lines. Validation only; the exam is not opened, nothing is published, the package is not changed."""
import json, os, random, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

import letters as L
from data import CHARS, D, NCLS
from stack import PY, ROOT, done

OUT = "results_v66"; NM = len(L.MORE); NEW = ("al_11", "al_12"); OFF = -30.; first_text = L.text


# ---------------------------------------------------------------- drawn dollars
def dollar_job(a):
    def text(r, docs):
        while "£" not in "".join(c := first_text(r, docs)): pass
        return c
    L.text = text; L.TWIN = {**L.TWIN, "£": "$"}; return L.job(a)


def build(n=40000, k=500):
    import long
    from multiprocessing import Pool
    from PIL import Image
    from data import corpus
    docs = corpus(); r = random.Random(7); r.shuffle(docs); cut = len(docs) // 10
    with Pool(10) as p: G, _ = L.faces(p); o = [list(v) for v in zip(*p.map(dollar_job, [(163 * 10 ** 6 + 10 * i, k, docs[cut:], G) for i in range(n // k)], chunksize=1))]
    T = [t.replace("£", "$") for t in sum(o[4], [])]; T = [L.plain(t) for t in T]; X, W = np.concatenate(o[1]), np.concatenate(o[3]); assert all(c in CHARS and "$" in t for t in T for c in t)
    np.savez(D / "sq.npz", X=X, W=W, Y=L.coded(T), L=np.array([len(t) for t in T], np.uint8)); long.packs(["sq"]); Image.fromarray(X[:60].reshape(-1, X.shape[2])).save(ROOT / "side_sample.png"); print(T[:30]); print("BUILDDONE")


# ---------------------------------------------------------------- the piece
def piece(d, w=96):
    import torch
    from torch import nn

    class Piece(nn.Module):
        def __init__(s):
            super().__init__(); s.register_buffer("m", torch.zeros(d)); s.register_buffer("v", torch.ones(d)); s.a = nn.Linear(d, w); s.c = nn.Conv1d(w, w, 7, padding=3, groups=w); s.o = nn.Linear(w, NM); nn.init.zeros_(s.o.weight); nn.init.constant_(s.o.bias, -6.)

        def forward(s, h): x = s.a((h - s.m) / s.v).relu(); return s.o((x + s.c(x.transpose(1, 2)).transpose(1, 2)).relu())
    return Piece()


def train(name, views=2e6, bs=256, lr=2e-3):
    import math, torch
    import torch.nn.functional as F
    from concurrent.futures import ThreadPoolExecutor
    import comma_train as C
    from long import Store, merge
    from model import READERS, Reader
    from nearby import around
    from train import augment
    from train2 import CK, dev
    s = int(name[-2:]); S = Store(f"{C.SRC},cma,sg*3,sn,sq*3", {"coru"}); B = S.B[S.at]; torch.manual_seed(s); torch.backends.cudnn.benchmark = False
    net = Reader(**READERS["far2"]).to(dev); net.load_state_dict(torch.load(CK / f"cm_{s}.pt")); net.eval(); [p.requires_grad_(False) for p in net.parameters()]; P = piece(net.d).to(dev)
    opt = torch.optim.AdamW(P.parameters(), lr, weight_decay=.02); pool = ThreadPoolExecutor(3); step = seen = ep = 0; t0 = time.time(); tot = 0.; print(json.dumps(dict(init=f"cm_{s}.pt", piece=sum(p.numel() for p in P.parameters()), lines=len(S.at), views=views)), flush=True)
    while seen < views:
        r = np.random.default_rng([s, ep]); ep += 1; bat = []
        for b in np.unique(B): i = r.permutation(np.flatnonzero(B == b)); bat += [(int(b), i[j:j + bs]) for j in range(0, len(i) - bs + 1, bs)]
        order = r.permutation(len(bat)); get = lambda q: S.batch(bat[order[q]][0], S.at[bat[order[q]][1]]); Q = {}
        for q in range(len(bat)):
            for u in range(q, min(q + 6, len(bat))):
                if u not in Q: Q[u] = pool.submit(get, u)
            i = torch.from_numpy(S.at[bat[order[q]][1]]).to(dev); l = S.L[i]
            with torch.no_grad(), torch.autocast("cuda", torch.float16): h, lg = net(augment(around(Q.pop(q).result().to(dev, non_blocking=True), True)))
            h, lg = h.float(), lg.float()
            if step < 50:                                                                            # the scale of the features, from the first 50 batches; nothing is learned yet
                v, m = torch.var_mean(h.flatten(0, 1), 0); k = step / (step + 1); P.m.lerp_(m, 1 - k); P.v.copy_(((P.v ** 2).lerp(v, 1 - k)).sqrt().clamp(min=1e-3)); step += 1; continue
            for g in opt.param_groups: g["lr"] = lr * min(1, (step - 49) / 300) * (.5 + .5 * math.cos(math.pi * min(1, seen / views))) + 1e-6
            lp = merge(torch.cat([lg, P(h)], -1).log_softmax(-1).transpose(0, 1), S.bl[i][None]); loss = (F.ctc_loss(lp, S.Y[i], torch.full_like(l, lp.shape[0]), l, reduction="none", zero_infinity=True) / l).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P.parameters(), 2.); opt.step(); step += 1; seen += len(i); tot += loss.detach()
            if step % 1000 == 0: print(f"step {step} seen {seen / 1e6:.2f} M loss {tot.item() / 1000:.4f} {time.time() - t0:.0f}s", flush=True); tot = 0.
            if seen >= views: break
    P.eval().cpu(); torch.save(P.state_dict(), CK / f"side_{s}.pt"); put(P, net.d, s); print("DONE")


def put(P, d, s):
    import torch
    torch.onnx.export(P, (torch.zeros(1, 64, d),), str(ROOT / f"onnx/side_{s}.onnx"), input_names=["h"], output_names=["s"], dynamic_axes={"h": {1: "t"}, "s": {1: "t"}}, opset_version=17, dynamo=False)


# ---------------------------------------------------------------- reading
class Beside:
    """a session that answers as the frozen reader, with the new letters behind: off, but in the frames where one of them has half the probability or more"""
    def __init__(s, net, f):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; s.net = net; s.side = ort.InferenceSession(str(f), o, providers=["CPUExecutionProvider"])

    def run(s, names, d):
        h, l = s.net.run(["h", "lg"], d); q = s.side.run(None, {"h": h})[0]; m = np.maximum(l.max(-1), q.max(-1))[..., None]; on = np.exp(q - m).max(-1) / (np.exp(l - m).sum(-1) + np.exp(q - m).sum(-1)) >= .5
        o = np.concatenate([l, np.where(on[..., None], q, l.max(-1, keepdims=True) + OFF)], -1); return [o] if names == ["lg"] else [h, o]


def reader(k, tag="v66"):
    from many_ocr import Reader
    s = k[-2:]; r = Reader("fast", **(dict(models=ROOT / "models_x/v63_cm_12") if s == "12" else {}))
    if k[:2] == "al": r.m[0].r = Beside(r.m[0].r, ROOT / f"onnx/side_{s}.onnx"); L.wide(r)
    return r


def es_job(a): L.reader = reader; return L.es_job(a)
def wild_job(a): L.reader = reader; return L.wild_job(a)
def page_job(a): L.reader = reader; return L.page_job(a)
def more_job(a): L.reader = reader; return L.more_job(a)


def drawn():
    import onnxruntime as ort
    from bench_real import prep
    from many_ocr import engine as E
    z = np.load(D / "sg_test.npz"); o = {}
    for n in NEW:
        s = Beside(ort.InferenceSession(str(ROOT / f"onnx/cm_{n[-2:]}_q8.onnx"), providers=["CPUExecutionProvider"]), ROOT / f"onnx/side_{n[-2:]}.onnx"); c = {x: [0, 0, 0] for x in L.MORE}; ok = 0
        for x, w, t in zip(z["X"], z["W"], map(str, z["T"])):
            g = "".join(L.ALL[q[0] - 1] for q in E.runs(s.run(["lg"], {"x": prep(x[:, :w])})[0][0].argmax(-1))); ok += g.strip() == t
            for q in (set(t) | set(g)) & set(L.MORE): a, b = t.count(q), g.count(q); c[q][0] += min(a, b); c[q][1] += a; c[q][2] += max(0, b - a)
        o[n] = dict(lines=100 * ok / len(z["T"]), letters=c)
    json.dump(o, open(ROOT / f"{OUT}_drawn.json", "w", encoding="utf-8"), ensure_ascii=False)


def read(): L.OUT = OUT; L.es_job, L.wild_job, L.page_job, L.more_job, L.drawn = es_job, wild_job, page_job, more_job, drawn; L.read()


def show():
    L.OUT = OUT; print("al = the 19 with the piece beside it; an = the same reader alone (an_11 = now)"); L.show(OUT)
    R = [x for f in ("wild", "pack", "more") for x in L_json(f)]; f = lambda a, b: sum(x["read"][a] != x["read"][b] for x in R); print("pages that change at all:", {a: f(a, b) for a, b in (("al_11", "an_11"), ("al_12", "an_12"))}, "of", len(R))


def L_json(f): return json.loads((ROOT / f"{OUT}_{f}.json").read_text(encoding="utf-8"))


def smoke():
    """a piece that says nothing must leave every line as the 19 writes it, text and confidence; one that always shouts must change them. Prints no score"""
    import torch
    from realshake import files, picture
    global reader
    assert NCLS == len(CHARS) + 1 and L.CODE[L.MORE[0]] == NCLS
    F = files("train")
    for s in (11, 12):
        assert (ROOT / f"models_x/v63_cm_12/read_e.onnx").read_bytes() == (ROOT / "onnx/cm_12_q8.onnx").read_bytes() and (ROOT / "many_ocr/models/read_e.onnx").read_bytes() == (ROOT / "onnx/cm_11_q8.onnx").read_bytes()
        f = ROOT / f"onnx/side_{s}.onnx"; assert not f.exists(), "already trained"
        for bias in (-6., 60.):
            P = piece(544).eval(); P.o.bias.data[0] = bias; put(P, 544, s); a, b = reader(f"al_{s}"), reader(f"an_{s}"); n = bad = 0
            for i in range(1, 40, 3): im = picture(F[i][0]); x, y = ([(l.text, l.row, l.confidence) for l in r.read(im).lines] for r in (a, b)); n += len(y); bad += len(x) != len(y) or any(u[:2] != v[:2] or abs(u[2] - v[2]) > 1e-4 for u, v in zip(x, y))
            print(s, bias, "lines", n, "pictures that differ", bad); assert (bad == 0) == (bias < 0)
        f.unlink()
    print("SMOKEDONE")


def go():
    import msvcrt
    lock = open(ROOT / "v66.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already working"); sys.exit(2)
    end = ROOT / "v66_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START"); one = dict(OMP_NUM_THREADS="1")
    for log, cmd, env, word in (("v66_smoke", ["smoke"], {}, "SMOKEDONE"), ("v66_build", ["build"], {}, "BUILDDONE"), ("v66_side_11", ["train", "side_11"], {}, "DONE"), ("v66_side_12", ["train", "side_12"], {}, "DONE"), ("v66_read", ["read"], one, "READDONE"), ("v66_show", ["show"], {}, "SHOWDONE")):
        if done(log, word): continue
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_", "ROUTE_", "LETTERS_"))} | env | dict(PYTHONIOENCODING="utf-8")
        with open(ROOT / f"{log}.log", "w", encoding="utf-8") as f: r = subprocess.run(PY + ["research/readers/side.py"] + cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V66FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V66DONE\n"); out(f"V66DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "train": train(sys.argv[2])
    else: dict(go=go, build=build, read=read, show=show, smoke=smoke)[w]()
