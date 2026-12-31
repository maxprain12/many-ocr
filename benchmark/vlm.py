"""H151, queue v59. An open vision-language model against many-ocr-18 and PP-OCRv6 small, on the same receipts. Asked by the owner on 30-12.
  python tools/run.py vlm go        waits for V58DONE (never touches v57 or v58), then everything in order; done steps are skipped. Ends with v59_all.log = V59DONE or V59FAIL
  python tools/run.py vlm plan      the steps and which are done
  python tools/run.py vlm smoke     the code with a toy model without the card; prints no score
  python tools/run.py vlm show      the comparison (only once everything is read)

THE MODEL  PaddleOCR-VL-1.6 (0.96 thousand million weights), revision 806a2faf97cd, Apache 2.0 (its LICENSE file read, 30-12). The newest of the family the owner named; it fits in 6 GB.
  Runs here with transformers' own code (nothing of the model's repository is executed), offline: no picture leaves this computer. Nothing is paid.
  ocr    their prompt "OCR:" on the whole picture, 1280 patches of 28 px, as in their card
  spot   their prompt "Spotting:" on the whole picture, 2048 patches and small pictures doubled, as in their card
  Their full product also cuts the page with a layout detector first. NOT done here: say so with the result.
RIVALS  many-ocr-18 (the package, fast mode) and PP-OCRv6 small (RapidOCR, factory settings, no angle classifier, as in every table of ours)

PICTURES, validation only, the exam is not opened: SROIE (60 pages) and CORD (100) of pages("val"), srd (193 photographs). CORD 800 afterwards, as a second look at CORD with less noise.
Written before looking (30-12, before the model had read anything).
  words     F1 of exact words, order ignored (field.py); SROIE without capitals, as always
  amounts   the same, only words with two decimals (field.MONEY). CORD writes its amounts with thousands and no decimals, so there: words of three or more figures
  loose     F1 with only letters and figures, no capitals or accents: takes away the habits of writing of each reader. Shown beside, does not decide
  invented  of the written words of four or more letters or figures, the share with less than 60 % of it anywhere in the labels or in what the other two readers wrote (CORD leaves
            printed words out of its labels, so the labels alone would accuse the innocent). And amounts whose figures are nowhere in labels or other readers. Same rule for the three
  repeated  share of the same words written more times than the labels and than each of the other two wrote them (loops)
  letters   the pages of ppbench.py "invent": one letter changed in every word. Share of words where the real word was written instead of the printed one
  runaway   pages that stop only at the limit of tokens
  time      median per page, one page at a time, machine idle. many-ocr-18 and small on one pinned core. The VLM on the card (RTX 2060) AND on the same single core, on 9 pages
HEADLINE of the VLM: of ocr and spot, the one with the better mean F1 over SROIE, CORD and srd. This leans the VLM's way; both are shown.
AHEAD in a set: 2 standard errors, paired bootstrap over receipts. AHEAD overall: the mean of the three sets at 2 errors. Otherwise "no clear difference". Nothing is chosen for many-ocr here.
NUMBERS: 16 bits if on 12 photographs its text agrees with 32 bits in 99 % of the letters, else 32 bits (this card has no native bfloat16).
CACHE (31-12, added after the step bits and before any page was read or scored): the model's own generation_config.json says use_cache false, so every new letter worked out the whole page again:
  10.6 s a page. That is an accident of their file and would have made the rival look slow. Now kept, if on the same 12 photographs the text agrees in 99 % of the letters with the slow way (step cache, first
  thing of read); else the slow way stays and it is said. Only the time can change.
Limits to say: PaddleOCR-VL may have studied SROIE, CORD or srd, its authors do not list everything; many-ocr trained on other pages of SROIE and was chosen on these sets;
a card and a processor core are different machines; one model is not "the big LLMs"."""
import json, os, re, shutil, subprocess, sys, time, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; MODEL = ROOT / "vlm/model"; LIBS = ROOT / "vlm/libs"; OUT = "results_v59"
ARMS = dict(ocr=("OCR:", 1280, 2048), spot=("Spotting:", 2048, 4096)); OURS, SMALL = "many-ocr-18", "PP-OCRv6 small"; SETS = ("sroie", "cord", "srd")
PY, REF = str(ROOT / ".venv/Scripts/python.exe"), str(ROOT / ".venv-ref/Scripts/python.exe")


def done(log, word):
    p = ROOT / f"{log}.log"; return p.exists() and any(l.split()[:1] == [word] for l in p.read_text(encoding="utf-8", errors="replace").splitlines())


# ---------------------------------------------------------------- pictures
def pictures(sets=SETS):
    """(set, number, picture, true words)"""
    if "sroie" in sets or "cord" in sets:
        from pages import pages
        n = Counter()
        for s, im, y in pages("val"):
            if s in sets: yield s, n[s], im, y["words"]
            n[s] += 1
    if "srd" in sets:
        from field import files, truth
        from PIL import Image, ImageOps
        for i, f in enumerate(files("srd")): yield "srd", i, np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), truth(f)
    if "cord800" in sets:
        import cordbig
        for lo in range(0, 800, 20):
            for h, (im, w, _) in enumerate(cordbig.chunk(lo)): yield "cord800", lo + h, im, w
    if "invent" in sets:
        import ppbench
        for i in range(ppbench.PAGES):
            for a in ppbench.ARMS: im, T, W0 = ppbench.page(i, a); yield f"invent {a}", i, im, [T, W0]


# ---------------------------------------------------------------- the machine
def load(sec=5.):
    import ctypes
    k = ctypes.windll.kernel32

    def t(): a = [ctypes.c_ulonglong() for _ in range(3)]; k.GetSystemTimes(*map(ctypes.byref, a)); return [v.value for v in a]
    a = t(); time.sleep(sec); b = t(); i, q, u = (y - x for x, y in zip(a, b)); return 1 - i / max(q + u, 1)


def smi(what): return int(subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def quiet(hours=3):
    calm, t0 = 0, time.time()
    while calm < 6:
        calm = calm + 1 if load() < .08 and smi("utilization.gpu") < 15 else 0
        if time.time() - t0 > hours * 3600: print("never idle"); sys.exit(1)


def pin():
    import ctypes
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; assert k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 4))


# ---------------------------------------------------------------- the model
class VLM:
    def __init__(s, bits=16, where="cuda"):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"); sys.path.append(str(LIBS))
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        c = ROOT / f"{OUT}_cache.json"; s.cache = c.exists() and json.load(open(c))["cache"]
        s.t, s.where = torch, where; s.kind = {16: torch.float16, 32: torch.float32, 160: torch.bfloat16}[bits]
        s.net = AutoModelForImageTextToText.from_pretrained(str(MODEL), dtype=s.kind, local_files_only=True, trust_remote_code=False).to(where).eval()
        s.p = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)

    def __call__(s, a, arm="ocr", limit=None):
        """-> text as the model writes it, tokens, did it run away"""
        from PIL import Image
        ask, side, most = ARMS[arm]; im = Image.fromarray(a); most = limit or most
        if arm == "spot" and max(im.size) < 1500: im = im.resize((im.width * 2, im.height * 2), Image.Resampling.LANCZOS)
        q = [dict(role="user", content=[dict(type="image", image=im), dict(type="text", text=ask)])]
        x = s.p.apply_chat_template(q, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs=dict(images_kwargs=dict(size=dict(shortest_edge=s.p.image_processor.size["shortest_edge"], longest_edge=side * 28 * 28)))).to(s.where)
        if "pixel_values" in x: x["pixel_values"] = x["pixel_values"].to(s.kind)
        with s.t.inference_mode(): o = s.net.generate(**x, max_new_tokens=most, do_sample=False, use_cache=s.cache)[0, x["input_ids"].shape[-1]:]
        return s.p.decode(o, skip_special_tokens=False), len(o), len(o) >= most


def plain(t):
    """only the marks of the model go: places, ends of cell and of row, end of text. Words stay as written"""
    return [l for l in re.sub(r"<\|[^<>|]*\|>|</?s>|<(?:fcel|ecel|lcel|ucel|xcel|nl)>", "\n", t).split("\n") if l.strip()]


def keep(f, o): f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()


def kept(name):
    p = ROOT / name; return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def bits():
    """12 photographs with 32 and with 16 bits; the truth is not looked at"""
    from rapidfuzz import fuzz
    import torch
    quiet(); P = [im for _, i, im, _ in pictures(("srd",)) if i % 16 == 5]; T = {}; assert len(P) == 12
    for b in (32, 16):
        try:
            v = VLM(b); torch.cuda.reset_peak_memory_stats(); v(P[0]); v(P[0], "spot"); t = time.time(); T[b] = ["\n".join(plain(v(im)[0])) for im in P]; print(b, "bits", round((time.time() - t) / 12, 2), "s a page, card GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True); del v
        except torch.cuda.OutOfMemoryError: print(b, "bits do not fit", flush=True); v = None
        torch.cuda.empty_cache()
    if 32 in T and 16 in T: n = [max(len(x), len(y), 1) for x, y in zip(T[32], T[16])]; g = float(np.average([fuzz.ratio(x, y) for x, y in zip(T[32], T[16])], weights=n))
    else: g = None
    pick = 16 if 32 not in T or (g is not None and g >= 99) else 32; assert pick in T and sum(map(len, T[pick])) > 1000
    json.dump(dict(agree=g, bits=pick, compared=len(T) == 2), open(ROOT / f"{OUT}_bits.json", "w")); print("agree", g, "->", pick); print("BITSDONE")


def cache(b):
    """the same 12 photographs, both prompts, with and without the memory of what was already worked out; the truth is not looked at"""
    f = ROOT / f"{OUT}_cache.json"
    if f.exists(): return
    from rapidfuzz import fuzz
    quiet(); P = [im for _, i, im, _ in pictures(("srd",)) if i % 16 == 5]; assert len(P) == 12; v = VLM(b); T = {}; S = {}
    for c in (True, False):
        v.cache = c; v(P[0]); t = time.time(); T[c] = [v(im)[0] for im in P]; S[c] = (time.time() - t) / 12
        t = time.time(); T[c] += [v(im, "spot")[0] for im in P[:4]]; print("cache", c, round(S[c], 2), "s a page ocr,", round((time.time() - t) / 4, 2), "spot", flush=True)
    g = [fuzz.ratio(x, y) for x, y in zip(T[True], T[False])]; w = [max(len(x), len(y), 1) for x, y in zip(T[True], T[False])]; a = float(np.average(g, weights=w)); print("agree", round(a, 3), "worst page", round(min(g), 2), "->", a >= 99, flush=True)
    json.dump(dict(cache=a >= 99, agree=a, worst=min(g), seconds={str(k): x for k, x in S.items()}), open(f, "w")); del v; import torch; torch.cuda.empty_cache()


def read(sets, arms):
    b = json.load(open(ROOT / f"{OUT}_bits.json"))["bits"]; cache(b); f0 = f"{OUT}_vlm.jsonl"; have = {(r["set"], r["i"], r["arm"]) for r in kept(f0)}; quiet(); v = VLM(b); n = 0
    with open(ROOT / f0, "a", encoding="utf-8") as f:
        for k, (s, i, im, _) in enumerate(pictures(sets)):
            for a in arms:
                if (s, i, a) in have: continue
                if not n: v(im, a)                                                                       # the first call is slow: not timed
                t = time.perf_counter(); x, m, far = v(im, a); keep(f, dict(set=s, i=i, arm=a, ms=1000 * (time.perf_counter() - t), tokens=m, runaway=far, raw=x)); n += 1
            if k % 50 == 0: print(s, i, time.strftime("%H:%M"), flush=True)
    print("VREAD", n)


def second(): read(("cord800",), (headline(),))


def core():
    """many-ocr-18 and small in turns on one core, then nothing else. Run with .venv-ref"""
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    keep_, sys.argv = sys.argv, ["x", "val"]; src = (ROOT / "benchmark/page_ref.py").read_text(encoding="utf-8").split("P = pages(split")[0]; g = {"__file__": str(ROOT / "benchmark/page_ref.py"), "__name__": "x"}; exec(src, g); sys.argv = keep_
    f0 = f"{OUT}_core.jsonl"; quiet(); pin(); r = Reader("fast"); e = g["rapid"]("PPOCRV6", "SMALL", "CH"); E = {OURS: lambda a: [l.text for l in r.read(a).lines], SMALL: lambda a: e(a)[0]}; have = {(o["set"], o["i"]) for o in kept(f0)}; warm = True
    with open(ROOT / f0, "a", encoding="utf-8") as f:
        for s, i, im, _ in pictures():
            if (s, i) in have: continue
            if warm: [q(im) for q in E.values()]; warm = False
            o = dict(set=s, i=i, read={}, ms={})
            for n, q in E.items(): t = time.perf_counter(); o["read"][n] = q(im); o["ms"][n] = 1000 * (time.perf_counter() - t)
            keep(f, o)
    print("load after", round(load(), 2)); print("COREDONE")


def alone():
    """the VLM on the same single core, 3 pages of each set"""
    import torch
    quiet(); pin(); torch.set_num_threads(1); v = VLM(32, "cpu"); f0 = f"{OUT}_alone.jsonl"; have = {(o["set"], o["i"]) for o in kept(f0)}; want = dict(sroie=(10, 30, 50), cord=(16, 50, 83), srd=(32, 96, 160))
    with open(ROOT / f0, "a", encoding="utf-8") as f:
        for s, i, im, _ in pictures():
            if i in want[s] and (s, i) not in have: t = time.perf_counter(); x, m, far = v(im); keep(f, dict(set=s, i=i, ms=1000 * (time.perf_counter() - t), tokens=m, runaway=far)); print(s, i, m, round(time.perf_counter() - t), "s", flush=True)
    print("ALONEDONE")


# ---------------------------------------------------------------- measures
FIG = re.compile(r"^(?=(?:\D*\d){3})[^\w]*(?:rp\.?)?[\d.,]+[^\w]*$", re.I)


def bare(w): return "".join(c for c in unicodedata.normalize("NFKD", w).casefold() if c.isalnum())


def big4(v): return [b for x in v if len(b := bare(x)) >= 4]


def table(R):
    """R = [(set, true words, {reader: lines})] of ONE set -> {reader: dict(words, amounts, loose: counts per page; odd, sum: invented and written; money the same)}"""
    from field import MONEY, score
    from rapidfuzz import fuzz
    up = (lambda x: [w.upper() for w in x]) if R[0][0] == "sroie" else (lambda x: list(x)); cord = R[0][0].startswith("cord"); W = [up(r[1]) for r in R]; O = {}
    for n in R[0][2]:
        T = [up(r[2][n]) for r in R]; o = dict(words=score(W, T), amounts=score(W, T, FIG if cord else MONEY), loose=score([[b for w in x if (b := bare(w))] for x in W], [[" ".join(b for w in " ".join(x).split() if (b := bare(w)))] for x in T])); I = np.zeros((len(R), 5))
        for k, (_, w, d) in enumerate(R):
            seen = [w] + [" ".join(v).split() for m, v in d.items() if m != n]; big = "".join(bare(x) for x in w), *("".join(bare(x) for x in v) for v in seen[1:]); figs = {re.sub(r"\D", "", x) for v in seen for x in v} | {""}
            count = [Counter(big4(v)) for v in seen]; mine = Counter(big4(" ".join(d[n]).split())); I[k, 4] = sum(max(0, c - max(1, *(q[b] for q in count))) for b, c in mine.items())
            for x in " ".join(d[n]).split():
                b = bare(x)
                if len(b) >= 4: I[k, 1] += 1; I[k, 0] += max(fuzz.partial_ratio(b, z) if len(z) >= len(b) else 0 for z in big) < 60
                if (FIG if cord else MONEY).match(x): I[k, 3] += 1; I[k, 2] += re.sub(r"\D", "", x) not in figs
        o["odd"] = I; O[n] = o
    return O


def rows(sets):
    """one list per set; only pages every reader has"""
    V = {}
    for r in kept(f"{OUT}_vlm.jsonl"): V.setdefault((r["set"], r["i"]), {})[r["arm"]] = plain(r["raw"])
    C = {(r["set"], r["i"]): r["read"] for r in kept(f"{OUT}_core.jsonl")}; O = {}
    if "cord800" in sets:
        T800 = []; A = [r["read"]["f18"] for r in json.load(open(ROOT / "results_v58pack.json", encoding="utf-8")) if r["how"] == "cord800" and T800.append(r["words"]) is None]; B = json.load(open(ROOT / "results_cordbig_ref.json", encoding="utf-8")); assert len(A) == len(B) == 800
        C |= {("cord800", i): {OURS: a, SMALL: b[SMALL]} for i, (a, b) in enumerate(zip(A, B))}
    for s, i, _, w in pictures(sets): assert s != "cord800" or T800[i] == w; O.setdefault(s, []).append((s, w, C[s, i] | V[s, i]))
    return O


def headline():
    from field import f1
    O = rows(SETS); m = {a: float(np.mean([f1(table([(s, w, {a: d[a]}) for s, w, d in R])[a]["words"]) for R in O.values()])) for a in ARMS}; return max(m, key=m.get)


def show():
    from field import f1
    import ppbench
    h = headline(); O = rows(SETS) | rows(("cord800",)); res = dict(headline=h, sets={}); B = {}; print("headline of the VLM:", h)
    for j, (s, R) in enumerate(O.items()):
        arms = [a for a in ARMS if all(a in d for _, _, d in R)]
        X = table([(q, w, {OURS: d[OURS], SMALL: d[SMALL], "vlm": d[h]}) for q, w, d in R])
        for a in arms:
            if a != h: X["vlm other"] = table([(q, w, {OURS: d[OURS], SMALL: d[SMALL], "vlm": d[a]}) for q, w, d in R])["vlm"]
        b = np.random.default_rng(j).integers(0, len(R), (4000, len(R))); res["sets"][s] = r = dict(pages=len(R)); print(f"\n{s} ({len(R)} pages)")
        for n, v in X.items():
            q = {k: float(f1(v[k])) for k in ("words", "amounts", "loose")}; q["error"] = {k: [float(f1(v[k]) - f1(X[OURS][k])), float((f1(v[k], b) - f1(X[OURS][k], b)).std())] for k in ("words", "amounts", "loose")}; i = v["odd"]; share = lambda z, u=0: 100 * z[..., u].sum(-1) / np.maximum(z[..., u + 1].sum(-1), 1)
            q["invented"] = float(share(i)); q["invented_error"] = [float(share(i) - share(X[OURS]["odd"])), float((share(i[b]) - share(X[OURS]["odd"][b])).std())]; q["invented_words_page"] = float(i[:, 0].mean()); q["repeated"] = float(100 * i[:, 4].sum() / max(i[:, 1].sum(), 1)); q["odd_amounts"] = float(share(i, 2)); q["written_amounts"] = int(i[:, 3].sum()); r[n] = q
            print(f"  {n:16s} words {q['words']:.2f} ({q['error']['words'][0]:+.2f}+-{q['error']['words'][1]:.2f})  amounts {q['amounts']:.2f} ({q['error']['amounts'][0]:+.2f}+-{q['error']['amounts'][1]:.2f})  loose {q['loose']:.2f} ({q['error']['loose'][0]:+.2f}+-{q['error']['loose'][1]:.2f})  invented {q['invented']:.2f} % ({q['invented_error'][0]:+.2f}+-{q['invented_error'][1]:.2f}), {q['invented_words_page']:.2f} a page; repeated {q['repeated']:.2f} %; amounts from nowhere {q['odd_amounts']:.2f} % of {q['written_amounts']}")
        B[s] = {n: f1(v["words"], b) for n, v in X.items()}
    res["mean"] = {}
    for n in (SMALL, "vlm", "vlm other"): d = float(np.mean([res["sets"][s][n]["words"] - res["sets"][s][OURS]["words"] for s in SETS])); e = float(np.mean([B[s][n] - B[s][OURS] for s in SETS], 0).std()); res["mean"][n] = [d, e]; print(f"\nMEAN of the three sets, {n} - {OURS}: {d:+.2f}+-{e:.2f}  ", ("AHEAD of " if d > 0 else "BEHIND ") + OURS if abs(d) >= 2 * e else "no clear difference")
    V = kept(f"{OUT}_vlm.jsonl"); C = kept(f"{OUT}_core.jsonl"); A = kept(f"{OUT}_alone.jsonl"); res["ms"] = {}; print()
    for s in (*SETS, "all"):
        ok = lambda r: r["set"] == s or (s == "all" and r["set"] in SETS); t = {n: [r["ms"][n] for r in C if ok(r)] for n in (OURS, SMALL)} | {f"vlm {a}, card": [r["ms"] for r in V if ok(r) and r["arm"] == a] for a in ARMS} | {"vlm ocr, one core": [r["ms"] for r in A if ok(r)]}
        res["ms"][s] = {n: [float(np.median(v)), float(np.quantile(v, .9)), len(v)] for n, v in t.items()}; print("seconds a page", s, {n: f"{v[0] / 1000:.2f} (p90 {v[1] / 1000:.2f}, {v[2]})" for n, v in res["ms"][s].items()})
    res["runaway"] = {a: [sum(r["runaway"] for r in V if r["arm"] == a and r["set"] in (*SETS, "cord800")), sum(r["arm"] == a and r["set"] in (*SETS, "cord800") for r in V)] for a in ARMS}; print("runaway pages", res["runaway"])
    res["letters"] = letters(V, h); res["bits"] = json.load(open(ROOT / f"{OUT}_bits.json")); json.dump(res, open(ROOT / f"{OUT}_table.json", "w"), indent=1); print("SHOWDONE")


def letters(V, h):
    """ppbench "invent": the rows of the VLM have no place, so every printed line takes the written line nearest to it or to the real words, whichever is nearer"""
    from rapidfuzz import fuzz
    import ppbench
    T = {(s.split()[1], i): w for s, i, _, w in pictures(("invent",))}; J = {("vlm", r["set"].split()[1], r["i"]): plain(r["raw"]) for r in V if r["set"].startswith("invent") and r["arm"] == h}; Q = {}
    for f in ROOT.glob("ppbench_*.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["key"][0] == "invent" and r["key"][1] in (OURS, "small"):
                g = {}
                for y, x0, t in r["got"]: g.setdefault(int(round((y - 47) / 52)), []).append((x0, t))
                J[r["key"][1], r["key"][3], r["key"][2]] = [" ".join(t for _, t in sorted(v)) for _, v in sorted(g.items())]
    sq = lambda t: "".join(t.split())
    for n in (OURS, "small", "vlm"):
        d = {}
        for a in ppbench.ARMS:
            good = guess = lines = 0
            for i in range(ppbench.PAGES):
                L = [sq(x) for x in J.get((n, a, i), [])] or [""]; want, real = T[a, i]
                for t, z in zip(want, real): c, k = "".join(t), "".join(z); g = max(L, key=lambda x: max(fuzz.ratio(x, c), fuzz.ratio(x, k))); lines += 1; good += g == c; guess += sum(q in g and p not in g for q, p in zip(z, t)) if a == "changed" else 0
            d[a] = 100 * good / lines
            if a == "changed": d["guessed"] = 100 * guess / (3 * lines)
        Q[n] = d; print("letters", n, {k: round(v, 2) for k, v in d.items()})
    return Q


# ---------------------------------------------------------------- trial and queue
def smoke():
    """before the queue: a toy of the same family (one layer, dice for weights), so that it fits beside a training. Everything but the weights is the real thing: pictures, prompt, writing, cleaning"""
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1"); sys.path.append(str(LIBS))
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    torch.set_num_threads(1); c = AutoConfig.from_pretrained(str(MODEL), local_files_only=True); T, V = c.text_config, c.vision_config; T.num_hidden_layers = V.num_hidden_layers = 1
    if getattr(T, "layer_types", None): T.layer_types = T.layer_types[:1]
    for q in (T, V): q.intermediate_size = 64
    v = VLM.__new__(VLM); v.cache = True; v.t, v.where, v.kind = torch, "cpu", torch.bfloat16; torch.set_default_dtype(torch.bfloat16); v.net = AutoModelForImageTextToText.from_config(c).eval(); torch.set_default_dtype(torch.float32)
    v.p = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True); im = next(pictures(("srd",)))[2]; print("toy", round(sum(p.numel() for p in v.net.parameters()) / 1e6), "M, picture", im.shape, flush=True)
    for a in ARMS: x, m, far = v(im[::4, ::4].copy(), a, 12); assert m <= 12; print(a, m, far, ascii(x)[:200], len(plain(x)), flush=True)
    assert plain("AB 1<|LOC_3|><|LOC_4|>C<nl>D</s>") == ["AB 1", "C", "D"]; x = v.p.tokenizer("Total 12.50 $ <fcel>7,000<nl>")["input_ids"]; print(plain(v.p.decode(x, skip_special_tokens=False)))
    G = ask_size(v, im.repeat(3, 0).repeat(3, 1)); print("size of the prompt, big picture", G); assert all(.8 * k < g[0][0][1] * g[0][0][2] / 4 <= k for g, k in ((G["ocr"], 1280), (G["spot"], 2048))); print("SMOKEDONE")


def ask_size(v, im):
    """how big the model sees a photograph in each arm: the limit of patches must be taking effect"""
    from PIL import Image
    o = {}
    for a, (ask, side, _) in ARMS.items():
        x = v.p.apply_chat_template([dict(role="user", content=[dict(type="image", image=Image.fromarray(im)), dict(type="text", text=ask)])], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs=dict(images_kwargs=dict(size=dict(shortest_edge=v.p.image_processor.size["shortest_edge"], longest_edge=side * 28 * 28))))
        o[a] = x["image_grid_thw"].tolist(), int(x["input_ids"].shape[-1]), v.p.decode(x["input_ids"][0][-8:])
    return o

def steps():
    m = lambda *a: [PY, "-W", "ignore", "-u", "benchmark/vlm.py", *a]
    return [("v59_bits", m("bits"), "BITSDONE"), ("v59_core", [REF, "-W", "ignore", "-u", "benchmark/vlm.py", "core"], "COREDONE"), ("v59_read", m("read"), "VREAD"), ("v59_invent", m("invent"), "VREAD"), ("v59_alone", m("alone"), "ALONEDONE"), ("v59_second", m("second"), "VREAD"), ("v59_show", m("show"), "SHOWDONE")]


def go():
    import msvcrt
    lock = open(ROOT / "v59.lock", "w"); out = lambda s: print(time.strftime("%d %H:%M"), s, flush=True)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: out("another copy is already waiting or working"); sys.exit(2)
    if not done("v58_all", "V58DONE"): out("waiting for V58DONE; a V57FAIL or V58FAIL has to be mended first, those queues go before")
    while not (done("v57_all", "V57DONE") and done("v58_all", "V58DONE")): time.sleep(20)
    end = ROOT / "v59_all.log"; end.unlink(missing_ok=True); t0 = time.time(); out("START")
    for log, cmd, word in steps():
        if done(log, word): continue
        if (free := shutil.disk_usage(ROOT).free / 2 ** 30) < 4: end.write_text(f"V59FAIL disk {free:.1f} GB before {log}\n"); sys.exit(1)
        t = time.time(); e = {a: b for a, b in os.environ.items() if not a.startswith(("OCR_", "SLOT_", "PBOX_", "WILD_"))} | dict(PYTHONIOENCODING="utf-8") | (dict(OMP_NUM_THREADS="1") if log in ("v59_core", "v59_alone") else {})
        with open(ROOT / f"{log}.log", "w", encoding="utf-8") as f: r = subprocess.run(cmd, cwd=ROOT, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
        if r or not done(log, word): end.write_text(f"V59FAIL {log} code {r}\n"); out(f"FAIL {log} {r}"); sys.exit(1)
        out(f"{log} {(time.time() - t) / 60:.1f} min")
    end.write_text("V59DONE\n"); out(f"V59DONE {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "plan": [print("done" if done(l, x) else "    ", l, " ".join(c[4:])) for l, c, x in steps()]
    elif w == "read": read(SETS, tuple(ARMS))
    elif w == "invent": read(("invent",), tuple(ARMS))
    else: dict(go=go, bits=bits, core=core, alone=alone, second=second, show=show, smoke=smoke)[w]()
