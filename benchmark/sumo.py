"""H143. SumoOCR tiny against many-ocr-18 and PP-OCRv6 small on the same validation receipts. Accepted by the owner (31-12).
  python tools/run.py sumo read K N    (../sumo-ocr/venv)  one of N polite processes; appends to results_sumo_K.jsonl and skips what is done. Ends with SUMOREAD
  python tools/run.py sumo check       (.venv-ref)         are the stored readings of the other two still what the programs of today print? Ends with CHECKDONE
  python tools/run.py sumo ms          (.venv-ref)         waits until no training runs and the machine is idle, then the three in turns on one pinned core. Ends with MSDONE
  python tools/run.py sumo show        (.venv-ref)         the comparison. Ends with SHOWDONE

THE RIVAL  github.com/docsumo/sumoOCR-tiny, version 1.0.0, commit 09471fb, Apache 2.0, in an environment of its own. Factory settings: SumoOCR(threads=1), nothing else touched
  (its detector at 1280 pixels and up to 2400 on small print, pages turned back by itself, lines under 0.85 of confidence dropped). Pictures handed over as BGR arrays, as its README says.
STORED     many-ocr-18 = arm f18 of v58 (fast mode of the package). PP-OCRv6 small = RapidOCR, factory settings, no angle classifier: results_cordbig_ref, results_v59_core,
  results_field_wear2_rivals, results_gapwhy. check reads some pages again with both.

Written before SumoOCR had read any page of ours (31-12, 19:00). Validation only: the exam is not opened, nothing is published, the package is not changed, nothing is chosen for many-ocr.
  five sets  wildreceipt (423), cord800, sroie60, srd (193), wear2 (256 spoiled pictures of 64 receipts). CORD 100 is shown beside
  words      F1 of exact words, order ignored; SROIE without capitals, as always. WildReceipt has no spaces in its labels: there, share of the labels found in one printed row
             (realshake.py), the rows made by the same rule for the three
  amounts    the same F1 with only the words with two decimals (field.MONEY); in CORD, words of three or more figures (vlm.FIG). WildReceipt: share of the labelled amounts that stand
             whole in a row, no other figure touching them
  Beside, not deciding: without capitals (the way its authors score); only letters and figures; precision and recall
  errors     paired bootstrap over pictures (receipts in wear2), 4000 draws. AHEAD = 2 errors. Overall = plain mean of the five differences, sets independent
  ms         median per page, one pinned core, the three in turns, machine idle with no training alive: 33 photographs of srd, 32 of wear2, 25 of CORD, 15 of SROIE
FRONTIER   SumoOCR takes many-ocr-18 off it if it is faster and not behind overall; many-ocr-18 takes SumoOCR off it if it is faster and not behind overall; else both stay on it.
Limits to say: many-ocr-18 was chosen on these sets and studied other pages of SROIE; SumoOCR was made for documents, not only receipts, and in 15 languages; one machine, x86 (its authors time an M4)."""
import json, os, re, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT.parent / "sumo-ocr/src"
OURS, SMALL, SUMO = "many-ocr-18", "PP-OCRv6 small", "SumoOCR tiny"; WHO = (OURS, SMALL, SUMO); SETS = ("wildreceipt", "cord800", "sroie60", "srd", "wear2"); KINDS = ("shake", "blur", "half size", "third size")


def jobs():
    return [("wildreceipt", i, "") for i in range(0, 423, 9)] + [("wear2", i, h) for h in KINDS for i in range(0, 64, 8)] + [("srd", i, "as it is") for i in range(0, 193, 8)] + [("val", i, "") for i in range(0, 160, 20)] + [("cord800", i, "") for i in range(0, 800, 20)]


def pictures(s, lo, how):
    """-> key, picture (RGB), true words"""
    if s == "wildreceipt":
        import realshake as S
        for i, (f, w) in list(enumerate(S.files("train")[::3]))[lo:lo + 9]: yield f"{i}", S.picture(f), w
    elif s in ("srd", "wear2"):
        import field
        W = {f.name: field.truth(f) for f in field.files(s)}
        for f, h, im in field.pictures(s, lo, how): yield f"{f}|{h}", im, W[f]
    elif s == "val":
        from pages import pages
        for k, (g, im, y) in enumerate(pages("val")[lo:lo + 20]): yield f"{g}|{lo + k}", im, y["words"]
    else:
        import cordbig
        for k, (im, w, _) in enumerate(cordbig.chunk(lo)): yield f"{lo + k}", im, w


def engine():
    if str(SRC) not in sys.path:
        try: import sumoocr
        except ImportError: sys.path.append(str(SRC))
    from sumoocr import SumoOCR
    o = SumoOCR(threads=1); return lambda a: o(np.ascontiguousarray(a[..., ::-1]))


def kept(): return {(o["set"], o["key"]): o for f in sorted(ROOT.glob("results_sumo_[0-9].jsonl")) for o in map(json.loads, open(f, encoding="utf-8"))}


def read(k, n):
    import ctypes
    w = ctypes.windll.kernel32; w.GetCurrentProcess.restype = ctypes.c_void_p; assert w.SetPriorityClass(ctypes.c_void_p(w.GetCurrentProcess()), 0x40)      # only what the training leaves
    e = engine(); have = kept(); t0 = time.time()
    with open(ROOT / f"results_sumo_{k}.jsonl", "a", encoding="utf-8") as f:
        for j in jobs()[k::n]:
            for key, im, words in pictures(*j):
                if (j[0], key) in have: continue
                L = e(im); f.write(json.dumps(dict(set=j[0], key=key, words=words, text=[l.text for l in L], conf=[round(l.conf, 4) for l in L], box=[np.round(l.box, 1).tolist() for l in L]), ensure_ascii=False) + "\n"); f.flush()
            print(j, round(time.time() - t0), "s", flush=True)
    print("SUMOREAD", k)


# ---------------------------------------------------------------- the other two
def rowed(B, T):
    from many_ocr import engine as E
    d = {}; B = np.asarray(B, np.float32).reshape(-1, 4, 2)
    for k, _, y in sorted((r, float(q[:, 0].min()), y) for r, q, y in zip(E.rows(B), B, T)): d.setdefault(k, []).append("".join(y.split()))
    return ["".join(v) for _, v in sorted(d.items())]


def J(f): return json.load(open(ROOT / f, encoding="utf-8"))


def everything():
    """{set: [dict(file, words, read={who: lines or rows})]}"""
    K = kept(); O = {}; assert len(K) == 423 + 256 + 193 + 160 + 800, len(K)
    G = {r["i"]: r for r in J("results_gapwhy.json")}; O["wildreceipt"] = []
    for r in J("results_v58wild.json"):
        g, s = G[r["i"]], K["wildreceipt", str(r["i"])]; assert r["words"] == g["words"] == s["words"] and len(g["whole"]) == len(g["boxes"]["small"])
        O["wildreceipt"].append(dict(file=str(r["i"]), words=r["words"], read={OURS: r["read"]["f18"], SMALL: rowed(g["boxes"]["small"], g["whole"]), SUMO: rowed(s["box"], s["text"])}))
    P = J("results_v58pack.json"); core = {(o["set"], o["i"]): o["read"] for o in map(json.loads, open(ROOT / "results_v59_core.jsonl", encoding="utf-8"))}; ref = J("results_cordbig_ref.json"); worn = {(r["file"], r["how"]): r["read"] for r in J("results_field_wear2_rivals.json")}
    n = {}
    for r in P:
        g = {"cord800": "cord800", "sroie": "sroie60", "cord": "cord100"}.get(r["how"]) or r["set"]; i = n[g] = n.get(g, -1) + 1
        if g == "cord800": key, sm = ("cord800", str(i)), ref[i][SMALL]
        elif g in ("sroie60", "cord100"): h = r["how"]; key, sm = None, core[h, i][SMALL]
        elif g == "srd": key, sm = ("srd", f"{r['file']}|as it is"), core["srd", i][SMALL]
        else: key, sm = ("wear2", f"{r['file']}|{r['how']}"), worn[r["file"], r["how"]][SMALL]
        if key is None: s = [K["val", k] for k in order(K, h)][i]
        else: s = K[key]
        assert s["words"] == r["words"], (g, i)
        O.setdefault(g, []).append(dict(file=r["file"], words=r["words"], read={OURS: r["read"]["f18"], SMALL: list(sm), SUMO: s["text"]}))
    assert {k: len(v) for k, v in O.items()} == dict(wildreceipt=423, cord800=800, sroie60=60, cord100=100, srd=193, wear2=256); return O


def order(K, h): return sorted((k for s, k in K if s == "val" and k.startswith(h + "|")), key=lambda k: int(k.split("|")[1]))


def programs():
    import cv2; cv2.setNumThreads(1)
    from many_ocr import Reader
    keep, sys.argv = sys.argv, ["x", "val"]; src = (ROOT / "benchmark/page_ref.py").read_text(encoding="utf-8").split("P = pages(split")[0]; g = {"__file__": str(ROOT / "benchmark/page_ref.py"), "__name__": "x"}; exec(src, g); sys.argv = keep
    r = Reader("fast"); e = g["rapid"]("PPOCRV6", "SMALL", "CH"); s = engine(); return {OURS: lambda a: [l.text for l in r.read(a).lines], SMALL: lambda a: e(a)[0], SUMO: lambda a: [l.text for l in s(a)]}


def check():
    """some pages of each set again: the stored text must be the text of today. Also: SumoOCR in this environment prints the same as in its own"""
    import ctypes
    w = ctypes.windll.kernel32; w.GetCurrentProcess.restype = ctypes.c_void_p; w.SetPriorityClass(ctypes.c_void_p(w.GetCurrentProcess()), 0x40)
    from enlarge import rows
    from many_ocr import Reader
    E = programs(); K = kept(); O = everything(); R = Reader("fast"); same = {}
    at = {("srd", r["file"]): r for r in O["srd"]} | {("cord800", str(i)): r for i, r in enumerate(O["cord800"])} | {("wildreceipt", r["file"]): r for r in O["wildreceipt"]}
    W = {(r["file"], h): r for r, h in zip(O["wear2"], [p["how"] for p in J("results_v58pack.json") if p["set"] == "wear2"])}; V = {h: O[{"sroie": "sroie60", "cord": "cord100"}[h]] for h in ("sroie", "cord")}; first = {h: int(order(K, h)[0].split("|")[1]) for h in V}
    for j in (("srd", 40, "as it is"), ("wear2", 24, "blur"), ("wear2", 40, "third size"), ("val", 0, ""), ("val", 100, ""), ("cord800", 400, ""), ("wildreceipt", 90, "")):
        for key, im, words in list(pictures(*j))[:6]:
            a, _, b = key.partition("|"); r = W[a, b] if j[0] == "wear2" else V[a][int(b) - first[a]] if j[0] == "val" else at[j[0], a]
            for n, e in E.items():
                t = e(im); old = K[j[0], key]["text"] if n == SUMO else r["read"][n]
                if j[0] == "wildreceipt" and n == OURS: t = rows(R.read(im))
                if j[0] == "wildreceipt" and n == SMALL: t, old = sorted("".join(x.split()) for x in t), sorted("".join(x.split()) for x in next(g for g in J("results_gapwhy.json") if g["i"] == int(a))["whole"])
                same.setdefault((j[0], n), []).append(list(t) == list(old))
    for k, v in same.items(): print(k, f"{sum(v)} of {len(v)} pages identical")
    print("CHECKDONE")


# ---------------------------------------------------------------- time
def training():
    import subprocess
    o = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name like 'python%' or Name='cmd.exe'\" | ForEach-Object CommandLine"], capture_output=True, text=True, errors="replace").stdout
    return [l.strip() for l in o.splitlines() if re.search(r"long\.py|train\d?\.py|detect\.py|choose\.py|tiny\.py|run_v\d+\.cmd|guardian\.py", l)]


def ms(turns=3):
    from vlm import load, pin, quiet
    while training(): time.sleep(20)
    print("no training alive", time.strftime("%H:%M"), flush=True); quiet(); print("idle", time.strftime("%H:%M"), flush=True); E = programs(); pin()
    P = {"srd": [im for lo in range(0, 193, 8) for k, (_, im, _) in enumerate(pictures("srd", lo, "as it is")) if (lo + k) % 6 == 0], "wear2": [im for h in KINDS for _, im, _ in list(pictures("wear2", 0, h))],
         "cord": [im for lo in range(0, 160, 20) for k, im, _ in pictures("val", lo, "") if k.startswith("cord") and int(k.split("|")[1]) % 4 == 0], "sroie": [im for lo in range(0, 160, 20) for k, im, _ in pictures("val", lo, "") if k.startswith("sroie") and int(k.split("|")[1]) % 4 == 0]}
    T = {s: {n: [] for n in E} for s in P}; [e(P["srd"][0]) for e in E.values()]; b0 = load(2.)
    for t in range(turns):
        for s, Q in P.items():
            for im in Q:
                for n in (WHO if t % 2 == 0 else WHO[::-1]): a = time.perf_counter(); E[n](im); T[s][n].append(1000 * (time.perf_counter() - a))
    late = training(); b1 = load(); print(f"load before {b0:.2f}, after {b1:.2f}; trainings alive at the end: {len(late)}")
    if late or b1 > .15: print("DISTURBED: not valid"); sys.exit(1)
    for s in (*T, "all"):
        for n in WHO: v = np.array([x for q in (T if s == "all" else [s]) for x in T[q][n]]); print(f"  {s:6s} {n:15s} median {np.median(v):.0f} ms, mean {v.mean():.0f}, p90 {np.quantile(v, .9):.0f}, {len(v) // turns} pictures x {turns}")
    json.dump(T, open(ROOT / "results_sumo_ms.json", "w")); print("MSDONE")


# ---------------------------------------------------------------- the comparison
def amounts_in_rows(P, n, MONEY, bare):
    o = []
    for r in P:
        T = list(r["read"][n]); W = [w for w in map(bare, r["words"]) if MONEY.match(w)]; h = 0
        for w in sorted(W, key=len, reverse=True):
            for i, t in enumerate(T):
                m = re.search(r"(?<!\d)(?<!\d[.,])" + re.escape(w) + r"(?![.,]?\d)", t)
                if m: T[i] = t[:m.start()] + "\0" + t[m.end():]; h += 1; break
        o.append((h, len(W), 0))
    return np.array(o, float)


def show():
    import realshake as S
    import vlm
    from field import MONEY, f1, score
    O = everything(); V = {}; share = lambda v, i=slice(None): 100 * v[i][..., 0].sum(-1) / np.maximum(v[i][..., 1].sum(-1), 1); res = dict(sets={}, mean={})
    for j, g in enumerate((*SETS, "cord100")):
        P = O[g]; W0 = [r["words"] for r in P]; V[g] = {}; up = lambda x: [w.upper() for w in x]; same = lambda x: list(x)
        def pool(v):
            if g != "wear2": return v
            k = {}; i = np.array([k.setdefault(r["file"], len(k)) for r in P]); o = np.zeros((len(k), v.shape[1])); np.add.at(o, i, v); return o
        for n in WHO:
            T0 = [r["read"][n] for r in P]
            if g == "wildreceipt":
                w = S.score(P, lambda r, n=n: r["read"][n]); Q = [dict(words=up(r["words"]), read=up(r["read"][n])) for r in P]; c = S.score(Q, lambda r: r["read"])
                V[g][n] = dict(words=(share, w), amounts=(share, amounts_in_rows(P, n, MONEY, S.bare)), nocaps=(share, c), triples=(S.trip, w))
            else:
                u = up if g == "sroie60" else same; fig = vlm.FIG if g.startswith("cord") else MONEY; b = vlm.bare
                V[g][n] = dict(words=(f1, pool(score([u(w) for w in W0], [u(t) for t in T0]))), amounts=(f1, pool(score([u(w) for w in W0], [u(t) for t in T0], fig))), nocaps=(f1, pool(score([up(w) for w in W0], [up(t) for t in T0]))),
                               loose=(f1, pool(score([[y for x in w if (y := b(x))] for w in W0], [[" ".join(y for x in " ".join(t).split() if (y := b(x)))] for t in T0]))))
        m = len(V[g][OURS]["words"][1]); B = np.random.default_rng(j).integers(0, m, (4000, m)); res["sets"][g] = dict(n=len(P), units=m); print(f"\n{g} ({len(P)} pictures)")
        for q in V[g][OURS]:
            o = {}
            for n in WHO: fn, v = V[g][n][q]; o[n] = dict(value=float(fn(v)), b=fn(v, B))
            r = res["sets"][g][q] = {n: o[n]["value"] for n in WHO}; r["diff"] = {f"{a} - {b}": [o[a]["value"] - o[b]["value"], float((o[a]["b"] - o[b]["b"]).std())] for a, b in ((SUMO, OURS), (SUMO, SMALL), (OURS, SMALL))}
            print(f"  {q:8s}" + "  ".join(f"{n} {o[n]['value']:.2f}" for n in WHO) + "   " + "  ".join(f"{k}: {d:+.2f}+-{e:.2f}" for k, (d, e) in r["diff"].items()))
        if g != "wildreceipt": print("  precision/recall  " + "  ".join(f"{n} {100 * v[:, 0].sum() / v[:, 2].sum():.1f}/{100 * v[:, 0].sum() / v[:, 1].sum():.1f}" for n in WHO for v in [V[g][n]["words"][1]]))
        res["sets"][g]["lines"] = {n: float(np.mean([len(r["read"][n]) for r in P])) for n in WHO}
    print()
    for q in ("words", "amounts", "nocaps"):
        res["mean"][q] = {}
        for p in (f"{SUMO} - {OURS}", f"{SUMO} - {SMALL}", f"{OURS} - {SMALL}"):
            D = [res["sets"][g][q]["diff"][p] for g in SETS]; d, e = float(np.mean([x for x, _ in D])), sum(y * y for _, y in D) ** .5 / len(SETS); res["mean"][q][p] = [d, e]; print(f"MEAN of the five, {q:8s} {p}: {d:+.2f}+-{e:.2f}  ", "no clear difference" if abs(d) < 2 * e else "ahead" if d > 0 else "behind")
    f = ROOT / "results_sumo_ms.json"
    if f.exists():
        T = json.load(open(f)); m = {n: float(np.median([x for s in T.values() for x in s[n]])) for n in WHO}; res["ms"] = {s: {n: float(np.median(v[n])) for n in WHO} for s, v in T.items()} | {"all": m}; d, e = res["mean"]["words"][f"{SUMO} - {OURS}"]
        res["frontier"] = "SumoOCR takes many-ocr-18 off the frontier" if m[SUMO] < m[OURS] and d >= -2 * e else "many-ocr-18 takes SumoOCR off the frontier" if m[OURS] < m[SUMO] and d <= 2 * e else "both stay on the frontier"; print("\nmedian ms", {n: round(v) for n, v in m.items()}, "\nFRONTIER:", res["frontier"])
    json.dump(res, open(ROOT / "results_sumo_table.json", "w"), indent=1); print("SHOWDONE")


if __name__ == "__main__":
    if sys.argv[1] == "read": read(int(sys.argv[2]), int(sys.argv[3]))
    else: dict(check=check, ms=ms, show=show)[sys.argv[1]]()
