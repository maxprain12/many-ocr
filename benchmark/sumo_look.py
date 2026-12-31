"""H143, looked at AFTER the comparison (31-12). It explains, it decides nothing and changes no number of sumo.py.
  python tools/run.py sumo_look read K N   (../sumo-ocr/venv)  the same pages with text_score=0: what does the factory cut of 0.85 throw away? -> results_sumolook_K.jsonl, ends with LOOKREAD
  python tools/run.py sumo_look show       (.venv-ref)"""
import json, sys

import numpy as np

import sumo as M


def read(k, n):
    import ctypes
    w = ctypes.windll.kernel32; w.GetCurrentProcess.restype = ctypes.c_void_p; w.SetPriorityClass(ctypes.c_void_p(w.GetCurrentProcess()), 0x40)
    from sumoocr import SumoOCR
    e = SumoOCR(threads=1, text_score=0.)
    with open(M.ROOT / f"results_sumolook_{k}.jsonl", "w", encoding="utf-8") as f:
        for j in M.jobs()[k::n]:
            for key, im, _ in M.pictures(*j): L = e(np.ascontiguousarray(im[..., ::-1])); f.write(json.dumps(dict(set=j[0], key=key, size=im.shape[:2], text=[l.text for l in L], conf=[round(l.conf, 4) for l in L], box=[np.round(l.box, 1).tolist() for l in L]), ensure_ascii=False) + "\n")
    print("LOOKREAD", k)


def show():
    import realshake as S
    from field import f1, score
    K = M.kept(); A = {(o["set"], o["key"]): o for f in sorted(M.ROOT.glob("results_sumolook_[0-9].jsonl")) for o in map(json.loads, open(f, encoding="utf-8"))}; assert set(A) == set(K)
    name = lambda s, k: "sroie60" if k.startswith("sroie|") else "cord100" if k.startswith("cord|") else s
    for g in (*M.SETS, "cord100"):
        P = [k for k in K if name(*k) == g]; up = (lambda x: [w.upper() for w in x]) if g == "sroie60" else list; print(f"\n{g}: {len(P)} pictures; without any line {sum(not K[k]['text'] for k in P)}; lines a page {np.mean([len(K[k]['text']) for k in P]):.1f}, dropped by the cut {np.mean([len(A[k]['text']) - len(K[k]['text']) for k in P]):.1f}")
        for c in (.85, .7, .5, 0.):
            T = {k: [i for i, v in enumerate(A[k]["conf"]) if v >= c] for k in P}
            if g == "wildreceipt": v = S.score([dict(words=K[k]["words"], k=k) for k in P], lambda r: M.rowed([A[r["k"]]["box"][i] for i in T[r["k"]]], [A[r["k"]]["text"][i] for i in T[r["k"]]])); print(f"   cut {c}: found {S.found(v):.2f} triples {S.trip(v):.2f} (precision {100 * v[:, 2].sum() / v[:, 4].sum():.1f}, recall {100 * v[:, 2].sum() / v[:, 3].sum():.1f})")
            else: v = score([up(K[k]["words"]) for k in P], [up([A[k]["text"][i] for i in T[k]]) for k in P]); print(f"   cut {c}: F1 {f1(v):.2f} precision {100 * v[:, 0].sum() / v[:, 2].sum():.1f} recall {100 * v[:, 0].sum() / v[:, 1].sum():.1f}")
    O = M.everything(); print("\npages under 40 of F1 (WildReceipt: found)")
    for g in (*M.SETS, "cord100"):
        o = {}
        for n in M.WHO:
            if g == "wildreceipt": v = S.score(O[g], lambda r, n=n: r["read"][n]); f = 100 * v[:, 0] / np.maximum(v[:, 1], 1); p = v[:, 2].sum() / v[:, 4].sum(), v[:, 2].sum() / v[:, 3].sum()
            else: up = (lambda x: [w.upper() for w in x]) if g == "sroie60" else list; v = score([up(r["words"]) for r in O[g]], [up(r["read"][n]) for r in O[g]]); f = 200 * v[:, 0] / np.maximum(v[:, 1] + v[:, 2], 1); p = None
            o[n] = f"{int((f < 40).sum())} (median page {np.median(f):.1f})" + (f" triples P/R {100 * p[0]:.1f}/{100 * p[1]:.1f}" if p else "")
        print("  ", g, o)
    Q = O["wear2"]; H = [k for k in M.KINDS for _ in range(64)]; H = [r["how"] for r in M.J("results_v58pack.json") if r["set"] == "wear2"]; print("\nwear2 by damage, word F1")
    for h in M.KINDS: R = [r for r, x in zip(Q, H) if x == h]; print("  ", h, {n: round(float(f1(score([r["words"] for r in R], [r["read"][n] for r in R]))), 1) for n in M.WHO})
    from collections import Counter
    print("\nWildReceipt, labels SumoOCR misses and both others find: ")
    C = Counter(); E = []
    for r in O["wildreceipt"]:
        for w in map(S.bare, r["words"]):
            if len(w) > 2 and all(any(w in t for t in r["read"][n]) for n in M.WHO[:2]) and not any(w in t for t in r["read"][M.SUMO]): lo = any(w.lower() in t.lower() for t in r["read"][M.SUMO]); C["only capitals" if lo else "other"] += 1; E.append((r["file"], w))
    print(dict(C)); r = np.random.default_rng(0)
    from rapidfuzz import fuzz
    at = {r["file"]: r for r in O["wildreceipt"]}
    for i in r.choice(len(E), 30, replace=False): f, w = E[i]; b = max(at[f]["read"][M.SUMO] or [""], key=lambda t: fuzz.partial_ratio(w, t)); print("   ", f, repr(w), "->", repr(b[:60]))
    print("LOOKSHOW")


if __name__ == "__main__": read(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "read" else show()
