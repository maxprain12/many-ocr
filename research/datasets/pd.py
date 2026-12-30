"""H145: does the reader lose anything if no drawn line comes from Wikipedia?
With OCR_DATA=data_pd every script reads data_pd/ instead of data/. There, corpus.json holds public-domain texts (pd_texts.py) and the real photographs are the same files (hard links).
The drawn sets are made by the same code, seeds, typefaces and number of lines: train 240,000, rcpt 90,000, comma 40,000, gface 100,000.
  python tools/run.py pd same       the drawing code still gives, with the Wikipedia texts, the very lines of data/ (so the texts are the only difference)
  python tools/run.py pd links | draw | check | arms | prep | report      see run_v54.cmd

Written before looking (29-12). Recipe of the reader of many-ocr-17 (fr): a small reader from nothing, 10 passes, then one pass with every source. Two births x two seeds on EACH side:
  wp  Wikipedia       wp_10 wp_11 = fr_10 fr_11 (born from v8_long)     wp_12 wp_13 (born from v8_long_s1)
  pd  public domain   pd_10 pd_11 (born from pd_v8)                     pd_12 pd_13 (born from pd_v8_s1)
DECIDES: "found" on the 423 WildReceipt pictures, pd - wp, four readers against four. The swap is accepted if the difference minus 2 standard errors stays above -1.0.
Also shown: CORD 800, srd, SROIE and wear2 (alarm: any whose difference plus 2 errors is under -1.0) and synthetic lines of BOTH kinds, because each side has the advantage on its own texts.
The standard error comes from the pictures; the readers are also printed one by one so that the luck of the training is seen.
What stays: the labels of wild (our jury) and the capitals of real_train32 were decided by readers that had studied Wikipedia lines. The photographs and their words are not from Wikipedia.
The packs of blend.py use the big reader gx_b on both sides: it did study Wikipedia. WildReceipt and paired.py use the single reader alone, so they are the clean comparison."""
import json, os, random, shutil, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; NEW = ROOT / "data_pd"; SEEDS = (10, 11, 12, 13)
SAME = "real_train32 pbox wild coru foot real_val".split(); DRAWN = dict(train=240000, rcpt=90000, comma=40000, gface=100000)


def same():
    import data
    docs, fs = data.corpus(), data.fonts(); r = random.Random(7); r.shuffle(docs); r.shuffle(fs); cd, cf = len(docs) // 10, max(6, len(fs) // 8)
    X, W, Y, L = data._job((0, 2000, docs[cd:], fs[cf:])); z = np.load(data.D / "train.npz"); print("typefaces", len(fs), "same texts", (z["Y"][:2000] == Y).all(1).mean(), "same widths", (z["W"][:2000] == W).mean()); print("SAMEDONE")


def check():
    """the drawn sets are complete, hold no Wikipedia text, and are the size of the old ones
    29-12, 20:10, before any training: the first form asked that under 2 % of the long lines be also in the old set, in all four sets. Right for train (all of it is text);
    wrong for the other three, whose lines are mostly hand-written forms (\"Total a pagar 12,000\", dates) drawn with the same seeds: they coincide whatever the corpus (pd_why.py).
    Now those three are searched for the text itself: lines with three words in a row that are in the Wikipedia corpus and not in the new one. The old sets are the control: there it must be found.
    The control first asked for half of the old lines; gface gave 0.45 (many of its three-word lines are hand-written phrases), so it now asks for 20 times the new share and at least 0.2. The limit for the new sets, 2 %, did not move."""
    import re
    from data import CHARS
    W = re.compile(r"[^\W\d_]+"); toks = lambda s: [w.lower() for w in W.findall(s)]
    tri = lambda w: {hash(tuple(w[i:i + 3])) for i in range(len(w) - 2)}
    def grams(d):
        o = set()
        for x in json.load(open(ROOT / d / "corpus.json", encoding="utf-8")): o |= tri(toks(x))
        return o
    wiki, free = grams("data"), grams("data_pd"); only = wiki - free; ok = True; print("runs of three words, Wikipedia", len(wiki), "new", len(free), "in both", len(wiki & free))
    def trace(Y, L):
        n = k = 0
        for y, l in zip(Y, L):
            g = tri(toks("".join(CHARS[c - 1] for c in y[:l])))
            if g: n += 1; k += bool(g & only)
        return n, k / max(n, 1)
    for n, m in DRAWN.items():
        a, b = (np.load(ROOT / d / f"{n}.npz") for d in ("data", "data_pd")); Ya, Yb, La, Lb = a["Y"], b["Y"], a["L"], b["L"]; long = Lb > 20; old = {bytes(y) for y in Ya}
        s = np.mean([bytes(y) in old for y in Yb[long]]); (na, ta), (nb, tb) = trace(Ya, La), trace(Yb, Lb)
        ok &= len(Lb) == len(La) == m and tb < .02 and ta > 20 * tb and ta > .2 and (n != "train" or s < .02)
        print(n, "lines", len(La), len(Lb), "letters a line %.1f %.1f" % (La.mean(), Lb.mean()), "long lines also in the old set %.4f" % s, "| lines with three words: old %d, with Wikipedia text %.4f; new %d, %.4f" % (na, ta, nb, tb), flush=True)
    print("CHECKDONE" if ok else "CHECKFAIL"); sys.exit(not ok)


def prep():
    from bench import OUT
    from bench_real import export
    from int8 import make
    from v36_prep import folder
    for k in sys.argv[2:]:                      # OCR_DATA decides whose lines set the scales of the whole numbers
        export(k, "far2"); make(k, False, "minmax", "q8m"); shutil.copy(OUT / f"{k}_q8m.onnx", OUT / f"{k}_q8.onnx"); folder(k, dict(read_a=k, big_a="gx_b"))
    print("PREPDONE")


def report():
    for f in ("v54_check", "v54_wshow", "v54_pack_show", "v54_paired_wiki", "v54_paired_pd"):
        p = ROOT / f"{f}.log"; print(f"\n== {f}\n" + (p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else "MISSING"))
    for n in ["v8_long", "v8_long_s1", "pd_v8", "pd_v8_s1"] + [f"{a}_{s}" for a in ("wp", "pd") for s in SEEDS]:
        p = ROOT / f"{n}.log"; p = p if p.exists() else ROOT / f"{n.replace('wp', 'fr')}.log"; print(n, p.read_text(encoding="utf-8", errors="replace").strip().split("\n")[-2:] if p.exists() else "MISSING")
    try:
        from realshake import found, printed, score
        R = json.load(open(ROOT / "results_pd.json", encoding="utf-8")); n = len(R); b = np.random.default_rng(0).integers(0, n, (4000, n)); al = np.arange(n); V = {k: score(R, lambda r, k=k: printed(r, r["read"][k])) for k in R[0]["read"]}
        m = lambda a, i: np.mean([found(V[f"{a}_{s}"], i) for s in SEEDS], 0); d, e = m("pd", al) - m("wp", al), (m("pd", b) - m("wp", b)).std(); print(f"\nDECIDES  Wikipedia {m('wp', al):.2f}  public domain {m('pd', al):.2f}  difference {d:+.2f} +- {e:.2f}  ->", "ACCEPTED" if d - 2 * e > -1 else "NOT ACCEPTED")
        for a in ("wp", "pd"): print(a, [round(float(found(V[f"{a}_{s}"], al)), 2) for s in SEEDS])
        print("REPORTDONE")
    except Exception as x: print("REPORTFAIL", repr(x))


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "same": same()
    elif w == "links":
        for n in SAME:
            if not (NEW / f"{n}.npz").exists(): os.link(ROOT / f"data/{n}.npz", NEW / f"{n}.npz")
        print("LINKED")
    elif w == "draw":
        import data
        assert data.D == NEW, "OCR_DATA=data_pd is missing"; data.main(); print("PDDRAW")
    elif w == "arms":
        for s in (10, 11): shutil.copyfile(ROOT / f"ckpt/fr_{s}.pt", ROOT / f"ckpt/wp_{s}.pt")
        print("ARMS")
    elif w == "check": check()
    elif w == "prep": prep()
    else: report()
