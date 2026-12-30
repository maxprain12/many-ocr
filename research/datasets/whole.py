"""H146, queue v55. What did it cost to study SROIE with every label cut at its first comma (sroie_full.py)? The picture showed "No.2, Jalan Temenggung 19/9," and the label said "NO.2".
  python tools/run.py whole texts     data/real_test_whole.json, real_val_whole.json: whole text of the lines of the exam and of validation (real.load uses them)
  python tools/run.py whole train     data/real_train32f.npz: the rows of real32.py with whole labels, same rule for the capitals
  PBOX_WHOLE=1 PBOX_NAME=pboxf python tools/run.py pboxes build        data/pboxf.npz: the same with the cuts of our detector
  python tools/run.py whole show      the lines that changed, and a sheet to look at

Written before looking (29-12, 21:00). Three readers from v8_long, seed 11, 16 million lines each (long.py), a length fixed on 29-12 at 17:20:
  lcb_11   old data + new data (as lb_10), CUT labels       control
  lfb_11   the same lines, WHOLE labels
  lfo_11   only the old data, WHOLE labels
DECIDES labels: lfb - lcb. Whole labels are the correct ones, so they stay unless WildReceipt (423 pictures) falls by more than 2 standard errors. To call it an improvement: 3 standard errors there.
DECIDES data (second seed of H139): lfb - lfo on WildReceipt, 3 standard errors. The first seed gave +0.61+-0.27 with 28 million lines: it did not pass.
Shown, not deciding: CORD 800, srd, SROIE and wear2, now all against whole transcripts. ADOPT asks for nothing under -0.3 on them against fr_11."""
import io, json, random, sys

import numpy as np

from data import D, H, LMAX, ROOT, STOI, WMAX, clean


def lines(side, lo=0, hi=None):
    """[(cut text, whole text)] in the order of real.py"""
    from PIL import Image
    from real import crop, rows
    from sroie_full import full
    F = full()[side]; o = []
    for i, r in enumerate(rows(f"sroie/{side}.parquet")):
        if i < lo or (hi is not None and i >= hi): continue
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
        o += [(t.strip(), w.strip()) for t, b, w in zip(r["words"], r["bboxes"], F[r["key"]]) if t.strip() and clean(t) == t.strip() and crop(im, *map(int, b)) is not None]
    return o


def raw(name): z = np.load(D / f"{name}.npz"); return [str(t) for t in z["text"]], z["src"]


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "texts":
        for name, side, lo, cap in (("real_test", "test", 0, 3000), ("real_val", "train", 566, 2000)):
            k = lines(side, lo); k = random.Random(11).sample(k, cap) if len(k) > cap else k; T, S = raw(name); n = int((S == "sroie").sum())
            assert (S[:n] == "sroie").all() and [a for a, _ in k] == T[:n], name
            json.dump([b for _, b in k] + T[n:], open(D / f"{name}_whole.json", "w", encoding="utf-8"), ensure_ascii=False); print(name, n, "SROIE lines, changed", sum(a != b for a, b in k))
        print("TEXTSDONE")
    elif w == "train":
        import torch
        from PIL import Image
        from bench import text
        from model import READERS, Reader
        from real import load
        X, T, _ = load("real_train"); k = lines("train", 0, 566); assert [a for a, _ in k] == T; net = Reader(**READERS["small"]).cuda().eval(); net.load_state_dict(torch.load(ROOT / "ckpt/small_long_v1_ep9.pt"))
        cnt = {}; rows_ = []; tally = lambda q, new: cnt.__setitem__((q, new), cnt.get((q, new), 0) + 1); im = []
        for a in X:
            v = max(8, round(a.shape[1] * H / a.shape[0])); o = np.full((H, WMAX), int(np.median(a[:, [0, -1]])), np.uint8)
            if v <= WMAX - 8: o[:, :v] = np.asarray(Image.fromarray(a).resize((v, H), Image.BILINEAR))
            im.append((o, v))
        with torch.no_grad():
            for b in range(0, len(X), 500):
                q = im[b:b + 500]; x = torch.from_numpy(np.stack([i[0] for i in q])).cuda().float()[:, None] / 127.5 - 1
                for (o, v), a, (c, t) in zip(q, net(x)[1].argmax(-1).cpu().numpy(), k[b:b + 500]):
                    new = c != t
                    if v > WMAX - 8 or len(t) > LMAX or any(h not in STOI for h in t): tally("long", new); continue
                    r = text(a).strip(); al = [h for h in r if h.isalpha()]
                    if not any(h.isalpha() for h in t) or (al and np.mean([h.isupper() for h in al]) >= .8): y = t; tally("label", new)
                    elif r.upper() == t.upper(): y = r; tally("reader", new)
                    else: tally("drop", new); continue
                    rows_.append((o, v, [STOI[h] for h in y], new))
        Y = np.zeros((len(rows_), LMAX), np.uint8)
        for i, r in enumerate(rows_): Y[i, :len(r[2])] = r[2]
        np.savez(D / "real_train32f.npz", X=np.stack([r[0] for r in rows_]), W=np.array([r[1] for r in rows_], np.int16), Y=Y, L=np.array([len(r[2]) for r in rows_], np.uint8), new=np.array([r[3] for r in rows_]))
        print({f"{a}{' (was cut)' if b else ''}": n for (a, b), n in sorted(cnt.items())}, "kept", len(rows_)); print("WTRAINDONE")
    else:
        from PIL import Image
        from data import CHARS
        tx = lambda y, l: "".join(CHARS[c - 1] for c in y[:l])
        for a, b in (("real_train32", "real_train32f"), ("pbox", "pboxf")):
            o, z = np.load(D / f"{a}.npz"), np.load(D / f"{b}.npz"); To, Tz = ([tx(y, l) for y, l in zip(q["Y"], q["L"])] for q in (o, z)); C = [i for i, t in enumerate(Tz) if "," in t]
            print(a, len(To), "with a comma", sum("," in t for t in To), "|", b, len(Tz), "with a comma", len(C)); k = random.Random(3).sample(C, 12); X = z["X"]
            Image.fromarray(np.concatenate([np.pad(X[i], ((2, 2), (0, 0)), constant_values=0) for i in k])).save(f"{b}_sheet.png"); [print("  ", Tz[i]) for i in k]
        print("WSHOWDONE")
