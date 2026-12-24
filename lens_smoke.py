"""Every step of lens.py on a handful of pages, before the queue spends an hour on it."""
import time
import numpy as np
import lens, move2


if __name__ == "__main__":
    t = time.time(); S = move2.sources(); R = [lens.data_job(S[0]), lens.data_job(S[-1])]; X, Y = (np.concatenate([r[k] for r in R]) for k in (0, 1)); print("data", X.shape, round(time.time() - t, 1), "s; jobs", len(S))
    keep = lens.ROOT; np.savez(keep / "lens_data.npz", X=X, Y=Y)
    from PIL import Image
    Image.fromarray(np.concatenate([np.concatenate([X[p, i], Y[p, i]], 1) for p in (0, len(X) - 1) for i in range(8)])).resize((1024, 1024)).save(keep / "lens_sample.png")
    for a in lens.ARMS: k, s = a.split("_"); lens.train(k, int(s), .12)
    t = time.time(); o = lens.job(("big", 0, "third")) + lens.job(("srd", 128, "third")) + lens.job(("wild", 0, "")); print("read", len(o), round(time.time() - t, 1), "s", list(o[0]["read"]), o[0]["low"], o[0]["n"])
    import json; json.dump(o, open("lens_smoke.json", "w")); lens.ms()
