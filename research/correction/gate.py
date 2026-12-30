"""A learned gate for the cascade (H17), on VALIDATION with 5-fold cross-fitting.   python tools/run.py gate SMALL1,SMALL2 BIG1,BIG2
Today the big reader is called when the mean certainty of the small one is low. Here a logistic model on cheap numbers of the small
reading (nothing else is computed) predicts whether the big one would FIX the line. Control: today's certainty at the same number of
calls. The three sets weigh the same. If the big reader is called, the surer of both readings is kept, as in cascade.py."""
import sys

import numpy as np
import torch

_a, sys.argv = sys.argv, ["research/correction/reread.py"]
from reread import RT, RX, ST, SX, ROOT, load_reader, src
from bench import text
from twolook import second
sys.argv = _a
s = np.array(src); DS = ("synthetic", "sroie", "cord"); XS, TT = list(SX) + list(RX), list(ST) + list(RT)
dom = np.concatenate([np.zeros(len(SX), int), np.where(s == "sroie", 1, 2)])


@torch.no_grad()
def look(net, wide):
    out, cf, fe = [None] * len(XS), np.zeros(len(XS)), np.zeros((len(XS), 13)); g = {}
    for i, x in enumerate(XS): g.setdefault(x.shape[3], []).append(i)
    for W, ix in g.items():
        for b in range(0, len(ix), 128):
            k = ix[b:b + 128]; x = torch.cat([XS[i] for i in k]); x = second(x) if wide else x
            P = net(x)[1].float().softmax(-1); q, a2 = P.topk(2, -1); p, a = q[..., 0], a2[..., 0]; lp = p.clamp(min=1e-6).log()
            m = ((a > 0) | (p < .98)).float(); n = m.sum(1).clamp(min=1); c = (lp * m).sum(1) / n; ch = (a > 0).float(); nc = ch.sum(1).clamp(min=1)
            low = lp.sort(1)[0]; dig = ((a >= 1) & (a <= 10)).float().sum(1) / nc; cap = ((a >= 37) & (a <= 62)).float().sum(1) / nc
            lc = (lp * ch).sum(1) / nc; bl = (lp * (1 - ch)).sum(1) / n; half = (p < .5).float().sum(1); dbt = (p < .9).float().sum(1)
            f = torch.stack([c, (-c).clamp(min=1e-5).log(), low[:, 0], low[:, 1], low[:, 2:5].mean(1), lc, bl, half, dbt, dbt / n, n.log(), dig, cap], 1)
            for i, u, v, w in zip(k, a.cpu().numpy(), c.cpu().numpy(), f.cpu().numpy()): out[i] = text(u).strip(); cf[i] = v; fe[i] = w
    good = np.array([(a.upper() == t.upper()) if d == 1 else a == t for a, t, d in zip(out, TT, dom)], float)
    return good, cf, fe


wt = np.array([1 / (dom == d).sum() for d in range(3)])[dom]; wt /= wt.mean(); fold = np.random.default_rng(0).integers(0, 5, len(dom))


def fit(F_, y):
    """Cross-fitted chance that calling the big reader fixes the line, minus the chance that it breaks it."""
    r = np.zeros(len(y)); mu, sd = F_.mean(0), F_.std(0) + 1e-6; Z = np.clip((F_ - mu) / sd, -4, 4); Z = np.concatenate([Z, Z ** 2 / 4], 1); Z = torch.tensor(Z).float()
    for k in range(5):
        tr = torch.tensor(fold != k); W = torch.zeros(Z.shape[1], 3, requires_grad=True); b = torch.zeros(3, requires_grad=True); t = torch.tensor(y + 1).long(); w = torch.tensor(wt).float()
        opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad(); l = (torch.nn.functional.cross_entropy(Z[tr] @ W + b, t[tr], reduction="none") * w[tr]).mean() + 1e-3 * (W ** 2).sum(); l.backward(); return l
        opt.step(cl); p = (Z @ W + b).softmax(-1).detach().numpy(); r[fold == k] = (p[:, 2] - p[:, 0])[fold == k]
    return r


S, B = (v.split(",") for v in _a[1:3]); acc = {}
big = [look(load_reader(ROOT / f"ckpt/{n}.pt", "big").cuda(), True) for n in B]
for a in S:
    g0, c0, F0 = look(load_reader(ROOT / f"ckpt/{a}.pt", "small").cuda(), False)
    for g1, c1, _ in big:
        w = c1 > c0; v = np.where(w, g1, g0); y = (v - g0).astype(int); r = fit(F0, y); now = np.average(c0 < -.06, weights=wt)
        print(f"{a}: calls now {100 * now:.0f}%   lines the big one fixes {100 * np.average(y == 1, weights=wt):.1f}%  breaks {100 * np.average(y == -1, weights=wt):.1f}%", flush=True)
        for fr in (.1, .2, .3, .4, now):
            for lab, sc in (("certainty", -c0), ("learned", r)):
                o = np.argsort(-sc, kind="stable"); go = np.zeros(len(sc), bool); go[o[np.cumsum(wt[o]) <= fr * wt.sum()]] = True
                acc.setdefault("now" if fr == now else fr, {}).setdefault(lab, []).append(np.where(go, v, g0))
print("same calls, learned gate against certainty; gain over the small reader alone is not shown")
for fr, q in acc.items():
    A, L = (np.mean(q[k], 0) for k in ("certainty", "learned")); df = 100 * (L - A)
    print(f"calls {fr if fr == 'now' else f'{100 * fr:.0f}%':>4s}  " + "  ".join(f"{n} {100 * A[dom == d].mean():.2f} -> {100 * L[dom == d].mean():.2f} ({df[dom == d].mean():+.2f}+-{df[dom == d].std() / (dom == d).sum() ** .5:.2f})" for d, n in enumerate(DS)))
print("GATEDONE")
