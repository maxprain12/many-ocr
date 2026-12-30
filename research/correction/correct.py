"""The corrector of docnet.py on one CPU core, line by line, after the two readers of many-ocr-07.
bench_real.py / bench_synth.py use it as  SMALL@BIG~CORRECTOR:K   (K = passes; a plain corrector needs 1)."""
import numpy as np
import torch
import torch.nn as nn

from bench import sess
from data import CHARS, NCLS, ROOT
from docnet import DocNet
from model import MASK, nparams
from relook import SURE, wider
from slots import NL, line


class Export(nn.Module):
    """DocNet for one line: same weights, dense inputs."""
    def __init__(s, m): super().__init__(); s.m = m

    def forward(s, state, abw, d, feat, prob, prior):
        m = s.m; e = d[..., None].float(); col = torch.arange(state.shape[1])[None].clamp(max=127)
        x = m.st(state) + m.ln.weight[0] + m.col(col) + m.kind(d) + (m.ca(abw[..., 0]) + m.cb(abw[..., 1]) + m.cw(abw[..., 2]) + m.f(feat) + m.p(prob)) * e
        for b in m.b:
            x = x + b.conv(b.n1(x).transpose(1, 2)).transpose(1, 2); B, T, C = x.shape
            q, k, v = b.qkv(b.n2(x)).reshape(1, -1, 3, b.h, C // b.h).permute(2, 0, 3, 1, 4).unbind(0)
            x = x + b.o(((q @ k.transpose(-1, -2) * (C // b.h) ** -.5).softmax(-1) @ v).transpose(1, 2).reshape(1, -1, C)); x = x + b.ff(b.n3(x))
        return m.head(m.n(x)) + prior


def export(name):
    w = torch.load(ROOT / f"ckpt/{name}.pt", map_location="cpu"); m = DocNet(w["f.1.weight"].shape[1]); m.load_state_dict(w); m.eval(); T = 20; df = m.f[1].in_features
    a = (torch.ones(1, T, dtype=torch.long), torch.ones(1, T, 3, dtype=torch.long), torch.ones(1, T, dtype=torch.long), torch.zeros(1, T, df), torch.zeros(1, T, NCLS), torch.zeros(1, T, NCLS)); n = ["state", "abw", "d", "feat", "prob", "prior"]
    torch.onnx.export(Export(m), a, str(ROOT / f"onnx/{name}.onnx"), input_names=n, output_names=["y"], dynamic_axes={k: {1: "t"} for k in n + ["y"]}, opset_version=17, dynamo=False)
    return nparams(m)


def soft(l):
    p = np.exp(l - l.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True); a = p.argmax(-1); q = p.max(-1); lp = np.log(np.maximum(q, 1e-6)); k = (a > 0) | (q < .98)
    return p, (a, lp, float(lp[k].sum() / max(1, k.sum())))


def pool(h, p, s, e):
    v = p[s:e].max(0); v[0] = p[s:e, 0].min(); return h[s:e].mean(0), v / max(v.sum(), 1e-6)


class Correct:
    def __init__(s, small, big, net, K=1): s.r, s.r2, s.net, s.K, s.calls, s.fixes = small, big, net, K, 0, 0

    def __call__(s, x, x2=None):                          # x2: another cut of the same line for the second look
        h1, l1 = s.r.run(None, {"x": x}); h1 = h1[0]; p1, f = soft(l1[0]); g = None; s.conf = f[2]
        if f[2] < SURE: s.calls += 1; h2, l2 = s.r2.run(None, {"x": wider(x if x2 is None else x2)}); h2 = h2[0]; p2, g = soft(l2[0]); s.conf = max(f[2], g[2])
        S = line(f, g); w = [q[2] for q in S]; s.pr = [1.] * len(w); D = [i for i, q in enumerate(S) if q[3]]
        if D:
            s.fixes += 1; T = len(S) + 1; d1 = h1.shape[1]; inp = s.net.get_inputs(); df = inp[3].shape[2]
            abw = np.full((1, T, 3), NL, np.int64); abw[0, :-1] = [q[:3] for q in S]; d = np.zeros((1, T), np.int64); d[0, D] = 1
            F, P, R = np.zeros((1, T, df), np.float32), np.zeros((1, T, NCLS), np.float32), np.zeros((1, T, NCLS), np.float32)
            for i in D:
                F[0, i, :d1], v = pool(h1, p1, *S[i][4])
                if g is not None: F[0, i, d1:], u = pool(h2, p2, *S[i][5]); v = (v + u) / 2
                P[0, i] = v; r = np.log(np.maximum(v, 1e-4)); r[w[i]] = r.max() + .5; R[0, i] = r
            z = abw[0, :, 2].copy(); z[D] = MASK; left = np.array(D)
            for t in range(s.K):
                y = s.net.run(None, {"state": z[None], "abw": abw, "d": d, "feat": F, "prob": P, "prior": R})[0][0, left]; a = y.argmax(-1)
                q = np.exp(y - y.max(-1, keepdims=True)); q = 1 / q.sum(-1)
                for i, v in zip(left, q): s.pr[i] = float(v)
                if t < s.K - 1:
                    k = -(-len(left) // (s.K - t)); o = np.argsort(-q, kind="stable")[:k]
                    z[left[o]] = a[o]; left = np.delete(left, o)
                    if not len(left): break
                else: z[left] = a
            w = z[:-1].tolist()
        k = [(CHARS[c - 1], p) for c, p in zip(w, s.pr) if 0 < c < NCLS]          # letters and how sure of each: the jury votes letter by letter
        while k and k[0][0] == " ": k.pop(0)
        while k and k[-1][0] == " ": k.pop()
        s.pr = [p for _, p in k]
        return "".join(CHARS[c - 1] for c in w if 0 < c < NCLS).strip()


def load(small, big, how):
    n, _, k = how.partition(":"); p = export(n); return Correct(sess(small), sess(big), sess(n), int(k or 1)), p
