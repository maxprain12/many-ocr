"""The eye of many-ocr-14: after a line is read, every comma or dot between two digits is looked at again by a network of a few thousand numbers.
It sees the 32 px picture the reader already has, so nothing is cut or resized from the page again. Its opinion (log odds of comma against dot) is added to the
readers' own odds; the sign with more than zero is printed. No constant was chosen on CORD.
  python tools/run.py eye export      onnx/eye.onnx from ckpt/eye_trim_0.pt (sign_eye.py fit), and a check against PyTorch"""
import sys

import cv2
import numpy as np

from data import ROOT, STOI
from sign_eye import P, Tap, signs


def odds(tap, x):
    l = tap.v[1][0]; c = int(x / (tap.w / len(l))); l = l[max(0, c - 1):c + 2]; return float(np.logaddexp.reduce(l[:, STOI[","]]) - np.logaddexp.reduce(l[:, STOI["."]]))


def windows(x, X):
    """x (1,1,32,W) as given to the reader; X = pixel columns of the signs -> (n,1,P,P): 32 px of paper around each sign, and room below for its tail"""
    I = np.concatenate([x[0, 0], np.repeat(x[0, 0, -1:], 14, 0)]); o = []
    for c in X:
        v = cv2.warpAffine(I, np.float32([[.8, 0, c - 16], [0, .8, 12.6]]), (P, P), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); lo, hi = v.min(), v.max(); o.append((v - lo) / max(hi - lo, 8 / 127.5) * 2 - 1)
    return np.stack(o)[:, None].astype(np.float32)


class Eye:
    """t1, t2: Taps of the two readers; lean: no network, a constant instead (the control)"""
    def __init__(s, net, t1, t2, lean=None): s.net, s.t1, s.t2, s.lean, s.seen, s.changed = net, t1, t2, lean, 0, 0

    def __call__(s, t, x, second):
        S = signs(s.t1, t, x.shape[3])
        if not S: return t
        X = [u * x.shape[3] for _, u in S]; r = np.array([odds(s.t1, c) for c in X])
        if second: r = (r + [odds(s.t2, c * s.t2.w / s.t1.w) for c in X]) / 2
        r = r + (s.lean if s.lean is not None else s.net.run(None, {"x": windows(x, X)})[0][:, 0]); o = list(t)
        for (j, _), v in zip(S, r):
            c = "," if v > 0 else "."; s.changed += c != o[j]; o[j] = c
        s.seen += len(S); return "".join(o)


if __name__ == "__main__":
    import torch
    from bench import sess
    from sign_eye import net
    m = net(); m.load_state_dict(torch.load(ROOT / "ckpt/eye_trim_0.pt", map_location="cpu")); m.eval(); x = torch.randn(3, 1, P, P)

    class Pool(torch.nn.Module):
        """AdaptiveAvgPool2d((3, 3)) of a 5 x 5 map, written as two products: ONNX has no such pooling"""
        def __init__(s): super().__init__(); s.register_buffer("a", torch.tensor([[1, 1, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 1, 1]]) / torch.tensor([[2.], [3.], [2.]]))
        def forward(s, v): return s.a @ v @ s.a.T
    q = torch.nn.Sequential(*[Pool() if isinstance(l, torch.nn.AdaptiveAvgPool2d) else l for l in m]).eval()
    torch.onnx.export(q, (x,), str(ROOT / "onnx/eye.onnx"), input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)
    print("params", sum(p.numel() for p in m.parameters()), "largest difference", float(np.abs(sess("eye").run(None, {"x": x.numpy()})[0] - m(x).detach().numpy()).max()), "EYEEXPORT")
