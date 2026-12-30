"""Where OCRia beats many-ocr-09 on CORD validation lines: by letter shape (width of a letter at 32 px high), sharpness and contrast.   python tools/run.py shape_look"""
import json

import cv2
import numpy as np

from data import D, ROOT
from engine_ocria import read
from real import load

X, T, S = load("real_val"); k = [i for i in range(len(X)) if str(S[i]) == "cord"]; q = json.loads((ROOT / "results_q8_lines.json").read_text(encoding="utf-8"))["out"]["fp32"]
a = np.array([q[i].strip() == T[i] for i in k], float); r = np.array([read(X[i]).strip() == T[i] for i in k], float); z = [cv2.resize(X[i], (max(8, round(X[i].shape[1] * 32 / X[i].shape[0])), 32), interpolation=cv2.INTER_AREA).astype(np.float32) for i in k]
ink = lambda v: float(np.quantile(v, .95) - np.quantile(v, .02)); M = {"px per letter": [v.shape[1] / len(T[i]) for v, i in zip(z, k)], "letters": [len(T[i]) for i in k], "contrast": [ink(v) for v in z],
     "sharp": [np.abs(np.diff(v, axis=1)).max(1).mean() / max(8, ink(v)) for v in z], "stroke dark share": [float((v < (np.quantile(v, .95) + np.quantile(v, .02)) / 2).mean()) for v in z]}
for n, v in M.items():
    v = np.array(v); e = np.quantile(v, np.linspace(0, 1, 7)); print(n)
    for lo, hi in zip(e[:-1], e[1:]): m = (v >= lo) & (v <= hi); print(f"   {lo:7.2f}-{hi:7.2f}  n {m.sum():4d}  ours {100 * a[m].mean():.1f}  OCRia {100 * r[m].mean():.1f}  gap {100 * (r[m] - a[m]).mean():.1f}")
for f in ("rcpt", "coru", "pbox", "comma"):
    y = np.load(D / f"{f}.npz"); print("training", f, len(y["L"]), "px per letter 10/50/90", np.quantile(y["W"] / np.maximum(1, y["L"]), [.1, .5, .9]).round(1))
bad = np.random.default_rng(3).permutation([j for j in range(len(k)) if r[j] and not a[j]])[:48]; H, W = 40, 420; C = np.full((24 * H, 2 * W), 255, np.uint8)
for j, b in enumerate(bad): v = z[b][:, :W - 10]; y, x = j % 24 * H + 4, j // 24 * W + 4; C[y:y + 32, x:x + v.shape[1]] = v
cv2.imwrite("shape_look.png", cv2.resize(C, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)); [print(j, "|", q[k[b]], "|", T[k[b]]) for j, b in enumerate(bad)]
