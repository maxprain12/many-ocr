"""Collect every measured system into results/lines.csv (the table behind the README and the chart).  python tools/run.py collect"""
import csv, json
from data import ROOT
J = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8")) if (ROOT / f).exists() else {}
OURS = {"small": "many-ocr reader S", "big:big": "many-ocr reader B", "small+diffusion2": "many-ocr-02", "small+plain2": "many-ocr S + refiner, no diffusion", "v3_real": "many-ocr-03 reader", "v4_nophoto": "many-ocr-04 reader", "v4_nophoto@look": "many-ocr-05", "v4_nophoto@v6_big": "many-ocr-06", "v8_long@v6_big~vote": "many-ocr-07", "v8_long@v6_big~rd_diffline_s0:1": "many-ocr-08", "pb_10@pb_b~pb_diff_s0:1": "many-ocr-09", "pb_10@pb_b~pb_diff_s0:1#q8": "many-ocr-12", "wj_b10@wj_bb~fd_diff_s0:1#q8": "many-ocr-13", "pb_10@pb_b~pb_diff_s0:1+eye#q8": "many-ocr-14", "shk+#q8": "many-ocr-16", "far17#q8": "many-ocr-17", "long18#q8": "many-ocr-18"}
rows = []
def add(s, st, r, ms): rows.append(dict(system=s, set=st, line_acc=round(r["line_acc"], 2), cer=round(r["cer"], 2), ms=round(ms, 2)))
for f, name in ((J("results_real_ref.json"), lambda k: k), (J("results_real_test.json"), lambda k: OURS.get(k, "many-ocr " + k)), ({"OCRia-nano-1.5 latin": J("results_ocria.json").get("real")}, lambda k: k)):
    for k, r in f.items():
        for s in ("sroie", "cord"): add(name(k), s, r[s], r["ms_mean"])
for k, r in J("results_ref.json").items(): add(k, "synthetic", r, r["ms_mean"])
o = J("results_ocria.json")["synthetic"]; add("OCRia-nano-1.5 latin", "synthetic", o["synthetic"], o["ms_mean"])
for k, r in J("results.json").items():
    n = {"reader-small": OURS["small"], "reader-big": OURS["big:big"]}.get(k) or (OURS["small+diffusion2"] if k.startswith("diffusion (gated, K=1") else OURS["small+plain2"] if k.startswith("plain (gated") else None)
    if n: add(n, "synthetic", r, r["ms_mean"])
for k, r in J("results_synth.json").items(): add(OURS.get(k, k), "synthetic", r, r["ms_mean"])
(ROOT / "results").mkdir(exist_ok=True)
with open(ROOT / "results/lines.csv", "w", newline="\n", encoding="utf-8") as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
