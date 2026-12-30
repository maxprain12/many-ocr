"""many-ocr-18 as the fast mode of the package, built APART (pkg18/) and moved into many_ocr/ only if it passes.
  python tools/run.py pack18 stage      pkg18/{many_ocr,tests}: the package with two model files more; the nine old ones and the accurate mode stay byte for byte
  python tools/run.py pack18 judge      fast mode of 193 photographs (srd), 18 against 12, read the same day; and the accurate mode, that must not change
Written before looking (30-12). The owner's rule: publish only if the tests pass and the words F1 of srd does not go down by more than 0.3. The limit does not move afterwards."""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; S = ROOT / "pkg18"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def once(t, a, b): assert t.count(a) == 1, (t.count(a), a[:80]); return t.replace(a, b)


def stage():
    (S / "many_ocr").mkdir(parents=True, exist_ok=True); rd = lambda p: p.read_text(encoding="utf-8")
    e = rd(ROOT / "many_ocr/engine.py")
    if '"read_e"' not in e:
        e = once(e, "fast      many-ocr-12:", "fast      many-ocr-18:"); e = once(e, 'FAST = ("read_a", "big_a", "fix_a")', 'FAST = ("read_e", "big_c", "fix_a")')
    (S / "many_ocr/engine.py").write_text(e, encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, "tools/mk_pkg.py", str(S)], cwd=ROOT, check=True); shutil.copyfile(ROOT / "tests/test_package.py", S / "tests/test_package.py")
    for f in sorted((ROOT / "many_ocr/models").glob("*.onnx")): assert sha(f) == sha(S / "many_ocr/models" / f.name), f.name
    d = ROOT / "many_ocr18"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(S / "many_ocr", d, ignore=shutil.ignore_patterns("__pycache__")); print("STAGED", sorted(f.name for f in d.glob("models/*.onnx")))


def judge():
    from field import MONEY, f1, files, score, truth
    A, B = (json.loads((ROOT / f"results_field_srd_ours_{t}.json").read_text(encoding="utf-8")) for t in ("p12", "p18")); assert [a["file"] for a in A] == [b["file"] for b in B] and len(A) == 193
    W = {f.name: truth(f) for f in files("srd")}; W = [W[a["file"]] for a in A]; k = list(A[0]["read"])[0]; k2 = list(A[0]["read"])[1]; i = np.random.default_rng(0).integers(0, 193, (4000, 193))
    for n, only in (("words", None), ("amounts", MONEY)):
        a, b = (score(W, [r["read"][k] for r in R], only) for R in (A, B)); d = f1(b) - f1(a); print(f"srd {n}: 12 {f1(a):.2f}  18 {f1(b):.2f}  18 - 12 {d:+.2f}+-{(f1(b, i) - f1(a, i)).std():.2f}")
        if n == "words": ok = d >= -.3
    same = sum(a["read"][k2] == b["read"][k2] for a, b in zip(A, B)); print("accurate mode identical pictures", same, "of 193"); print("JUDGE", "PASS" if ok and same == 193 else "FAIL")


dict(stage=stage, judge=judge)[sys.argv[1]]()
