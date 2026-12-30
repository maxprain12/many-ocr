"""Runs any script of this repository by its name, from the root, with every folder importable.

  python tools/run.py                     list the scripts, one line each
  python tools/run.py train3 NAME --rcpt  same as "python train3.py NAME --rcpt" when all of them lived in one folder

Data, weights and results are read and written at the root (data/, ckpt/, onnx/, results/), which git ignores except results/.
"""
import ast, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = [ROOT / "benchmark", *sorted(p for p in (ROOT / "research").iterdir() if p.is_dir()), ROOT / "tools", ROOT / "tests"]


def scripts():
    return {f.stem: f for d in DIRS for f in sorted(d.glob("*.py")) if f != Path(__file__).resolve()}


def main():
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    S = scripts(); a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help", "--list"):
        print(__doc__); last = None
        for n, f in S.items():
            d = f.parent.relative_to(ROOT).as_posix()
            if d != last: print(f"\n{d}/"); last = d
            doc = ast.get_docstring(ast.parse(f.read_text(encoding="utf-8-sig"))) or ""; print(f"  {n:16}{doc.splitlines()[0][:100] if doc else ''}")
        return 0
    n = Path(a[0]).stem
    if n not in S: print(f"no script called {n}; python tools/run.py lists them", file=sys.stderr); return 2
    path = os.pathsep.join([*map(str, DIRS), str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
    return subprocess.call([sys.executable, str(S[n]), *a[1:]], cwd=ROOT, env=dict(os.environ, PYTHONPATH=path, PYTHONUNBUFFERED="1"))


if __name__ == "__main__": sys.exit(main())
