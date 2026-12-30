"""record_lines.py VERSION "note": append results/lines.csv to history/history.jsonl, keep the chart and a snapshot. Append-only."""
import csv, json, shutil, sys
from datetime import datetime
from pathlib import Path

R = Path(__file__).resolve().parents[1]; H = R / "history"; v, note = sys.argv[1:3]
rows = list(csv.DictReader(open(R / "results/lines.csv", encoding="utf-8")))
n = max(int(p.name[:3]) for p in (H / "charts").iterdir() if p.name[:3].isdigit()) + 1; c = H / f"charts/{n:03d}_{v}.svg"; s = H / f"snapshots/{n:03d}_{v}"
assert not c.exists() and not s.exists(); shutil.copy(R / "docs/pareto.svg", c); s.mkdir(parents=True)
for f in [f for d in ("benchmark", "research", "tools") for f in R.glob(d + "/**/*.py")] + list(R.glob("run_v*.cmd")) + [R / "article.md", R / "README.md", R / "docs/REGISTRO.md", R / "results/lines.csv", R / "results_val.json"]: shutil.copy(f, s / f.name)
for f in sys.argv[3:]: shutil.copy(R / f, s / Path(f).name)
with open(H / "history.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(dict(at=datetime.now().isoformat(timespec="seconds"), version=v, note=note, chart=c.name, rows=rows), ensure_ascii=False) + "\n")
print(c.name, len(rows))
