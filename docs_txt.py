"""Small helpers for the round notes (docs_rNN.py): replace exactly once, or stop."""
from pathlib import Path
def rd(f): return Path(f).read_text(encoding="utf-8-sig")
def wr(f, s): Path(f).write_text(s, encoding="utf-8", newline="\n")
def once(s, a, b): assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)
def line(s, a, b): assert s.count(a) == 1, (s.count(a), a[:90]); i = s.index(a); j = s.find("\n", i); return s[:i] + b + (s[j:] if j >= 0 else "")
