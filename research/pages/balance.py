"""H82: the receipt checks its own sums. When the readings of the jury clash in the digits of an amount and the winner balances with nothing on the page,
but another reading does (a run of prices added up, a + b, a - b, quantity x price), the other reading is printed. No network, no training."""
import re

AM = re.compile(r"\D{0,4}\d[\d.,]*\d{2}\D{0,2}$")


def value(t):
    """The last amount of a line, as an integer without separators (cents dropped when the token ends in .00 or ,00 after another separator)."""
    w = [x for x in t.split() if AM.match(x)]
    if not w: return None
    d = re.sub(r"[^\d.,]", "", w[-1]); d = re.sub(r"(?<=\d{3})[.,]00$", "", d) if len(re.findall(r"[.,]", d)) > 1 else d; d = re.sub(r"\D", "", d)
    return int(d) if 3 <= len(d) <= 8 and int(d) else None


def qty(t):
    m = re.match(r"\s*(\d{1,2})\s*[xX@]?\s", t + " "); return int(m[1]) if m and 1 < int(m[1]) < 60 else None


def support(v, k, V, Q):
    """How many ways v, on line k, balances with the other amounts V = {line: value}."""
    if v is None: return 0
    o = sorted((j, x) for j, x in V.items() if j != k and x); s = 0; xs = [x for _, x in o]; S = set(xs); up = [x for j, x in o if j < k]; dn = {x for j, x in o if j > k}
    for a in range(len(up)): s += any(sum(up[a:b]) == v for b in range(a + 2, len(up) + 1))          # v is the sum of a run of prices above it
    L = [x for j, x in sorted([*o, (k, v)])]; i = len(up)                                            # v is one price of a run that adds up to something below
    s += sum(sum(L[a:b]) in dn for a in range(i + 1) for b in range(i + 1, len(L) + 1) if b - a >= 2)
    s += any(v - x in S and v - x != x for x in S if x < v)                                          # v = a + b
    return s + any(q * v in S or (v % q == 0 and v // q in S) for q in Q)


def choose(k, t, alts, V, Q):
    """The text to print on line k: t, unless only another reading balances."""
    A = [a for a in alts if value(a) and value(a) != value(t)]
    if A and support(value(t), k, V, Q) == 0:
        b = max((support(value(a), k, V, Q), a) for a in A)
        if b[0] > 0: return b[1]
    return t


def page(rows):
    """[(text, other readings of the same box)] from top to bottom -> texts"""
    V = {k: value(t) for k, (t, _) in enumerate(rows)}; Q = {qty(t) for t, _ in rows} - {None}
    return [choose(k, t, a, V, Q) if a else t for k, (t, a) in enumerate(rows)]
