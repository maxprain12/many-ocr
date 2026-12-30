"""Composite symbols: frequent groups of characters read as ONE class.

CTC needs an empty frame between two equal characters, so tight runs such as ",000" or "ll" lose characters. Giving the group
its own class removes that need, and reading costs only a few more outputs in the last layer. Classes 1..len(CHARS) are the
characters, as always; the groups come after them, so old checkpoints and the text of any reader stay valid."""
import re

import numpy as np

from data import CHARS, NCLS

SYMS = [",000", ".000", "000", "00"] + [c * 2 for c in "123456789"] + [c * 2 for c in "abcdefglmnoprstuz"] + [c * 2 for c in "ABCDEFGLMNOPRSTUZ"]
NSYM = NCLS + len(SYMS)
TOK = [""] + list(CHARS) + SYMS                       # class -> text
_ID = {s: NCLS + i for i, s in enumerate(SYMS)}
_RE = re.compile("|".join(re.escape(s) for s in sorted(SYMS, key=len, reverse=True)))
_ONE = {c: i + 1 for i, c in enumerate(CHARS)}


def encode(s):
    """Greedy, longest group first, left to right."""
    out, p = [], 0
    for m in _RE.finditer(s):
        out += [_ONE[c] for c in s[p:m.start()]] + [_ID[m.group()]]; p = m.end()
    return out + [_ONE[c] for c in s[p:]]


def recode(Y, L):
    """Character labels (N,S padded with 0) -> labels with groups, same shape and never longer."""
    Z, M = np.zeros_like(Y), np.zeros_like(L)
    for i in range(len(L)):
        t = encode("".join(CHARS[c - 1] for c in Y[i, :L[i]])); Z[i, :len(t)] = t; M[i] = len(t)
    return Z, M
