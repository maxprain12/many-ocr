"""What the labels of the new photographs look like (29-12), before trusting lb_10: accents kept, and which decimal mark wins."""
import re, sys
from collections import Counter

import numpy as np

from data import D, STOI

sys.stdout.reconfigure(encoding="utf-8")
ITOS = {i: c for c, i in STOI.items()}
WORDS = ("Incluído", "Incluido", "Includo", "Descrição", "Descricao", "Descriço", "Preço", "Preco", "Preo", "Crédito", "Credito", "Número", "Numero", "Nmero")
for s in ("wpt", "wbig", "coru", "gbig"):
    z = np.load(D / f"{s}.npz"); Y, L = z["Y"], z["L"]; t = ["".join(ITOS[int(c)] for c in y[:l]) for y, l in zip(Y, L)]
    c = Counter()
    for a in t:
        c["accent"] += bool(re.search("[áéíóúçÁÉÍÓÚÇñÑ]", a)); c["comma dd"] += bool(re.search(r"\d,\d\d(?!\d)", a)); c["point dd"] += bool(re.search(r"\d\.\d\d(?!\d)", a))
        for w in WORDS: c[w] += w.lower() in a.lower()
    print(s, len(t), dict(c), flush=True)
