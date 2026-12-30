"""H145: public-domain texts, Spanish and English, that take the place of Wikipedia (CC BY-SA) in every drawn line.
  python tools/run.py pd_texts fetch     pd_raw/*.txt and pd_raw/sources.json, politely (one file at a time, with a pause)
  python tools/run.py pd_texts build     data_pd/corpus.json + data_pd/SOURCES.csv
Sources
  es, en  Project Gutenberg, from its mirror: only books where EVERY person named in the catalogue (author, translator, editor...) died in 1945 or before
          (80 years after death, the longest term that applies in Spain). At most two books per author. Licence header and footer are cut off.
  es      laws in the BOE open data: legal texts are not subject to copyright (art. 13, Real Decreto Legislativo 1/1996). Source: https://www.boe.es
  en      Federal Register: works of the US government (17 USC 105)
The set copies the SHAPE of the Wikipedia one, never its words: the same number of pieces per language and the same length each, so that quantity is not a difference.
Old Spanish spelling (á, ó, fué) is put in today's: a reader must not learn accents nobody prints."""
import csv, html, json, random, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; RAW, OUT = ROOT / "pd_raw", ROOT / "data_pd"; NB, NL = 70, 150


def get(url, f, *more):
    if f.exists() and f.stat().st_size > 300: return True
    subprocess.run(["curl.exe", "-s", "-f", "-L", "--ssl-no-revoke", "-m", "60", "-A", "many-ocr research (one file at a time)", *more, "-o", str(f), url]); time.sleep(1.5)
    return f.exists() and f.stat().st_size > 300


def books(lang, r):
    o = []; csv.field_size_limit(10 ** 8)
    for b in csv.DictReader(open(RAW / "pg_catalog.csv", encoding="utf-8")):
        if b["Type"] != "Text" or b["Language"] != lang or not b["Authors"].strip(): continue
        who = b["Authors"].split(";"); dead = [re.search(r"-\s*(\d{4})\??(?!\s*BC)", w) for w in who]
        if all(d and int(d[1]) <= 1945 for d in dead): o.append((b["Text#"], re.sub(r"\s+", " ", b["Title"]), b["Authors"]))
    r.shuffle(o); n = {}; k = []
    for b in o:
        a = b[2].split(";")[0]; n[a] = n.get(a, 0) + 1
        if n[a] <= 2: k.append(b)
    print(lang, "books that qualify", len(o), flush=True); return k


def fetch():
    r = random.Random(145); S = []
    for lang in ("es", "en"):
        got = 0
        for i, t, a in books(lang, r):
            if got == NB: break
            f = RAW / f"pg_{lang}_{i}.txt"
            if get(f"https://gutenberg.pglaf.org/cache/epub/{i}/pg{i}.txt", f, "-r", "0-500000"): got += 1; S.append(dict(file=f.name, lang=lang, kind="gutenberg", title=t, who=a, url=f"https://www.gutenberg.org/ebooks/{i}"))
        print(lang, "books", got, flush=True)
    f = RAW / "boe.json"; get("https://www.boe.es/datosabiertos/api/legislacion-consolidada?limit=4000", f, "-H", "Accept: application/json"); L = json.loads(f.read_text(encoding="utf-8"))["data"]; r.shuffle(L); got = 0
    for d in L:
        if got == NL: break
        i = d["identificador"]; f = RAW / f"boe_{i}.txt"
        if get(f"https://www.boe.es/datosabiertos/api/legislacion-consolidada/id/{i}/texto", f, "-H", "Accept: application/xml"): got += 1; S.append(dict(file=f.name, lang="es", kind="boe", title=d["titulo"], who=d["departamento"]["texto"], url=d["url_html_consolidada"]))
    print("laws", got, flush=True); got = 0
    for y in range(2005, 2025):
        f = RAW / f"fr_{y}.json"; get(f"https://www.federalregister.gov/api/v1/documents.json?per_page=40&fields[]=document_number&fields[]=raw_text_url&fields[]=title&fields[]=html_url&conditions[publication_date][year]={y}&conditions[type][]=RULE&conditions[type][]=NOTICE", f, "-g")
        D = json.loads(f.read_text(encoding="utf-8"))["results"]; r.shuffle(D)
        for d in D[:NL // 20 + 1]:
            g = RAW / f"fr_{d['document_number']}.txt"
            if d["raw_text_url"] and get(d["raw_text_url"], g): got += 1; S.append(dict(file=g.name, lang="en", kind="federal register", title=d["title"], who="US Government", url=d["html_url"]))
    print("federal register", got, flush=True); (RAW / "sources.json").write_text(json.dumps(S, ensure_ascii=False, indent=0), encoding="utf-8"); print("FETCHDONE", len(S))


def body(s):
    t = (RAW / s["file"]).read_text(encoding="utf-8", errors="replace")
    if s["kind"] == "gutenberg":
        a = re.search(r"\*\*\* ?START OF.*?\*\*\*", t, re.S); b = re.search(r"\*\*\* ?END OF", t)
        if not a: return ""
        t = t[a.end():b.start() if b else len(t)]; t = t[len(t) // 20:-len(t) // 20]; t = re.sub(r"\[[^\]]{0,400}\]", " ", t).replace("_", "").replace("--", " - ")
        if re.search(r"gutenberg", t, re.I): t = re.sub(r"[^\n]*gutenberg[^\n]*", " ", t, flags=re.I)
        if s["lang"] == "es":
            t = re.sub(r"\b([áóéÁÓÉ])\b", lambda m: "aoeAOE"["áóéÁÓÉ".index(m[1])], t)
            t = re.sub(r"\b([Ff]u|[Vv]i|[Dd]i)([éó])\b", lambda m: m[1] + "eo"["éó".index(m[2])], t); t = re.sub(r"\b([Ff])uí\b", r"\1ui", t)
    elif s["kind"] == "boe": t = " ".join(re.findall(r"<p\b[^>]*>(.*?)</p>", t, re.S)); t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    else: t = html.unescape(re.sub(r"<[^>]+>", " ", t)); t = re.sub(r"[-=_.]{4,}|\[+Page \d+\]+|\[?From the Federal Register Online[^\]]{0,120}\]", " ", t)
    return re.sub(r"\s+", " ", t)


def build():
    from data import D, clean
    old = json.loads((D / "corpus.json").read_text(encoding="utf-8")); es = lambda t: len(re.findall(r"\b(de|la|el|los|en|y|que|del)\b", t)) > len(re.findall(r"\b(the|of|and|in|to|was|is)\b", t))
    size = {"es": [], "en": []}; [size["es" if es(t) else "en"].append(len(t)) for t in old]
    S = json.loads((RAW / "sources.json").read_text(encoding="utf-8")); r = random.Random(146); P = {}
    for s in S:
        t = clean(body(s))
        if len(t) > 6000: P.setdefault((s["lang"], s["kind"]), []).append((s, t))
    w = {t[i:i + 60] for t in old for i in range(0, len(t) - 60, 1)}; bad = lambda v: any(v[i:i + 60] in w for i in range(0, len(v) - 60, 30)); out, used = [], {}
    for lang, Z in size.items():
        K = [k for k in P if k[0] == lang]
        for i, n in enumerate(Z):
            while True:
                s, t = r.choice(P[K[i % len(K)]]); a = r.randrange(max(1, len(t) - n - 40)); v = t[a:a + n + 40].partition(" ")[2][:n].strip()
                if not bad(v): break                      # a quotation that Wikipedia also has: another piece
            assert len(v) > 60 or n < 100, (n, len(v)); out.append(v); used[s["file"]] = used.get(s["file"], 0) + 1
    hit = sum(map(bad, out))
    OUT.mkdir(exist_ok=True); (OUT / "corpus.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "SOURCES.csv", "w", encoding="utf-8", newline="") as f:
        c = csv.writer(f); c.writerow(["kind", "language", "title", "people", "address", "pieces"]); [c.writerow([s["kind"], s["lang"], s["title"], s["who"], s["url"], used[s["file"]]]) for s in S if s["file"] in used]
    q = lambda T: dict(pieces=len(T), letters=sum(map(len, T)), digits=round(100 * sum(c.isdigit() for t in T for c in t) / sum(map(len, T)), 2), capitals=round(100 * sum(c.isupper() for t in T for c in t) / sum(map(len, T)), 2), accents=round(100 * sum(c in "áéíóúüñÁÉÍÓÚÜÑ" for t in T for c in t) / sum(map(len, T)), 2), words=len({x for t in T for x in t.split()}))
    print("wikipedia", {k: len(v) for k, v in size.items()}, q(old)); print("public domain", {k: len(v) for k, v in P.items()}, q(out)); print("pieces that share 60 letters in a row with the Wikipedia set", hit); print("PDBUILD")


if __name__ == "__main__": fetch() if sys.argv[1] == "fetch" else build()
