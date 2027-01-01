// The invoice portal: files in, a queue that reads them in this browser, a table that adds them up, and a page to check each one against its original.
import { grey } from "./engine.js";
import { twin, place, grid, money } from "./twin.js";
import { build, dto, value, checks, reasons, status, twinKey, FIELDS, NUMBERS, DATES, LOW } from "./dto.js";
import { entries, isZip } from "./unzip.js";
import * as store from "./store.js";
import { WORDS } from "./portal-words.js";

const $ = id => document.getElementById(id), NS = "http://www.w3.org/2000/svg", LIMIT = 80e6, PIXELS = 16e6, ROWS = 150, PICTURE = /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif)$/i, PDF = /\.pdf$/i;
const put = (e, kids) => { e.append(...kids.flat().filter(k => k !== null && k !== undefined && k !== false)); return e; };
const el = (tag, props = {}, ...kids) => { const { data, aria, ...p } = props, e = Object.assign(document.createElement(tag), p); for (const [k, v] of Object.entries(data || {})) e.dataset[k] = v; for (const [k, v] of Object.entries(aria || {})) e.setAttribute(k === "role" ? k : "aria-" + k, v); return put(e, kids); };
const svg = (tag, at = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(at)) e.setAttribute(k, v); return put(e, kids); };
const icon = d => svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, svg("path", { d })), I = { left: "m15 5-7 7 7 7", right: "m9 5 7 7-7 7", plus: "M12 5v14M5 12h14", minus: "M5 12h14", pen: "M4 20h4L19 9l-4-4L4 16zM13.5 6.5l4 4", bin: "M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13", ok: "m5 12.5 4.5 4.5L19 7.5" };

let lang = "en", docs = [], twice = new Set(), F = { q: "", when: "", state: "", who: "", cur: "", sort: "added", down: true, rows: ROWS }, view = null;
const t = () => WORDS[lang], loc = () => lang === "es" ? "es-ES" : "en-GB";
const cash = (v, c) => v === null || v === undefined ? "" : v.toLocaleString(loc(), { minimumFractionDigits: 2, maximumFractionDigits: 2, useGrouping: "always", ...(c ? { style: "currency", currency: c } : {}) });
const day = (d, long) => d ? new Date(d + "T12:00").toLocaleDateString(loc(), long ? { day: "numeric", month: "long", year: "numeric" } : { day: "2-digit", month: "2-digit", year: "numeric" }) : "", month = (m, o = { month: "short" }) => new Date(m + "-15T12:00").toLocaleDateString(loc(), o).replace(".", "");
const bare = s => String(s ?? "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase(), shown = (doc, k, v = value(doc, k)) => v === null ? "" : NUMBERS.has(k) ? cash(v, doc.currency) : DATES.has(k) ? day(v, true) : k === "payment_method" ? t().pay[v] || v : String(v);
const say = (s, keep) => { const b = $("toast"); b.replaceChildren(el("span", { textContent: s.trim() }), el("button", { type: "button", className: "text", textContent: t().close, onclick: () => { b.hidden = true; } })); b.hidden = false; clearTimeout(say.t); if (!keep) say.t = setTimeout(() => { b.hidden = true; }, 7000); };
const give = (blob, name) => { const a = el("a", { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2e4); };
const spare = f => ("requestIdleCallback" in window ? requestIdleCallback(f, { timeout: 400 }) : setTimeout(f, 60));

// ---------------------------------------------------------------- the list
const room = new BroadcastChannel("many-ocr-portal"), tell = () => room.postMessage("changed");
async function load() { docs = (await store.docs()).sort((a, b) => a.added - b.added || a.n - b.n); mark(); }
/** The second file of the same invoice does not count: the first one that came in does */
function mark() { const seen = new Set(); twice = new Set(); for (const d of docs) { const k = d.state === "done" && twinKey(d); if (!k) continue; if (seen.has(k)) twice.add(d.id); seen.add(k); } }
const stateOf = d => status(d, twice.has(d.id)), byId = id => docs.find(d => d.id === id);
room.onmessage = async () => { if (queue.on) return; await load(); if (view && !byId(view.id)) return go(""); draw(); };

// ---------------------------------------------------------------- files in
const sha = async blob => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", await blob.arrayBuffer())), b => b.toString(16).padStart(2, "0")).join("");
let opening = null;
async function take(files) {
  if (!store.ready) return say(t().noStore, true); files = [...files]; const known = new Set(docs.map(d => d.sha)), out = { added: 0, known: 0, skipped: [], large: [], locked: [], bad: [] }, now = Date.now(); let n = 0;
  const one = async (blob, path, archive) => {
    if (blob.size > LIMIT) return out.large.push(path); const key = await sha(blob); if (known.has(key)) return out.known++; known.add(key);
    const doc = { id: crypto.randomUUID(), sha: key, path, name: path.split("/").pop(), archive, size: blob.size, added: now, n: n++, state: "queued", why: null, edits: {}, reviewed: false, fields: {}, lines: [], said: [], pages: [], numbers: [], currency: null, type: "invoice" };
    await store.add(doc, blob); docs.push(doc); out.added++; if (out.added % 8 === 1) later();
  };
  try {
    for (const f of files) {
      if (!isZip(new Uint8Array(await f.slice(0, 4).arrayBuffer()))) { if (PDF.test(f.name) || PICTURE.test(f.name) || /^image\/|pdf$/.test(f.type)) await one(f, f.name || "photo.jpg", null); else out.skipped.push(f.name); continue; }
      let E; try { E = (await entries(f)).filter(e => !/\/$|(^|\/)(__MACOSX\/|\.|Thumbs\.db$|desktop\.ini$)/i.test(e.name)); } catch { out.bad.push(f.name); continue; }
      for (const [i, e] of E.entries()) {
        opening = [i + 1, E.length]; bar(); const name = e.name.split("/").pop(); if (!PDF.test(name) && !PICTURE.test(name)) { out.skipped.push(name); continue; } if (e.locked) { out.locked.push(name); continue; }
        let b; try { b = await e.bytes(LIMIT); } catch (x) { (x.message === "big" ? out.large : out.skipped).push(name); continue; } await one(b, e.name, f.name);
      }
    }
  } catch (x) { say(x?.name === "QuotaExceededError" ? t().full : t().noStore, true); opening = null; draw(); run(); return; }
  opening = null; const w = t(); say((out.added ? w.added(out.added) : "") + (out.known ? w.known(out.known) : "") + (out.skipped.length ? w.skipped(out.skipped) : "") + (out.large.length ? w.large(out.large) : "") + (out.locked.length ? w.locked(out.locked) : "") + out.bad.map(w.badZip).join(""), out.bad.length > 0);
  tell(); draw(); run();
}

// ---------------------------------------------------------------- the queue: one page at a time for each reader
class Reader {
  constructor() { this.jobs = new Map(); this.n = 0; this.w = new Worker("worker.js", { type: "module" }); this.ready = new Promise((ok, no) => { this.w.onmessage = ({ data: m }) => { if (m.is === "loading") { if (!queue.part || m.part > queue.part) { queue.part = m.part; bar(); } } else if (m.is === "ready") { queue.part = 1; ok(); } else if (m.is === "broken") no(new Error("broken")); else if (m.is === "page" || m.is === "failed") { const f = this.jobs.get(m.id); this.jobs.delete(m.id); f?.(m); } }; this.w.onerror = () => { no(new Error("broken")); for (const f of this.jobs.values()) f({ is: "failed" }); this.jobs.clear(); }; }); this.ready.catch(() => {}); }
  async read(c, layer) { const g = grey(c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, c.width, c.height).data, c.width, c.height), known = layer ? (await layer(g)).page || null : null, t0 = performance.now(); if (!known) await this.ready; const m = await new Promise((ok, no) => { const id = ++this.n; this.jobs.set(id, m => m.is === "page" ? ok(m) : no(new Error("failed"))); this.w.postMessage({ id, w: g.w, h: g.h, d: g.d, known }, [g.d.buffer]); }); if (known) m.ms = performance.now() - t0; return m; }
}
const queue = { on: false, paused: false, part: 0, broken: false, elsewhere: false, readers: [], done: 0, first: 0 };
const waiting = () => docs.filter(d => d.state === "queued" || d.state === "reading");
const crew = () => (navigator.hardwareConcurrency || 2) >= 8 && (navigator.deviceMemory || 8) >= 8 ? 2 : 1;

async function run() {
  if (queue.on || queue.paused || queue.broken || !waiting().length) return bar(); queue.on = true; queue.elsewhere = true; const slow = setTimeout(bar, 400), work = async () => {
    clearTimeout(slow); queue.elsewhere = false; await load(); for (const d of docs) if (d.state === "reading") d.state = "queued";                     // left halfway by a tab that was closed
    queue.done = 0; queue.first = 0; draw(); const N = Math.min(crew(), waiting().length);
    await Promise.all(Array.from({ length: N }, async (_, i) => {
      if (i) await queue.readers[0]?.ready.catch(() => {}); if (queue.broken) return; const r = queue.readers[i] ??= new Reader();                      // the second one finds the networks already downloaded
      for (;;) { if (queue.paused || queue.broken) return; const d = docs.find(d => d.state === "queued"); if (!d) return; d.state = "reading"; later(); try { await job(d, r); } catch (x) { if (x.message === "broken") { d.state = "queued"; queue.broken = true; return; } if (x?.name === "QuotaExceededError") { d.state = "queued"; queue.paused = true; say(t().full, true); return; } d.state = "failed"; d.why = x.message === "locked" ? "locked" : x.message === "bad" ? "bad" : "failed"; if (byId(d.id)) await store.save(d).catch(() => {}); } queue.done++; mark(); later(); }
    }));
  };
  try { await (navigator.locks ? navigator.locks.request("many-ocr-portal", work) : work()); } catch { say(t().noStore, true); } finally { queue.on = false; queue.elsewhere = false; tell(); draw(); } if (!queue.paused && !queue.broken && docs.some(d => d.state === "queued")) run();
}

/** The pages of a file as pictures, one after another */
async function* pages(blob, away) {
  const head = new TextDecoder("latin1").decode(await blob.slice(0, 1024).arrayBuffer());
  if (!head.includes("%PDF-")) { let b; try { b = await createImageBitmap(blob); } catch { throw new Error("bad"); } yield { count: 1, canvas: shrink(b) }; return; }
  let P; try { P = await (await import("./pdf.js")).open(new Uint8Array(await blob.arrayBuffer()), away); } catch (x) { throw new Error(x?.name === "PasswordException" ? "locked" : "bad"); }
  try { for (let n = 1; n <= P.count; n++) yield { count: P.count, canvas: await P.draw(n), layer: g => P.text(n, g) }; } finally { P.close(); }
}
function shrink(b) { const z = Math.min(1, Math.sqrt(PIXELS / (b.width * b.height))), c = el("canvas", { width: Math.max(1, Math.round(b.width * z)), height: Math.max(1, Math.round(b.height * z)) }), x = c.getContext("2d", { willReadFrequently: true }); x.imageSmoothingQuality = "high"; x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.drawImage(b, 0, 0, c.width, c.height); b.close(); return c; }
async function job(d, reader) {
  const blob = await store.file(d.id); if (!blob) throw new Error("bad"); const P = [], size = []; let ms = 0, thumb = null;
  for await (const { canvas: c, layer } of pages(blob, true)) {
    size.push({ w: c.width, h: c.height }); if (!thumb) { const k = el("canvas", { width: 72, height: 96 }), x = k.getContext("2d"), z = Math.max(72 / c.width, 96 / c.height); x.imageSmoothingQuality = "high"; x.fillStyle = "#fff"; x.fillRect(0, 0, 72, 96); x.drawImage(c, (72 - c.width * z) / 2, 0, c.width * z, c.height * z); thumb = k.toDataURL("image/jpeg", .75); }
    const m = await reader.read(c, d.ocr ? null : layer); c.width = c.height = 0; if (!queue.first) queue.first = performance.now() - m.ms; ms += m.ms; P.push({ page: m.page, pics: m.pics }); if (!byId(d.id)) return;
  }
  Object.assign(d, build(P), { state: "done", why: null, pages: size, by: P.map(p => p.page.source || "many-ocr"), thumb, seconds: +(ms / 1000).toFixed(2) }); await store.save(d, P); if (view?.id === d.id) detail();
}

// ---------------------------------------------------------------- drawing
let due = 0; const later = () => { if (!due) due = setTimeout(() => { due = 0; draw(); }, 250); };
/** Progress of the queue: it can change many times a second, so it is drawn alone */
function bar() {
  const b = $("bar"); if (!b) return; const w = waiting().length, all = queue.done + w; let s = null, p = null, btn = null;
  if (opening) { s = t().adding(...opening); p = opening[0] / opening[1]; } else if (queue.broken) s = t().broken; else if (!w) { b.hidden = true; return; } else if (queue.paused) { s = t().paused(w); btn = [t().resume, () => { queue.paused = false; run(); draw(); }]; } else if (queue.elsewhere) s = t().elsewhere;
  else if (queue.part < 1) { s = t().loading(Math.floor(queue.part * 100)); p = queue.part; } else { const each = queue.done ? (performance.now() - queue.first) / queue.done : 0; s = t().reading(Math.min(queue.done + 1, all), all) + (queue.done > 1 ? ", " + t().eta(each * w / 1000) : ""); p = queue.done / all; }
  if (!btn && !opening && !queue.broken && !queue.elsewhere) btn = [t().pause, () => { queue.paused = true; draw(); }];
  b.hidden = false; b.classList.toggle("bad", queue.broken); b.replaceChildren(...[el("span", { textContent: s }), btn && el("button", { type: "button", className: "text", textContent: btn[0], onclick: btn[1] }), p !== null && (() => { const i = el("i"); i.style.width = p * 100 + "%"; return el("span", { className: "track" }, i); })()].filter(Boolean));
}
function draw() {
  const m = $("main"), had = document.activeElement?.id, at = had && "selectionStart" in document.activeElement && document.activeElement.type === "text" ? document.activeElement.selectionStart : null; if (view) { bar(); head(); return; }
  document.body.classList.toggle("blank", !docs.length); document.title = t().title; m.className = docs.length ? "board" : "start"; m.replaceChildren(...(docs.length ? board() : start())); bar(); stored();
  if (had && $(had) && $(had) !== document.activeElement) { $(had).focus({ preventScroll: true }); if (at !== null) $(had).setSelectionRange(at, at); }
}
async function stored() { const e = await navigator.storage?.estimate?.().catch(() => null), mb = docs.reduce((s, d) => s + d.size, 0) / 1e6; $("room").textContent = docs.length && e ? t().room(mb.toLocaleString(loc(), { maximumFractionDigits: 1, minimumFractionDigits: 1 }) + " MB") : ""; }
const pick = () => $("files").click(), button = (s, f, c = "btn", more = {}) => el("button", { type: "button", className: c, textContent: s, onclick: f, ...more });

function start() {
  const w = t(); return [el("h1", {}, el("span", { textContent: w.h1a }), " ", el("em", { textContent: w.h1b })), el("p", { className: "lead", textContent: w.lead }),
    el("section", { className: "well" }, el("div", { className: "sheets", aria: { hidden: "true" } }, el("i"), el("i"), el("i")), el("p", { className: "ask", textContent: w.drop }), el("div", { className: "go" }, button(w.choose, pick, "btn", { id: "add" }), button(w.sample, sample, "btn quiet", { id: "sample" })), el("div", { id: "bar", hidden: true })), el("p", { className: "kept", textContent: w.kept })];
}
async function sample() { try { const r = await fetch("samples/invoices.zip"); if (!r.ok) throw 0; const b = await r.blob(); take([new File([b], "invoices.zip")]); } catch { say(t().broken, true); } }

const inTime = (d, k) => { if (!k) return true; const v = value(d, "issue_date"); if (!v) return false; const q = k.match(/^(\d{4})-Q(\d)$/); return q ? v.slice(0, 4) === q[1] && Math.ceil(+v.slice(5, 7) / 3) === +q[2] : v.startsWith(k); };
const firm = d => value(d, "issuer"), firmKey = d => bare(value(d, "issuer_tax_id") || firm(d)).replace(/[^a-z0-9]/g, "");
function chosen() {
  const q = bare(F.q).trim(), L = docs.filter(d => inTime(d, F.when) && (!F.who || firmKey(d) === F.who) && (!q || bare([firm(d), value(d, "issuer_tax_id"), value(d, "number"), d.name, value(d, "customer"), value(d, "total")].join(" ")).includes(q)) && (!F.state || (F.state === "review" ? ["review", "failed"].includes(stateOf(d)) : ["ready", "reviewed"].includes(stateOf(d)))));
  const key = { added: d => d.added * 1e4 + d.n, who: d => bare(firm(d) || "~"), number: d => bare(value(d, "number") || "~"), date: d => value(d, "issue_date") || "", subtotal: d => value(d, "subtotal") ?? -1e12, tax: d => value(d, "tax") ?? -1e12, total: d => value(d, "total") ?? -1e12, state: d => ["review", "failed", "reading", "queued", "ready", "reviewed"].indexOf(stateOf(d)) }[F.sort], s = F.down ? 1 : -1;
  return L.sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * s || a.added - b.added || a.n - b.n; });
}
function board() {
  const w = t(), L = chosen(), done = L.filter(d => d.state === "done"), tally = {}; for (const d of docs) if (d.currency) tally[d.currency] = (tally[d.currency] || 0) + 1; const curs = Object.keys(tally).sort((a, b) => tally[b] - tally[a]), cur = curs.includes(F.cur) ? F.cur : curs[0] || null;
  const own = done.filter(d => !d.currency || d.currency === cur), sum = own.filter(d => !twice.has(d.id) && value(d, "total") !== null), add = k => sum.reduce((s, d) => s + (value(d, k) ?? 0), 0), gaps = sum.filter(d => value(d, "subtotal") === null || value(d, "tax") === null).length;
  const doubt = sum.filter(d => stateOf(d) === "review").length, notes = [w.counted(sum.length), doubt && w.doubt(doubt), own.some(d => twice.has(d.id)) && w.left(own.filter(d => twice.has(d.id)).length), own.some(d => value(d, "total") === null) && w.noTotal(own.filter(d => value(d, "total") === null).length), gaps && w.noTax(gaps), done.length > own.length && w.otherCur(done.length - own.length)].filter(Boolean);
  const again = f => (...a) => { f(...a); F.rows = ROWS; draw(); }, select = (id, label, v, O, f) => { const s = el("select", { id, onchange: again(e => f(e.target.value)) }, ...O.map(([k, x]) => el("option", { value: k, textContent: x }))); s.value = v; s.setAttribute("aria-label", label); return s; };
  const months = [...new Set(docs.map(d => value(d, "issue_date")?.slice(0, 7)).filter(Boolean))].sort().reverse(), quarters = [...new Set(months.map(m => `${m.slice(0, 4)}-Q${Math.ceil(+m.slice(5) / 3)}`))], review = docs.filter(d => ["review", "failed"].includes(stateOf(d))).length, ready = docs.filter(d => ["ready", "reviewed"].includes(stateOf(d))).length;
  const menu = el("details", { className: "menu" }, el("summary", { className: "btn quiet", textContent: w.exp }), el("div", {}, ...[[w.csv, () => sheet(L)], [w.csvLines, () => sheetLines(L)], [w.json, () => give(new Blob([JSON.stringify(done.map(d => dto(d, twice.has(d.id))), null, 2)], { type: "application/json" }), "invoices.json")], [w.zip, () => everything(L)]].map(([s, f]) => button(s, () => { menu.open = false; f(); }, "", { disabled: !done.length })), button(w.wipe, () => { menu.open = false; ask(w.wipeAsk(docs.length), async () => { queue.paused = true; await store.clear(); docs = []; queue.paused = false; mark(); tell(); draw(); }); }, "danger")));
  return [
    el("div", { className: "top" }, el("h1", { textContent: w.invoices }), el("div", { className: "acts" }, menu, button(w.add, pick, "btn", { id: "add" }))), el("div", { id: "bar", hidden: true }),
    el("div", { className: "filters" }, el("input", { id: "q", type: "text", placeholder: w.search, value: F.q, autocomplete: "off", aria: { label: w.search }, oninput: again(e => { F.q = e.target.value; }) }),
      select("when", w.period, F.when, [["", w.all], ...quarters.map(q => [q, w.quarter(q.slice(-1), q.slice(0, 4))]), ...months.map(m => [m, month(m, { month: "long", year: "numeric" })])], v => { F.when = v; }), curs.length > 1 && select("cur", w.currency, cur, curs.map(c => [c, c]), v => { F.cur = v; }),
      el("div", { className: "seg", aria: { role: "group", label: w.states } }, ...[["", w.sAll, docs.length], ["review", w.sReview, review], ["ready", w.sReady, ready]].map(([k, s, n]) => el("button", { type: "button", id: "s-" + (k || "all"), aria: { pressed: F.state === k }, onclick: again(() => { F.state = k; }) }, s, el("b", { textContent: n })))),
      F.who && button(`${firm(docs.find(d => firmKey(d) === F.who) || {}) || ""}`, again(() => { F.who = ""; }), "chip", { title: w.clear })),
    el("section", { className: "sums" },
      el("div", { className: "sum" }, el("div", {}, el("p", { className: "k", textContent: w.total }), el("p", { className: "v", textContent: cash(add("total"), cur) })), el("dl", {}, el("div", {}, el("dt", { textContent: w.subtotal }), el("dd", { textContent: cash(add("subtotal"), cur) })), el("div", {}, el("dt", { textContent: w.tax }), el("dd", { textContent: cash(add("tax"), cur) }))), el("p", { className: "n", textContent: notes.join(", ") + "." })),
      el("div", { className: "plot" }, el("h2", { textContent: w.byMonth }), columns(sum, cur)), el("div", { className: "plot" }, el("h2", { textContent: w.byIssuer }), ranking(sum, cur))),
    table(L)];
}
function columns(S, cur) {
  const M = {}; for (const d of S) { const m = value(d, "issue_date")?.slice(0, 7); if (m) { M[m] ??= [0, 0]; M[m][0] += value(d, "total"); M[m][1] += value(d, "tax") ?? 0; } } let K = Object.keys(M).sort(); if (!K.length) return el("p", { className: "none", textContent: t().noDate });
  const all = []; for (let [y, m] = K[0].split("-").map(Number), n = 0; n < 60; n++) { const k = `${y}-${String(m).padStart(2, "0")}`; all.push(k); if (k >= K[K.length - 1]) break; if (++m > 12) { m = 1; y++; } } K = all.slice(-12); const top = Math.max(1, ...K.map(k => M[k]?.[0] || 0));
  return el("div", { className: "cols" }, ...K.map(k => { const [v, x] = M[k] || [0, 0], c = el("span", { className: "col" }, el("i")); c.style.height = Math.max(v > 0 ? 2 : 0, v / top * 100) + "%"; c.firstChild.style.height = v > 0 ? Math.max(0, x / v * 100) + "%" : "0"; return el("button", { type: "button", id: "m-" + k, aria: { pressed: F.when === k, label: `${month(k, { month: "long", year: "numeric" })}: ${cash(v, cur)}` }, disabled: !v, onclick: () => { F.when = F.when === k ? "" : k; draw(); } }, el("span", { className: "amt", textContent: v ? Math.round(v).toLocaleString(loc(), { useGrouping: "always" }) : "" }), el("span", { className: "box" }, c), el("span", { className: "lab", textContent: month(k) + (k.endsWith("-01") || k === K[0] ? " " + k.slice(2, 4) : "") })); }));
}
function ranking(S, cur) {
  const G = new Map(); for (const d of S) { const k = firmKey(d); if (!k) continue; const g = G.get(k) || { k, name: firm(d) || value(d, "issuer_tax_id"), v: 0 }; g.v += value(d, "total"); G.set(k, g); } const L = [...G.values()].sort((a, b) => b.v - a.v), top = L[0]?.v || 1; if (!L.length) return el("p", { className: "none", textContent: t().noIssuer });
  return el("div", { className: "rank" }, ...L.slice(0, 6).map(g => { const i = el("i"); i.style.width = Math.max(1, g.v / top * 100) + "%"; return el("button", { type: "button", id: "w-" + g.k, aria: { pressed: F.who === g.k }, onclick: () => { F.who = F.who === g.k ? "" : g.k; draw(); } }, el("span", { className: "nm", textContent: g.name }), el("span", { className: "am", textContent: cash(g.v, cur) }), el("span", { className: "ln" }, i)); }), L.length > 6 && el("p", { className: "none", textContent: t().more(L.length - 6) }));
}
const flag = d => { const s = stateOf(d); return el("span", { className: "st " + s, textContent: t().status[s] }); };
function table(L) {
  const w = t(), H = [["who", w.who], ["number", w.number], ["date", w.date], ["subtotal", w.subtotal, 1], ["tax", w.tax, 1], ["total", w.total, 1], ["state", w.state]];
  if (!L.length) return el("p", { className: "nothing", textContent: w.none });
  return el("section", { className: "list" }, el("table", {}, el("thead", {}, el("tr", {}, ...H.map(([k, s, n]) => el("th", { className: n ? "n" : "", aria: F.sort === k ? { sort: F.down ? "ascending" : "descending" } : {} }, el("button", { type: "button", id: "h-" + k, textContent: s, onclick: () => { if (F.sort === k) F.down = !F.down; else { F.sort = k; F.down = true; } draw(); } }))))),
    el("tbody", {}, ...L.slice(0, F.rows).map(d => el("tr", { className: stateOf(d), onclick: e => { if (!e.target.closest("a") && !getSelection().toString()) go(d.id); } },
      el("td", { className: "who" }, el("div", {}, d.thumb ? el("img", { src: d.thumb, alt: "", width: 30, height: 40 }) : el("span", { className: "ph" }), el("span", {}, el("a", { href: "#" + d.id, textContent: firm(d) || (d.state === "done" ? w.unread : d.name) }), el("small", { textContent: d.name })))),
      el("td", { data: { l: w.number }, textContent: value(d, "number") || "" }), el("td", { data: { l: w.date }, textContent: day(value(d, "issue_date")) }), ...["subtotal", "tax", "total"].map(k => el("td", { className: "n " + k, data: { l: w[k] }, textContent: cash(value(d, k), d.currency) })), el("td", { className: "s" }, flag(d)))))),
    L.length > F.rows && button(w.showMore(Math.min(ROWS, L.length - F.rows)), () => { F.rows += ROWS; draw(); }, "btn quiet"));
}
function ask(s, yes) { const d = $("ask"); d.replaceChildren(el("p", { textContent: s }), el("div", {}, button(t().cancel, () => d.close(), "btn quiet"), button(t().del, () => { d.close(); yes(); }, "btn bad"))); d.showModal(); }

// ---------------------------------------------------------------- out
/** Text for a spreadsheet: a cell that starts like a formula is kept as text */
const csv = R => { const sep = lang === "es" ? ";" : ","; return new Blob(["\ufeff" + R.map(r => r.map(c => { if (typeof c === "number") c = lang === "es" ? String(c).replace(".", ",") : String(c); else { c = String(c ?? ""); if (/^[=+\-@\t\r]/.test(c)) c = "'" + c; } return /["\n\r,;]/.test(c) ? `"${c.replace(/"/g, '""')}"` : c; }).join(sep)).join("\r\n")], { type: "text/csv" }); };
const done = L => L.filter(d => d.state === "done"), rowsOf = L => [[...FIELDS.map(k => t().f[k]), t().currency, t().state, "PDF / JPG"], ...done(L).map(d => [...FIELDS.map(k => k === "payment_method" ? shown(d, k) : value(d, k)), d.currency, twice.has(d.id) ? `${t().status[stateOf(d)]} (x2)` : t().status[stateOf(d)], d.path])], linesOf = L => [[t().f.issuer, t().f.number, t().f.issue_date, ...Object.values(t().l), t().currency], ...done(L).flatMap(d => d.lines.map(l => [firm(d), value(d, "number"), value(d, "issue_date"), l.description, l.quantity, l.unit_price, l.tax_rate, l.amount, d.currency]))];
const sheet = L => give(csv(rowsOf(L)), lang === "es" ? "facturas.csv" : "invoices.csv"), sheetLines = L => give(csv(linesOf(L)), lang === "es" ? "lineas.csv" : "lines.csv");
async function everything(L) { const { zip } = await import("./zip.js"), F = [["invoices.json", JSON.stringify(done(L).map(d => dto(d, twice.has(d.id))), null, 2)], ["invoices.csv", await csv(rowsOf(L)).text()], ["lines.csv", await csv(linesOf(L)).text()]], used = new Set(); for (const d of L) { const b = await store.file(d.id); let n = `originals/${d.path.replace(/\.\.+/g, "_")}`; while (used.has(n)) n = n.replace(/(\.[^.]*)?$/, "_$1"); used.add(n); if (b) F.push([n, new Uint8Array(await b.arrayBuffer())]); } give(zip(F), "many-ocr-invoices.zip"); }

// ---------------------------------------------------------------- one invoice: the page on the left, its data on the right, and a thread between them
const TABS = ["fields", "lines", "doc", "dto"], ids = () => chosen().map(d => d.id); let turn = 0, frame = 0;
function go(id) { if (id) location.hash = id; else { history.pushState(null, "", location.pathname + location.search); route(); } }
function route() { const id = location.hash.slice(1), d = byId(id), was = view; view?.canvas && (view.canvas.width = 0); if (!d) { view = null; $("wires")?.remove(); draw(); if (was) { scrollTo(0, was.from || 0); } return; } view = { id, page: 0, zoom: 1, tab: was?.tab || "fields", hot: null, from: was ? was.from : scrollY, reads: null, twins: null, canvas: null }; detail(); scrollTo(0, 0); }
addEventListener("hashchange", route); addEventListener("popstate", () => { if (!location.hash && view) route(); });

function head() {
  const h = $("dhead"), d = view && byId(view.id); if (!h || !d) return; const w = t(), L = ids(), i = L.indexOf(d.id), step = n => button("", () => go(L[i + n]), "round", { id: n < 0 ? "dprev" : "dnext", disabled: i < 0 || !L[i + n], aria: { label: n < 0 ? w.prev : w.next } }), a = step(-1), b = step(1); for (const [e, n] of [[a, -1], [b, 1]]) { e.append(icon(n < 0 ? I.left : I.right)); e.setAttribute("aria-label", n < 0 ? w.prev : w.next); }
  document.title = `${firm(d) || d.name}: many-ocr`; h.replaceChildren(el("button", { type: "button", id: "dback", className: "text", onclick: () => go("") }, icon(I.left), w.back), el("div", { className: "ttl" }, el("h1", { textContent: firm(d) || d.name }), el("p", {}, d.path)), flag(d), el("span", { className: "steps" }, a, b),
    d.state === "done" && button(d.reviewed ? w.unmark : w.mark, async () => { d.reviewed = !d.reviewed; await keep(d); panel(); }, d.reviewed ? "btn quiet" : "btn", { id: "dmark" }), (() => { const k = el("button", { type: "button", className: "round", id: "ddel", title: w.delOne, onclick: () => ask(w.wipeAsk(1), async () => { await store.remove([d.id]); docs = docs.filter(x => x !== d); mark(); tell(); go(""); }) }, icon(I.bin)); k.setAttribute("aria-label", w.delOne); return k; })());
}
const keep = async d => { mark(); try { await store.save(d); } catch { say(t().full, true); } tell(); head(); };

async function detail() {
  const d = byId(view.id), w = t(), mine = ++turn, m = $("main"); m.className = "sheet-view"; document.body.classList.remove("blank"); $("room").textContent = "";
  m.replaceChildren(el("div", { id: "dhead" }), el("div", { id: "bar", hidden: true }), el("div", { className: "duo", id: "duo" },
    el("section", { className: "side left", id: "dleft", aria: { label: w.original } }, el("figure", { id: "dpage" }), el("div", { className: "tool", id: "dtool" })),
    el("section", { className: "side right", aria: { label: w.output } }, el("div", { className: "tabs", id: "dtabs", aria: { role: "tablist", label: w.output } }, ...TABS.map(k => el("button", { type: "button", id: "tab-" + k, tabIndex: view.tab === k ? 0 : -1, aria: { role: "tab", selected: view.tab === k, controls: "dpanel" }, textContent: w[k], onclick: () => tab(k) }))), el("div", { id: "dpanel", aria: { role: "tabpanel", labelledby: "tab-" + view.tab } }))),
    svg("svg", { id: "wires", "aria-hidden": "true" }));
  $("dtabs").addEventListener("keydown", e => { const n = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (n) { e.preventDefault(); tab(TABS[(TABS.indexOf(view.tab) + n + 4) % 4]); $("tab-" + view.tab).focus(); } }); for (const s of [$("dleft"), $("dpanel")]) s.addEventListener("scroll", wires, { passive: true }); new ResizeObserver(() => { fit(); wires(); }).observe($("duo"));
  head(); bar(); panel(); if (d.state === "done" && !view.reads) { const r = await store.lines(d.id); if (mine !== turn) return; if (r) { view.reads = r; view.twins = r.map((p, n) => place(twin(p.page), p.pics.map(q => ({ ...q })), n + 1)); } } paint(mine); if (view.tab === "doc") panel();
}
function tab(k) { view.tab = k; view.hot = null; for (const b of $("dtabs").children) { const on = b.id === "tab-" + k; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; } $("dpanel").setAttribute("aria-labelledby", "tab-" + k); $("dpanel").scrollTop = 0; panel(); marks(); }
/** Draws the page again from the original: nothing but the file and the lines is kept */
async function paint(mine) {
  const d = byId(view.id), n = view.page, blob = await store.file(d.id); if (!blob || mine !== turn) return; let c = null, count = d.pages.length || 1;
  try { const head = new TextDecoder("latin1").decode(await blob.slice(0, 1024).arrayBuffer()); if (head.includes("%PDF-")) { const P = await (await import("./pdf.js")).open(new Uint8Array(await blob.arrayBuffer())); try { count = P.count; c = await P.draw(n + 1); } finally { P.close(); } } else c = shrink(await createImageBitmap(blob)); } catch { if (mine === turn) $("dpage").replaceChildren(el("p", { className: "none", textContent: t().failed[d.why || "bad"] })); return; }
  if (mine !== turn || !view || view.page !== n) { c.width = 0; return; } c.setAttribute("role", "img"); c.setAttribute("aria-label", `${d.name}, ${t().pageOf(n + 1, count)}`); view.canvas = c; view.count = count; $("dpage").replaceChildren(c, svg("svg", { id: "marks", viewBox: "0 0 1 1", preserveAspectRatio: "none", "aria-hidden": "true" })); tools(); fit(); marks(); if (view.tab === "doc") panel();
}
function fit() { const c = view?.canvas, f = $("dpage"); if (!c || !f || !c.width) return; const s = $("dleft"), w = Math.min(s.clientWidth - 48, 760) * view.zoom; f.style.width = w + "px"; f.style.height = w * c.height / c.width + "px"; }
function tools() {
  const w = t(), n = view.count, k = (d, s, f, off) => { const b = el("button", { type: "button", className: "round", disabled: off, onclick: f }, icon(d)); b.setAttribute("aria-label", s); return b; }, page = p => { view.page = p; paint(++turn); panel(); }, zoom = z => { view.zoom = Math.max(.5, Math.min(4, z)); fit(); tools(); wires(); };
  $("dtool").replaceChildren(...[n > 1 && k(I.left, w.prevPage, () => page(view.page - 1), view.page < 1), n > 1 && el("span", { textContent: `${view.page + 1} / ${n}` }), n > 1 && k(I.right, w.nextPage, () => page(view.page + 1), view.page + 1 >= n), k(I.minus, w.zoomOut, () => zoom(view.zoom / 1.25), view.zoom <= .5), el("span", { textContent: Math.round(view.zoom * 100) + " %" }), k(I.plus, w.zoomIn, () => zoom(view.zoom * 1.25), view.zoom >= 4)].filter(Boolean));
}
const KIND = { total: "k-sum", subtotal: "k-sum", tax: "k-sum", withholding: "k-sum", issuer: "k-who", issuer_tax_id: "k-who", customer: "k-who", customer_tax_id: "k-who", number: "k-ref", issue_date: "k-ref", due_date: "k-ref", payment_method: "k-ref" };
/** What is boxed on the page for the open tab: [key, page, corners, kind] */
function boxes() {
  const d = byId(view.id); if (d.state !== "done") return []; if (view.tab === "lines") return d.lines.map((l, i) => ["l" + i, l.page - 1, l.quad, "k-sum"]).filter(b => b[2]); if (view.tab !== "doc") return FIELDS.filter(k => d.fields[k]).map(k => [k, d.fields[k].page - 1, d.fields[k].quad, KIND[k]]);
  return (view.twins || []).flatMap((T, p) => { const [a, b, c, e, f, g] = T.matrix, k = a * e - b * c, W = view.reads[p].page.width, H = view.reads[p].page.height; return T.blocks.map(q => { const [x0, y0, x1, y1] = q.at; return [`b${p}-${q.id}`, p, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => [(e * (x - f) - c * (y - g)) / k / W, (a * (y - g) - b * (x - f)) / k / H]), "b-" + q.type]; }); });
}
function marks() { const m = $("marks"); if (!m) return; m.replaceChildren(...boxes().filter(b => b[1] === view.page).map(([k, , q, kind]) => { const e = svg("polygon", { points: q.map(p => p.join()).join(" "), class: `${kind}${view.hot === k ? " on" : ""}`, "data-k": k }); e.addEventListener("pointerenter", () => hot(k)); e.addEventListener("click", () => { hot(k); $("dpanel").querySelector(`[data-k="${k}"]`)?.scrollIntoView({ block: "center", behavior: calm() }); }); return e; })); wires(); }
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
function hot(k) { if (!view || view.hot === k) return; view.hot = k; for (const e of document.querySelectorAll("#marks [data-k], #dpanel [data-k]")) e.classList.toggle("on", e.dataset.k === k); wires(); }
/** From the card, to the place on the page: another page is opened if it is there */
function show(k) { hot(k); const b = boxes().find(b => b[0] === k); if (!b) return; if (b[1] !== view.page) { view.page = b[1]; paint(++turn); return; } const e = $("marks")?.querySelector(`[data-k="${k}"]`), s = $("dleft"); if (!e) return; const r = e.getBoundingClientRect(), o = s.getBoundingClientRect(); if (r.top < o.top + 8 || r.bottom > o.bottom - 60 || r.left < o.left || r.right > o.right) s.scrollBy({ top: r.top - o.top - o.height / 2, left: r.left - o.left - o.width / 2, behavior: calm() }); }
/** The threads: from each value to where it was read */
function wires() {
  if (frame) return; frame = requestAnimationFrame(() => {
    frame = 0; const w = $("wires"); if (!w) return; const duo = $("duo"), o = duo.getBoundingClientRect(), m = $("main").getBoundingClientRect(); w.style.left = o.left - m.left + "px"; w.style.top = o.top - m.top + "px"; w.setAttribute("width", o.width); w.setAttribute("height", o.height); w.replaceChildren(); if (!view || view.tab !== "fields" || matchMedia("(max-width: 900px)").matches) return;
    const L = $("dleft").getBoundingClientRect(), P = $("dpanel").getBoundingClientRect(), out = []; for (const e of document.querySelectorAll("#marks [data-k]")) { const c = $("dpanel").querySelector(`[data-k="${e.dataset.k}"]`); if (!c) continue; const a = e.getBoundingClientRect(), b = c.getBoundingClientRect(), y0 = a.top + a.height / 2, y1 = b.top + b.height / 2, x0 = Math.min(a.right, L.right - 4); if (y0 < L.top || y0 > L.bottom || a.right < L.left || y1 < P.top + 4 || y1 > P.bottom - 4) continue; const on = view.hot === e.dataset.k, X0 = x0 - o.left, Y0 = y0 - o.top, X1 = b.left - o.left, Y1 = y1 - o.top, h = Math.max(30, (X1 - X0) / 2); out.push([on, svg("g", { class: on ? "on" : "" }, svg("path", { d: `M${X0} ${Y0}C${X0 + h} ${Y0} ${X1 - h} ${Y1} ${X1} ${Y1}` }), svg("circle", { cx: X0, cy: Y0, r: on ? 3.5 : 2.5 }), svg("circle", { cx: X1, cy: Y1, r: on ? 3.5 : 2.5 }))]); } w.append(...out.sort((a, b) => a[0] - b[0]).map(x => x[1]));
  });
}
function touch(e, k) { e.dataset.k = k; if (view.hot === k) e.classList.add("on"); e.addEventListener("pointerenter", () => hot(k)); e.addEventListener("focusin", () => hot(k)); e.addEventListener("click", x => { if (!x.target.closest("button, input, select")) show(k); }); return e; }

function panel() {
  const p = $("dpanel"), d = byId(view.id), w = t(); if (!p) return; const top = p.scrollTop; p.className = "in-" + view.tab;
  if (d.state !== "done") { p.replaceChildren(el("p", { className: "none", textContent: d.state === "failed" ? w.failed[d.why] || w.failed.failed : w.status[d.state] }), d.state === "failed" && d.why !== "locked" ? button(w.again, async () => { d.state = "queued"; d.why = null; await store.save(d); panel(); run(); }, "btn quiet") : ""); return; }
  p.replaceChildren(...({ fields, lines, doc: blocks, dto: record }[view.tab](d, w)).filter(Boolean)); p.scrollTop = top; wires();
}
function fields(d, w) {
  const C = checks(d), R = reasons(d, twice.has(d.id)), own = (d.by || []).filter(b => b === "pdf_text").length, amounts = c => ({ a: cash(c.found, d.currency), b: cash(c.expected, d.currency) }), why = d.reviewed ? [] : R.map(([k, x]) => k === "check" ? w.check[x](amounts(C.find(c => c.check === x))) : w.why[k](w.f[x] || "")), good = C.filter(c => c.ok).map(c => w.proof[c.check]);
  const from = (own || d.ocr) && el("p", { className: "from" }, (d.ocr ? w.byOcr : own === d.by.length ? w.byText : w.byBoth(own, d.by.length - own)) + " ", button(d.ocr ? w.useText : w.useOcr, async () => { d.ocr = !d.ocr; d.state = "queued"; d.reviewed = false; view.reads = view.twins = null; mark(); await store.save(d); tell(); head(); panel(); run(); }, "text", { id: "other" }));
  return [from, why.length > 0 && el("ul", { className: "why" }, ...why.map(s => el("li", { textContent: s }))), good.length > 0 && el("ul", { className: "good" }, ...good.map(s => el("li", {}, icon(I.ok), s))), el("div", { className: "slips" }, ...["total", "subtotal", "tax", ...(value(d, "withholding") === null ? [] : ["withholding"]), "issuer", "issuer_tax_id", "number", "issue_date", "due_date", "customer", "customer_tax_id", "payment_method"].map(k => card(d, k, w)))];
}
function card(d, k, w) {
  const f = d.fields[k], fixed = k in d.edits, v = value(d, k), low = f && !fixed && f.confidence < LOW, c = el("div", { className: `card ${KIND[k]}${k === "total" ? " big" : ""}${low ? " low" : ""}${v === null ? " void" : ""}` });
  const pen = el("button", { type: "button", className: "pen", id: "pen-" + k, onclick: () => edit(c, d, k) }, icon(I.pen)); pen.setAttribute("aria-label", w.edit(w.f[k])); pen.title = w.edit(w.f[k]);
  const foot = f && el("p", { className: "at" }, fixed ? w.wasRead(shown(d, k, f.value)) + " " : null, fixed ? button(w.restore, async () => { delete d.edits[k]; await keep(d); panel(); }, "text") : null, !fixed ? `${d.by?.[f.page - 1] === "pdf_text" ? w.ofPdf : w.sure(Math.floor(f.confidence * 100))}  [${f.bbox.map(n => n.toFixed(3)).join(", ")}]` : null);
  put(c, [el("p", { className: "k" }, w.f[k], f && el("span", { className: "pg", textContent: w.page(f.page) })), el("p", { className: "v" }, el("span", { textContent: v === null ? w.empty : shown(d, k) }), pen), foot]); return f ? touch(c, k) : c;
}
function edit(c, d, k) {
  const v = value(d, k), w = t(), row = c.querySelector(".v"); let i; if (k === "payment_method") { i = el("select", {}, el("option", { value: "", textContent: w.empty }), ...Object.entries(w.pay).map(([a, b]) => el("option", { value: a, textContent: b }))); i.value = v || ""; } else i = el("input", { type: DATES.has(k) ? "date" : "text", value: v === null ? "" : NUMBERS.has(k) ? cash(v) : v, inputMode: NUMBERS.has(k) ? "decimal" : "text", autocomplete: "off" });
  i.setAttribute("aria-label", w.f[k]); row.replaceChildren(i); i.focus(); i.select?.(); let over = false;
  const end = async ok => {
    if (over) return; let x = i.value.trim() || null; if (ok && NUMBERS.has(k) && x) { const m = money(x); if (!m) { i.setAttribute("aria-invalid", "true"); return; } x = m.value; } over = true;
    if (ok && x !== v) { if (x === (d.fields[k]?.value ?? null)) delete d.edits[k]; else d.edits[k] = x; await keep(d); } panel(); $("pen-" + k)?.focus({ preventScroll: true });
  };
  i.addEventListener("keydown", e => { if (e.key === "Enter") end(true); if (e.key === "Escape") end(false); }); i.addEventListener("blur", () => { if (!over) { const bad = NUMBERS.has(k) && i.value.trim() && !money(i.value.trim()); end(!bad); } });
}
function lines(d, w) {
  if (!d.lines.length) return [el("p", { className: "none", textContent: w.noLines })]; const K = ["description", "quantity", "unit_price", "tax_rate", "amount"].filter(k => k === "description" || d.lines.some(l => l[k] !== null)), n = v => v === null ? "" : v.toLocaleString(loc(), { maximumFractionDigits: 3 });
  return [el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...K.map(k => el("th", { className: k === "description" ? "" : "n", textContent: w.l[k] })))), el("tbody", {}, ...d.lines.map((l, i) => { const r = el("tr", { className: l.confidence < LOW ? "low" : "" }, ...K.map(k => el("td", { className: (k === "description" ? "" : "n") + (l.inferred?.includes(k) ? " inf" : ""), textContent: k === "description" ? l[k] : k === "tax_rate" ? l[k] === null ? "" : n(l[k]) + " %" : k === "quantity" ? n(l[k]) : cash(l[k]) }))); return l.quad ? touch(r, "l" + i) : r; })))), d.lines.some(l => l.inferred) && el("p", { className: "tip", textContent: w.inferred })];
}
function blocks(d, w) {
  if (!view.twins) return []; const T = view.twins[view.page]; if (!T) return [];
  return T.blocks.map(b => { const e = el("div", { className: "blk b-" + b.type }, el("p", { className: "k", textContent: w.block[b.type] || b.type })); if (b.type === "table") { const G = grid(b, lang); e.append(el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...G[0].map(c => el("th", { textContent: c })))), el("tbody", {}, ...G.slice(1).map(r => el("tr", {}, ...r.map(c => el("td", { textContent: c })))))))); } else if (b.type === "pairs") e.append(el("dl", {}, ...b.rows.map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))))); else if (b.type === "picture") { const c = cut(b, T); if (c) e.append(c); if (b.data) e.append(el("p", { textContent: b.data })); } else e.append(el(b.type === "title" ? "h2" : b.type === "heading" ? "h3" : "p", { className: "tx", textContent: b.text })); return touch(e, `b${view.page}-${b.id}`); });
}
function cut(b, T) { const s = view.canvas; if (!s?.width) return null; const [x0, y0, x1, y1] = b.at, z = Math.min(1, 260 / (x1 - x0), 180 / (y1 - y0)), [a, d, e, f, g, h] = T.matrix, r = s.width / view.reads[view.page].page.width, c = el("canvas", { width: Math.max(1, Math.round((x1 - x0) * z)), height: Math.max(1, Math.round((y1 - y0) * z)) }), x = c.getContext("2d"); x.setTransform(a * z / r, d * z / r, e * z / r, f * z / r, (g - x0) * z, (h - y0) * z); x.drawImage(s, 0, 0); return c; }
function record(d, w) { const s = JSON.stringify(dto(d, twice.has(d.id)), null, 2), c = button(w.copy, async () => { await navigator.clipboard.writeText(s); c.textContent = w.copied; setTimeout(() => { c.textContent = w.copy; }, 1500); }, "btn quiet"); return [el("div", { className: "take" }, c, button(w.download, () => give(new Blob([s], { type: "application/json" }), d.name.replace(/\.[^.]+$/, "") + ".json"), "btn quiet")), el("pre", { tabIndex: 0, textContent: s })]; }

// ---------------------------------------------------------------- the frame
function speak(l) { lang = l; document.documentElement.lang = l; for (const e of document.querySelectorAll("[data-t]")) e.textContent = t()[e.dataset.t]; $("lang").textContent = l === "es" ? "EN" : "ES"; $("lang").setAttribute("aria-label", t().other); $("theme").setAttribute("aria-label", t().theme); }
$("lang").addEventListener("click", () => { $("toast").hidden = true; speak(lang === "es" ? "en" : "es"); try { localStorage.setItem("lang", lang); } catch {} if (view) detail(); else draw(); });
$("theme").addEventListener("click", () => { const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; r.dataset.theme = dark ? "light" : "dark"; try { localStorage.setItem("theme", r.dataset.theme); } catch {} });
$("files").addEventListener("change", e => { const f = [...e.target.files]; e.target.value = ""; if (f.length) take(f); });
let over = 0; const drag = v => document.body.classList.toggle("dropping", v); addEventListener("dragenter", e => { if (e.dataTransfer?.types.includes("Files")) { over++; drag(true); } }); addEventListener("dragleave", () => { if (over && !--over) drag(false); }); addEventListener("dragover", e => e.preventDefault()); addEventListener("drop", e => { e.preventDefault(); over = 0; drag(false); if (e.dataTransfer.files.length) take(e.dataTransfer.files); });
addEventListener("click", e => { const m = document.querySelector(".menu[open]"); if (m && !m.contains(e.target)) m.open = false; });
addEventListener("keydown", e => { if (e.key === "Escape") { const m = document.querySelector(".menu[open]"); if (m) { m.open = false; m.firstElementChild.focus(); } } });
addEventListener("beforeunload", e => { if (opening) e.preventDefault(); });

let first = "en"; try { first = localStorage.getItem("lang") || ((navigator.language || "en").toLowerCase().startsWith("es") ? "es" : "en"); } catch {} speak(first === "es" ? "es" : "en");
try { await store.open(); await load(); store.on(); } catch { say(t().noStore, true); } if (location.hash) route(); else draw(); run();
