// The page: opens a photo or a PDF, hands its grey pixels to worker.js and shows the original beside its twin. Nothing is sent anywhere.
import { grey } from "./engine.js";
import { twin, place, markdown, data, csv, grid, gather, money } from "./twin.js";
import { ES, SAY, LABEL } from "./words.js";

const $ = id => document.getElementById(id), LOW = .9, MOST = 16e6, NS = "http://www.w3.org/2000/svg";       // a line under LOW is marked; bigger photos are shrunk to MOST pixels, the limit of phones
const EN = {}; for (const e of document.querySelectorAll("[data-t]")) EN[e.dataset.t] = e.textContent;
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; }, svg = (tag, at = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(at)) e.setAttribute(k, v); e.append(...kids); return e; };

let lang = "en", up = false, dead = false, part = 0, id = 0, last = () => "", doc = null, cur = 0, tab = "twin", links = new Map();
const t = () => SAY[lang], num = v => v.toLocaleString(lang, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
function say(f, bad) { last = f; $("state").textContent = f(t()); $("state").classList.toggle("bad", !!bad); }
function bar(p) { $("progress").hidden = p === null; if (p !== null) $("progress").firstElementChild.style.width = `${p * 100}%`; }

// ---------------------------------------------------------------- reading
const worker = new Worker("worker.js", { type: "module" }); let answer = null;
worker.onerror = () => { dead = true; bar(null); say(s => s.broken, true); answer?.(null); };
worker.onmessage = ({ data: m }) => {
  const busy = doc && !doc.example && !doc.done && !doc.easy;                       // easy: this page has its own text and does not wait for the reader
  if (m.is === "loading") { part = m.part; const p = Math.floor(part * 100); if (busy) { bar(part); say(s => s.wait(p)); } }
  else if (m.is === "ready") { up = true; if (busy) say(s => s.look); }
  else if (m.is === "broken") { dead = true; if (doc?.example || doc?.done || doc?.easy) return; bar(null); say(s => s.broken, true); answer?.(null); }
  else if (m.id !== id) return;
  else if (m.is === "line") { const n = doc.at, all = doc.count; bar((n + (m.i + 1) / m.n) / all); say(s => (all > 1 ? s.on(n + 1, all) : "") + s.line(m.i + 1, m.n)); if (cur === n) $("over").append(poly(m.box)); }
  else if (m.is === "failed") { bar(null); say(s => s.failed, true); answer?.(null); }
  else if (m.is === "page") answer?.(m);
};
const poly = (box, cls = "") => svg("polygon", { points: box.map(q => q.map(v => v.toFixed(1)).join()).join(" "), class: cls });
const blob = (c, type = "image/png", q) => new Promise(r => c.toBlob(r, type, q));

/** One page: its picture is shown at once, then read, then rebuilt. layer: looks for the text a PDF already has; again: the page that is read once more */
async function read(canvas, mine, known, whole, layer, again) {
  const p = again === undefined ? { whole, w: canvas.width, h: canvas.height, url: null, twin: null, ms: 0 } : doc.pages[again], n = again ?? doc.pages.push(p) - 1; doc.at = n; if (again === undefined) p.url = URL.createObjectURL(await blob(canvas, "image/jpeg", .9)); if (mine !== id) return false; if (cur === n) show();
  let m = known, text = null;
  if (!m) {
    const t0 = performance.now(), g = grey(canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, p.w, p.h).data, p.w, p.h); if (layer) { const o = await layer(g); if (mine !== id) return false; text = o.page || null; if (!text) p.why = o.why; }
    doc.easy = !!text; if (!text) { if (dead) { say(s => s.broken, true); return false; } say(s => up ? s.look : s.wait(Math.floor(part * 100))); }
    m = await new Promise(r => { answer = r; worker.postMessage({ id: mine, w: p.w, h: p.h, d: g.d, known: text }, [g.d.buffer]); }); doc.easy = false;
    if (mine !== id || !m) return false; if (text) m.ms = performance.now() - t0;
  }
  p.read = m.page; p.ms = m.ms; p.twin = place(twin(m.page), m.pics, n + 1); p.twin.source = m.page.source; p.from = m.page.source === "pdf_text" ? "text" : "ocr"; p.pics = [];
  for (const b of p.twin.blocks.filter(b => b.type === "picture")) {                       // cut out, turned upright and level
    const [x0, y0, x1, y1] = b.at, c = el("canvas", { width: Math.max(1, Math.round(x1 - x0)), height: Math.max(1, Math.round(y1 - y0)) }), x = c.getContext("2d"), [a, d, e, f, g, h] = p.twin.matrix; x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.setTransform(a, d, e, f, g - x0, h - y0); x.drawImage(canvas, 0, 0); clean(x, c.width, c.height); p.pics.push({ block: b, url: c.toDataURL("image/png") });
  }
  canvas.width = canvas.height = 0; if (mine !== id) return false; if (whole || p.whole) (p.kept ||= {})[p.from] = { read: p.read, ms: p.ms, twin: p.twin, pics: p.pics, from: p.from }; if (cur === n) show(); else pager(); return true;
}

/** The paper of a cut-out goes to white, channel by channel, so it does not keep the light of the room */
function clean(x, w, h) { const I = x.getImageData(0, 0, w, h), d = I.data, z = [0, 1, 2].map(k => { const H = new Uint32Array(256); for (let i = k; i < d.length; i += 4) H[d[i]]++; let n = 0, v = 255; while (v > 1 && (n += H[v]) < w * h * .3) v--; return 252 / Math.max(v, 60); }); for (let i = 0; i < d.length; i++) if (i % 4 < 3) d[i] *= Math.max(1, z[i % 4]); x.putImageData(I, 0, 0); }

function start(name, count, example) { for (const p of doc?.pages || []) URL.revokeObjectURL(p.url); answer?.(null); answer = null; id++; doc = { name, count, pages: [], done: false, example }; cur = 0; $("name").textContent = name; $("facts").textContent = ""; $("report").hidden = true; $("take").hidden = true; bar(null); return id; }
function finish() {
  doc.done = true; bar(null); const n = doc.pages.reduce((s, p) => s + (p.read?.lines.length || 0), 0); show();
  if (!n) return say(s => s.empty, true); say(s => doc.example ? s.example : s.ready); $("take").hidden = false; facts();
}
function facts() {
  if (!doc?.done) return; const P = doc.pages.filter(p => p.read), n = P.reduce((s, p) => s + p.read.lines.length, 0); if (!n) return; const ms = P.reduce((s, p) => s + p.ms, 0), turned = P.map(p => p.read.turned).find(Boolean), left = P.reduce((s, p) => s + p.read.doubtful.length, 0), low = P.some(p => p.read.lines.some(l => l.confidence < LOW));
  const own = P.filter(p => p.from === "text").length;
  $("facts").textContent = (doc.example ? "" : t().done(n, num(ms / 1000), P.length)) + (own && own < P.length ? t().mixed(own, P.length - own) : "") + (turned ? t().turned(turned) : "") + (left ? t().left(left) : "") + (low ? t().low : "");
  const f = `many-ocr-19 web, ${P.length} page(s), ${n} lines, ${(ms / 1000).toFixed(1)} s, ${P[0].w}x${P[0].h}, turned ${turned || 0}, ${own} page(s) from the text of the PDF\n${navigator.userAgent}`; $("report").hidden = !!doc.example; $("report").href = `https://github.com/maxprain12/many-ocr/issues/new?title=${encodeURIComponent("[web] ")}&body=${encodeURIComponent(t().issue(f))}`;
}
function shrink(b) { const z = Math.min(1, Math.sqrt(MOST / (b.width * b.height))), c = el("canvas", { width: Math.max(1, Math.round(b.width * z)), height: Math.max(1, Math.round(b.height * z)) }), x = c.getContext("2d", { willReadFrequently: true }); x.imageSmoothingQuality = "high"; x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.drawImage(b, 0, 0, c.width, c.height); b.close?.(); return c; }

async function open(file, name = file.name || "receipt.jpg") {
  const head = new Uint8Array(await file.slice(0, 1024).arrayBuffer()), pdf = file.type === "application/pdf" || String.fromCharCode(...head).includes("%PDF-");
  if (!pdf) { let b; const was = id; try { b = await createImageBitmap(file); } catch { return say(s => s.bad, true); } if (was !== id) return; const mine = start(name, 1); if (await read(shrink(b), mine)) finish(); return; }
  const mine = start(name, 1); say(s => s.opening); let P; show();
  try { P = await (await import("./pdf.js")).open(new Uint8Array(await file.arrayBuffer())); } catch (e) { if (mine === id) { doc.done = true; say(e?.name === "PasswordException" ? s => s.locked : s => s.bad, true); } return; }
  doc.count = P.count; doc.file = file; let ok = true; for (let n = 1; n <= P.count && ok && mine === id; n++) { let c; try { c = await P.draw(n); } catch { say(s => s.failed, true); ok = false; break; } if (mine !== id) break; ok = await read(c, mine, null, true, g => P.text(n, g)); }
  P.close(); if (mine === id && (ok || doc.pages.some(p => p.read))) finish();
}

/** The same page the other way: read by many-ocr although it has its own text, or back to that text */
async function other(n) {
  const p = doc?.pages[n], to = p?.from === "text" ? "ocr" : "text"; if (!p || !doc.done) return; if (p.kept?.[to]) { Object.assign(p, p.kept[to]); show(); facts(); return; }
  if (dead) return say(s => s.broken, true); const mine = id; let P, ok = false; doc.done = false; $("take").hidden = true; source(); say(s => up ? s.look : s.wait(Math.floor(part * 100)));
  try { P = await (await import("./pdf.js")).open(new Uint8Array(await doc.file.arrayBuffer())); const c = await P.draw(n + 1); if (mine === id) ok = await read(c, mine, null, true, null, n); } catch {} P?.close(); if (mine !== id) return;
  doc.done = true; bar(null); show(); $("take").hidden = false; facts(); if (ok) say(s => s.ready); else if (!dead) say(s => s.failed, true);
}
/** Where the text of this page comes from, and the way to change it */
function source() {
  const p = doc?.pages[cur], b = $("source"); b.hidden = !p?.whole || !p.from; if (b.hidden) return b.replaceChildren(); const s = p.from === "text" ? t().own : p.kept?.text ? t().reread : t().scanned;
  b.replaceChildren(el("span", { textContent: s + " " }), ...(p.from === "text" || p.kept?.text ? [el("button", { type: "button", id: "other", disabled: !doc.done, textContent: p.from === "text" ? t().useOcr : t().useText, onclick: () => other(cur) })] : []));
}

// ---------------------------------------------------------------- showing
function pager() { const n = doc.pages.length; $("pager").hidden = doc.count < 2; $("where").textContent = t().page(cur + 1, doc.count); $("prev").disabled = cur < 1; $("next").disabled = cur + 1 >= n; }
function link(keys, node) { for (const k of keys) { if (!links.has(k)) links.set(k, new Set()); links.get(k).add(node); } const on = v => () => { for (const k of keys) for (const e of links.get(k) || []) e.classList.toggle("on", v); }; node.addEventListener("pointerenter", on(true)); node.addEventListener("pointerleave", on(false)); node.addEventListener("click", () => { for (const e of links.get(keys[0]) || []) if (e !== node && e.getClientRects().length && !node.parentNode.contains(e)) { const s = e.closest(".left, .views > div"); if (s && s.scrollHeight > s.clientHeight) { const a = e.getBoundingClientRect(), b = s.getBoundingClientRect(); if (a.top < b.top || a.bottom > b.bottom) s.scrollBy({ top: a.top - b.top - b.height / 2, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); } } }); return node; }

function show() {
  const p = doc.pages[cur]; links = new Map(); pager(); source(); $("over").replaceChildren(); $("photo").hidden = !p; for (const v of ["v-twin", "v-doc"]) $(v).replaceChildren(); $("v-md").firstElementChild.textContent = $("v-json").firstElementChild.textContent = ""; if (!p) return $("v-twin").append(el("p", { className: "empty", textContent: t().none }));
  const long = p.h / p.w; $("photo").style.width = `min(100%, ${long > 1.9 ? 460 : 620}px)`; $("photo").style.aspectRatio = `${p.w} / ${p.h}`; $("img").src = p.url; $("img").alt = doc.name; $("over").setAttribute("viewBox", `0 0 ${p.w} ${p.h}`); $("over").setAttribute("preserveAspectRatio", "none");
  if (!p.twin) return $("v-twin").append(el("p", { className: "empty", textContent: t().none }));
  [...p.read.lines, ...p.read.doubtful].forEach((l, i) => $("over").append(link([i], poly(l.box, i >= p.read.lines.length ? "out" : l.confidence < LOW ? "low" : ""))));
  const [a, b, c, d, e, f] = p.twin.matrix, k = a * d - b * c, back = ([x, y]) => [(d * (x - e) - c * (y - f)) / k, (a * (y - f) - b * (x - e)) / k];
  for (const { block: { at: [x0, y0, x1, y1], id } } of p.pics) $("over").append(link([`p${id}`], poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(back), "pic")));
  $("v-twin").append(sheet(p, true)); facts2(p); const P = doc.pages.filter(p => p.twin), T = P.map(p => p.twin); $("v-md").firstElementChild.textContent = markdown(T, doc.name, lang); $("v-json").firstElementChild.textContent = JSON.stringify(data(T, doc.name, P.map(p => p.read)), null, 2);
}

const pen = document.createElement("canvas").getContext("2d");
/** The twin: the same page, straight, drawn again from what was read */
function sheet(p, live) {
  const d = p.twin, C = d.cells.filter(c => !c.within), S = [...C.map(c => [c.x0, c.y - c.h / 2, c.x1, c.y + c.h / 2]), ...p.pics.map(q => q.block.at)]; if (!S.length) return el("p", { className: "empty", textContent: t().empty });
  const h = C.map(c => c.h).sort((a, b) => a - b), mh = h[h.length >> 1] || 20, m = mh * 2.2, all = p.whole ? [0, 0, d.width, d.height] : [Math.min(...S.map(s => s[0])) - m, Math.min(...S.map(s => s[1])) - m, Math.max(...S.map(s => s[2])) + m, Math.max(...S.map(s => s[3])) + m], [x0, y0, x1, y1] = all, W = x1 - x0, H = y1 - y0, r = v => +v.toFixed(1);
  const s = svg("svg", { class: "sheet", viewBox: `${r(x0)} ${r(y0)} ${r(W)} ${r(H)}`, role: "img", "aria-label": doc.name }); if (live) { s.style.width = `min(100%, ${H / W > 1.9 ? 460 : 620}px)`; s.style.aspectRatio = `${W} / ${H}`; } else { s.setAttribute("xmlns", NS); s.setAttribute("width", Math.round(W)); s.setAttribute("height", Math.round(H)); s.append(svg("style", {}, "text{font-family:Inter,Arial,sans-serif;fill:#18181a;white-space:pre}.grid{fill:#f4f7e4;stroke:#cfdb9b}.cell rect,.pic-frame{fill:none}.out{opacity:.45}"), svg("rect", { x: r(x0), y: r(y0), width: r(W), height: r(H), fill: "#fff" })); }
  for (const b of d.blocks) if (b.type === "table") { const g = mh * .45; s.append(svg("rect", { class: "grid", x: r(b.at[0] - g), y: r(b.at[1] - g / 2), width: r(b.at[2] - b.at[0] + 2 * g), height: r(b.at[3] - b.at[1] + g), rx: r(mh * .25), "stroke-width": r(mh * .05) })); }
  for (const { block: b, url } of p.pics) { const [a, c, e, f] = b.at, g = svg("g", { class: "pic" }, svg("image", { href: url, x: r(a), y: r(c), width: r(e - a), height: r(f - c) }), svg("rect", { class: "pic-frame", x: r(a), y: r(c), width: r(e - a), height: r(f - c) })); s.append(live ? link([`p${b.id}`], g) : g); }
  // the letters take the size that fills the box they were printed in; wider than the rest of the page means bold
  const wide = (x, fs, b) => { pen.font = `${b ? 650 : 400} ${fs}px Inter`; return pen.measureText(x).width; }, usual = C.map(c => (c.x1 - c.x0) / wide(c.text, c.h * .7)).sort((a, b) => a - b)[C.length >> 1] || 1;
  const rows = new Map(); for (const c of C) { if (!rows.has(c.row)) rows.set(c.row, []); rows.get(c.row).push(c); }
  for (const R of rows.values()) {
    const y = R.map(c => c.y).sort((a, b) => a - b)[R.length >> 1];                                      // one baseline for the whole row
    for (const c of R) {
      const hh = Math.abs(c.h / mh - 1) < .1 ? mh : c.h, w = Math.max(c.x1 - c.x0 - hh * .24, 1), yy = Math.abs(c.y - y) < mh * .5 ? y : c.y, short = c.text.length < 3, bold = !short && w / wide(c.text, hh * .7) / usual > 1.13, fs = short ? mh * .72 : hh * .7 * Math.max(.8, Math.min(1.22, w / wide(c.text, hh * .7, bold)));
      const g = svg("g", { class: "cell" + (c.out ? " out" : c.conf < LOW ? " low" : "") }, svg("rect", { x: r(c.x0 - mh * .1), y: r(yy - hh / 2), width: r(c.x1 - c.x0 + mh * .2), height: r(hh), rx: r(mh * .15) }), svg("text", { x: r(short ? (c.x0 + c.x1) / 2 : c.x0 + hh * .12), y: r(yy + fs * .36), "font-size": r(fs), ...(bold ? { "font-weight": 650 } : {}), ...(short ? { "text-anchor": "middle" } : { textLength: r(w), lengthAdjust: "spacingAndGlyphs" }) }, c.text)); s.append(live ? link([c.i], g) : g);
    }
  }
  return s;
}

const cash = (v, c) => { const whole = Number.isInteger(v) && c !== "EUR" && c !== "USD" && c !== "GBP" && c !== "MYR"; return v.toLocaleString(lang, { minimumFractionDigits: whole ? 0 : 2, maximumFractionDigits: 2, useGrouping: "always", ...(c ? { style: "currency", currency: c } : {}) }); };
function drawTable(b, d) {
  const G = grid(b, lang), n = G[0].map((_, i) => { const c = G.slice(1).map(r => r[i]).filter(Boolean); return c.length && c.filter(x => money(x)).length > .6 * c.length; }), row = (r, tag) => el("tr", {}, ...r.map((c, i) => el(tag, { textContent: c, className: n[i] ? "n" : "" })));
  const body = G.slice(1).map((r, i) => { const e = row(r, "td"), L = b.from?.[i]; return L?.length ? link(L, e) : e; }); return el("div", { className: "scroll" }, el("table", {}, el("thead", {}, row(G[0], "th")), el("tbody", {}, ...body)));
}
/** The data of the page: fields, proofs, tables, pictures and what was left out */
function facts2(p) {
  const d = p.twin, v = $("v-doc"), f = d.fields, cu = d.currency, dl = el("dl", { className: "fields" }), box = (h, ...k) => el("section", {}, el("h3", { textContent: h }), ...k);
  for (const k of ["total", "merchant", "tax_id", "customer", "customer_tax_id", "number", "date", "time", "subtotal", "tax", "payment"]) { const x = f[k]; if (!x) continue; const s = typeof x.value === "number" ? cash(x.value, cu) : k === "payment" ? t()[x.value] : k === "date" ? new Date(x.value + "T12:00").toLocaleDateString(lang, { day: "numeric", month: "long", year: "numeric" }) : x.value, dd = el("dd", { textContent: s }); if (x.confidence < LOW) dd.append(el("small", { textContent: t().unsure })); dl.append(link(x.lines, el("div", { className: k === "total" ? "big" : "" }, el("dt", { textContent: t()[k] }), dd))); }
  v.append(dl.children.length ? box(t().fields, dl) : el("p", { className: "empty", textContent: t().nofields }));
  const said = { items_add_up: "sum", cash_minus_change: "change", qr_total: "qrt", lines_add_up: "lines", base_plus_tax: "vat" }, C = d.checks.filter(c => c.expected !== undefined && c.found !== null); if (C.length) v.append(el("section", {}, ...C.map(c => el("p", { className: c.ok ? "proof" : "proof no", textContent: t()[said[c.check]](c.ok, ...(c.check === "lines_add_up" ? [c.found, c.expected, c.hint] : [cash(c.found, cu), cash(c.expected, cu)])) }))));
  for (const b of d.blocks) if (b.type === "table") v.append(box(b.role === "items" ? t().items : t().table, drawTable(b, d)));
  if (p.pics.length) v.append(box(t().pics, el("div", { className: "pics" }, ...p.pics.map(({ block: b, url }) => link([`p${b.id}`], el("figure", {}, el("img", { src: url, alt: t()[b.kind] }), el("figcaption", { textContent: b.data ? `${t()[b.kind]}: ${b.data}` : t()[b.kind] })))))));
}

// ---------------------------------------------------------------- taking it away
const stem = () => doc.name.replace(/\.[^.]+$/, "").replace(/[^\p{L}\p{N}_-]+/gu, "-") || "receipt", tables = () => doc.pages.filter(p => p.twin).flatMap((p, i) => p.twin.blocks.filter(b => b.type === "table").map(b => ({ b, page: i + 1 }))), svgText = p => new XMLSerializer().serializeToString(sheet(p, false));
function give(b, name) { const a = el("a", { href: URL.createObjectURL(b), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4); }
const pick = () => { const P = doc.pages[cur], T = P?.twin?.blocks.filter(b => b.type === "table") || []; return T.find(b => b.role === "items") || T[0]; };
function flash(b, s) { b.textContent = s; setTimeout(buttons, 1500); }
$("copy").addEventListener("click", async () => { const b = tab === "doc" && pick(); if (tab === "doc" && !b) return flash($("copy"), t().nothing); await navigator.clipboard.writeText(tab === "twin" ? doc.pages[cur].read.text : tab === "doc" ? grid(b, lang).map(r => r.map(c => String(c).replace(/[\t\n]/g, " ")).join("\t")).join("\n") : $("v-" + tab).textContent); flash($("copy"), t().copied); });
$("save").addEventListener("click", () => {
  if (tab === "twin") give(new Blob([svgText(doc.pages[cur])], { type: "image/svg+xml" }), `${stem()}${doc.count > 1 ? "-" + (cur + 1) : ""}.svg`); else if (tab === "doc") { const b = pick(); if (!b) return flash($("save"), t().nothing); give(new Blob([csv(grid(b, lang))], { type: "text/csv" }), `${stem()}.csv`); }
  else give(new Blob([$("v-" + tab).textContent], { type: tab === "md" ? "text/markdown" : "application/json" }), `${stem()}.${tab}`);
});
$("zip").addEventListener("click", async () => {
  const { zip } = await import("./zip.js"), bytes = u => Uint8Array.from(atob(u.split(",")[1]), c => c.charCodeAt(0)), F = [[`${stem()}.md`, $("v-md").textContent], [`${stem()}.json`, $("v-json").textContent]];
  tables().forEach(({ b, page }, i) => F.push([`tables/p${page}-${i + 1}.csv`, csv(grid(b, lang))])); doc.pages.forEach((p, i) => { if (!p.twin) return; F.push([`twin/p${i + 1}.svg`, svgText(p)]); p.pics.forEach(q => F.push([q.block.file, bytes(q.url)])); }); give(zip(F), `${stem()}.zip`);
});
function buttons() { $("copy").textContent = t().copy[tab]; $("save").textContent = t().save[tab]; }
function go(name, focus) { tab = name; for (const b of document.querySelectorAll("[role=tab]")) { const on = b.id === "t-" + name; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; $("v-" + b.id.slice(2)).hidden = !on; if (on && focus) b.focus(); } buttons(); }

// ---------------------------------------------------------------- controls
const TABS = ["twin", "doc", "md", "json"]; for (const n of TABS) $("t-" + n).addEventListener("click", () => go(n));
document.querySelector("[role=tablist]").addEventListener("keydown", e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); go(TABS[(TABS.indexOf(tab) + d + 4) % 4], true); } });
$("prev").addEventListener("click", () => { cur--; show(); }); $("next").addEventListener("click", () => { cur++; show(); });
const toDesk = () => $("desk").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
$("file").addEventListener("change", e => { const f = e.target.files[0]; e.target.value = ""; if (f) { toDesk(); open(f); } });
for (const b of document.querySelectorAll("[data-sample]")) b.addEventListener("click", async () => { try { const n = b.dataset.sample + (b.dataset.sample === "invoice" ? ".pdf" : ".jpg"), r = await fetch("samples/" + n); if (!r.ok) throw 0; open(await r.blob(), n); } catch { say(s => s.broken, true); } });
let over = 0; addEventListener("dragenter", e => { if (e.dataTransfer?.types.includes("Files")) { over++; $("desk").classList.add("dropping"); } }); addEventListener("dragleave", () => { if (over && !--over) $("desk").classList.remove("dropping"); }); addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); over = 0; $("desk").classList.remove("dropping"); const f = e.dataTransfer.files[0]; if (f) { toDesk(); open(f); } });
addEventListener("paste", e => { const f = [...e.clipboardData.files].find(f => f.type.startsWith("image/") || f.type === "application/pdf"); if (f) { toDesk(); open(f); } });
$("theme").addEventListener("click", () => { const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; r.dataset.theme = dark ? "light" : "dark"; try { localStorage.setItem("theme", r.dataset.theme); } catch {} });
function speak(l) {
  lang = l; document.documentElement.lang = l; for (const e of document.querySelectorAll("[data-t]")) e.textContent = (l === "es" ? ES : EN)[e.dataset.t] ?? EN[e.dataset.t]; for (const e of document.querySelectorAll("[data-a]")) e.setAttribute("aria-label", LABEL[l][e.dataset.a]);
  for (const e of document.querySelectorAll(".results td")) if (/^\d+[.,]\d+$/.test(e.textContent)) (e.firstElementChild || e).textContent = e.textContent.replace(/[.,]/, l === "es" ? "," : ".");
  $("lang").textContent = l === "es" ? "EN" : "ES"; $("lang").setAttribute("aria-label", l === "es" ? "English" : "Español"); $("state").textContent = last(t()); buttons(); if (doc) { show(); facts(); }
}
$("lang").addEventListener("click", () => speak(lang === "es" ? "en" : "es")); speak((navigator.language || "en").toLowerCase().startsWith("es") ? "es" : "en");

// the page opens with a real reading of the first sample, kept from before, so there is something to touch while the reader downloads
(async () => { try { await Promise.all([document.fonts.load("400 20px Inter"), document.fonts.load("650 20px Inter")]); const [j, i] = await Promise.all([fetch("samples/cafe.json").then(r => r.json()), fetch("samples/cafe.jpg").then(r => r.blob())]), b = await createImageBitmap(i); if (doc) return; const mine = start("cafe.jpg", 1, true); if (await read(shrink(b), mine, j)) finish(); } catch {} })();
