// From lines of text to a document: what each line is, which lines make a table, and what the receipt says.
// Only rules and geometry, no network and no guessing: every line that was read ends up in exactly one block, and every field points at the lines it came from.
//   twin(page) -> { width, height, tilt, cells, blocks, fields, items, checks }        markdown(docs, name)   data(docs, name)   csv(rows)

const med = v => { const a = [...v].sort((x, y) => x - y), n = a.length; return n ? n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2 : 0; };
const bare = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

// ---------------------------------------------------------------- amounts, dates, tax numbers
const CUR = "(?:rm|rp\\.?|eur|euros?|usd|gbp|[$€£])", TAIL = "(?:\\s*(?:€|eur|euros?|[a-z*#]|sr|zrl|zrs|zr|os|sst?|gst|tx|t[1-9])\\.?)?";
const MONEY = new RegExp(`^${CUR}?\\s*[-−]?\\s*${CUR}?\\s*(\\d{1,3}(?:[.,]\\d{3})+(?:[.,]\\d{1,2})?|\\d+[.,]\\d{2}|\\d+)\\s*-?${TAIL}$`, "i"), ENDS = new RegExp(`^(.*[^\\d\\s.,:/@%x-][^\\d]*?|.*\\d\\s*[a-z)%]+)\\s*[.:]*\\s+((?:${CUR}\\s*)?-?\\d{1,3}(?:[.,]\\d{3})*[.,]\\d{2,3}${TAIL})$`, "i");
/** "1.450,30 €" -> { value, cents, sep }; null when it is not an amount. strong: written like money, not like a count */
export function money(s) {
  s = s.trim().replace(/^:\s*/, ""); const m = s.match(MONEY); if (!m) return null; const t = m[1], k = Math.max(t.lastIndexOf("."), t.lastIndexOf(",")), tail = k < 0 ? 0 : t.length - k - 1;
  const cents = tail > 0 && tail < 3, n = +(cents ? t.slice(0, k).replace(/[.,]/g, "") + "." + t.slice(k + 1) : t.replace(/[.,]/g, ""));
  return { value: /[-−](?!\s+\d)/.test(s) ? -n : n, cents, strong: k > 0 || new RegExp(CUR, "i").test(s) };
}
const MON = { ene: 1, jan: 1, feb: 2, mar: 3, abr: 4, apr: 4, may: 5, mei: 5, jun: 6, jul: 7, ago: 8, aug: 8, agu: 8, sep: 9, oct: 10, okt: 10, nov: 11, dic: 12, dec: 12, des: 12 };
/** The first real date in a text, as 2023-03-19. Day before month, as in Europe, unless that is impossible */
export function date(s) {
  const ok = (y, m, d) => { y = +y; m = +m; d = +d; if (y < 100) y += 2000; if (m > 12 && d <= 12) [m, d] = [d, m]; return y > 1989 && y < 2100 && m > 0 && m < 13 && d > 0 && d < 32 ? `${y}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}` : null; };
  let m; if (m = s.match(/(?<!\d)(20\d\d)([-/.])(\d\d?)\2(\d\d?)(?!\d)/)) return ok(m[1], m[3], m[4]);
  if (m = s.match(/(?<!\d)(\d\d?)\s?([-/.])\s?(\d\d?)\s?\2\s?((?:19|20)\d\d|\d\d)(?!\d)/)) return ok(m[4], m[3], m[1]);
  if (m = bare(s).match(/(?<!\d)(\d\d?)[-/. ]*(?:de )?([a-z]{3})[a-z]*[-/., ]*(?:del? )?((?:19|20)\d\d|\d\d)(?!\d)/)) if (MON[m[2]]) return ok(m[3], MON[m[2]], m[1]);
  if (m = bare(s).match(/\b([a-z]{3})[a-z]* (\d\d?),? ((?:19|20)\d\d)(?!\d)/)) if (MON[m[1]]) return ok(m[3], MON[m[1]], m[2]);
  return null;
}
const time = s => s.match(/(?<!\d[:.]?)([01]?\d|2[0-3])[:.]([0-5]\d)(?:[:.][0-5]\d)?(?![\d.,€%])/);
/** A Spanish NIF, CIF or NIE whose control character is right */
export function nif(s) {
  for (const m of s.toUpperCase().matchAll(/(?<![A-Z0-9])(?:ES)?[- ]?([A-Z]?)[-. ]?(\d{1,2}[. ]?\d{3}[. ]?\d{3})[-. ]?([A-Z]?)(?![A-Z0-9])/g)) {
    const n = m[2].replace(/\D/g, ""), L = "TRWAGMYFPDXBNJZSQVHLCKE"; let a = m[1], z = m[3];
    if (!a && n.length === 8 && z && L[n % 23] === z) return n + z;
    if (/[XYZ]/.test(a) && a && n.length === 7 && L[("XYZ".indexOf(a) + n) % 23] === z) return a + n + z;
    if (/[A-HJNP-SUVW]/.test(a) && a && (n.length === 8 && !z || n.length === 7 && z)) {
      const d = n.slice(0, 7); let t = 0; for (let i = 0; i < 7; i++) { const v = +d[i] * (i % 2 ? 1 : 2); t += i % 2 ? v : Math.floor(v / 10) + v % 10; } const c = (10 - t % 10) % 10;
      if (z ? "JABCDEFGHI"[c] === z : +n[7] === c) return a + n + z;
    }
  }
  return null;
}

// ---------------------------------------------------------------- the words of receipts, in Spanish, English, Malay and Indonesian
const W = {
  total: /\b(total(?!\s*(?:qty|disc|desc|dto|uni|pcs|sav|ahorr|gst|iva|tax|imp\b))|importe(?=\s*[:€]|\s*total|$)|a pagar|amount due|net(?:t|i)? (?:amt|total)|grand ?total|total due|tot)\b/,
  best: /(a pagar|grand ?total|amount due|total due|importe total|total compra|total ticket|total factura|total \(?(?:incl|rm|eur|€)|rounded|total sales? \(?incl|nett? total|total payable)/,
  not: /(sub ?-?total|total sub|base|cuota|excl|before|sin iva|qty|accepted|discount|descuento|ahorro|saving|puntos|points|rounding|total iva|total gst|gst total|total tax|cambio|change|kembali|entregado|s[au]b)/,
  sub: /(sub ?-?(?:total|ttl)|total sub|base impon|excl|sin iva|\bdpp\b)/, tax: /(\biva\b|\bgst\b|\bvat\b|\btax\b|\bppn\b|\bpb ?1\b|\bpjk\b|\bpajak\b|\bigic\b|impuesto|\bsst\b)/, cash: /(\bcash\b|efectivo|contado|entregado|entrega\b|recibido|tunai|tendered|accepted|\bpaid\b|\bbayar\b)/, change: /(\bchanged?\b|cambio|devoluci|kembali|vuelta|a devolver)/,
  card: /(\bvisa\b|master ?card|tarjeta|\bcard\b|\bdebit|credit|kartu|contactless|bizum|\bamex\b|maestro)/, off: /(^desc\b|dto\b|descuento|\bdisc\b|discount|ahorro|promo|oferta|voucher|coupon|cupon)/, service: /(serv(?:ice|\.)? ?(?:charge|chg)?|round|redondeo|propina|\btip\b|adj)/,
  head: /(descripci|description|\bdesc\b|\bdescri|\bitems?\b|articulo|producto|concepto|\bqty\b|\bcant|unid|\buds?\b|\bprice|\bprecio|\bpvp\b|\bp\.? ?unit|u\.price|importe|\bamount\b|\bamt\b|\btotal\b|\brm\b|harga|jumlah|\bdto\b|\bref\b|\bcode?\b|codigo)/g,
};
const COUNT = /(items?\b|articulos|\bart\b|\bpcs\b|\blineas\b)/, UNITS = /\b(kg|eur|euros?|uds?|pcs|unid|bags?|botol|peti|pkt|ctn|btl|box|pack|sets?|nos|unit)\b/gi;
const QTY = /^(\d{1,3}|\d+[.,]\d{1,3})\s?(?:x|ud|uds|u|un|pcs?|kg|k|@)?\.?$/i, RATE = /(\bkg\b|\/\s?(?:kg|ud|l)\b|\bx\b|@|\dx\b|\bx\d|\/ud)/i;

// ---------------------------------------------------------------- the page, straight
/** Boxes turned upright and level: the page as it would be if the photo had been taken from above */
function level(page) {
  const k = page.turned / 90, W0 = page.width, H0 = page.height, up = ([x, y]) => [[x, y], [y, W0 - x], [W0 - x, H0 - y], [H0 - y, x]][k], w = k % 2 ? H0 : W0, h = k % 2 ? W0 : H0;
  const all = [...page.lines, ...page.doubtful.map(l => ({ ...l, out: true }))].map((l, i) => ({ ...l, i, q: l.box.map(up) })), long = all.filter(l => Math.hypot(l.q[1][0] - l.q[0][0], l.q[1][1] - l.q[0][1]) > 2.5 * Math.hypot(l.q[3][0] - l.q[0][0], l.q[3][1] - l.q[0][1]));
  const a = med((long.length > 2 ? long : all).map(l => Math.atan2(l.q[1][1] - l.q[0][1], l.q[1][0] - l.q[0][0]))), c = Math.cos(-a), s = Math.sin(-a), cx = w / 2, cy = h / 2, turn = ([x, y]) => [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c];
  const cells = all.map(l => { const q = l.q.map(turn), x0 = Math.min(q[0][0], q[3][0]), x1 = Math.max(q[1][0], q[2][0]), y = q.reduce((t, p) => t + p[1], 0) / 4, hh = Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]); return { i: l.i, text: l.text, conf: l.confidence, row: l.row, out: !!l.out, x0, x1, y, h: hh, s: (q[1][1] - q[0][1] + q[2][1] - q[3][1]) / 2 / Math.max(1, x1 - x0) }; });
  if (!bend(cells.filter(c => !c.out), cells, cx) && Math.abs(a) > .008 && cells.some(c => BUYER.test(bare(c.text)))) rerow(cells.filter(c => !c.out));
  const o = turn(up([0, 0])), i = turn(up([1, 0])), j = turn(up([0, 1])), M = [i[0] - o[0], i[1] - o[1], j[0] - o[0], j[1] - o[1], o[0], o[1]];          // photo -> straight page, as a canvas transform
  return { w, h, tilt: a * 180 / Math.PI, cells, M };
}

/** A photo taken at an angle tilts the bottom of the paper differently from the top: the slope is a line in y. Heights are corrected with it and the rows made again */
function bend(G, all, cx) {
  const L = G.filter(c => c.x1 - c.x0 > 3 * c.h); if (L.length > 5) {
    const S = []; for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) { const d = L[j].y - L[i].y; if (Math.abs(d) > 4 * L[i].h) S.push((L[j].s - L[i].s) / d); }
    if (S.length > 5) { const b = med(S), a = med(L.map(c => c.s - b * c.y)), e0 = med(L.map(c => Math.abs(c.s))), e1 = med(L.map(c => Math.abs(c.s - a - b * c.y))); if (e1 < .7 * e0 && e0 > .004) for (const c of all) c.y -= Math.max(-.12, Math.min(.12, a + b * c.y)) * ((c.x0 + c.x1) / 2 - cx); else return void all.forEach(c => { delete c.s; }); } else return void all.forEach(c => { delete c.s; });
    rerow(G); all.forEach(c => { delete c.s; }); return true;
  }
  all.forEach(c => { delete c.s; });
}
function rerow(G) {
    const R = []; for (const c of [...G].sort((p, q) => p.y - q.y)) { const r = R[R.length - 1]; if (r && c.y - r.reduce((t, k) => t + k.y, 0) / r.length < .45 * Math.min(c.h, med(r.map(k => k.h))) && !r.some(k => Math.min(c.x1, k.x1) - Math.max(c.x0, k.x0) > .3 * Math.min(c.x1 - c.x0, k.x1 - k.x0))) r.push(c); else R.push([c]); }
    R.forEach((r, n) => r.forEach(c => { c.row = n; }));
}

/** "BREAD 1,45" read as one piece is a name and an amount */
function split(c) {
  const m = !money(c.text) && c.text.match(ENDS); if (!m || date(c.text) && !/[a-z]{3}/i.test(m[1]) || !money(m[2])) return [c]; const at = c.text.length - m[2].length, x = c.x0 + (c.x1 - c.x0) * at / c.text.length;
  return [{ ...c, text: m[1].trim(), x1: x - c.h * .2, part: 0 }, { ...c, text: m[2], x0: x, part: 1 }];
}
const strong = c => { const m = money(c.text); return m && m.strong ? m : null; }, words = r => r.cells.filter(c => /\p{L}{2}/u.test(c.text) && !money(c.text)).map(c => c.text).join(" "), text = r => r.cells.map(c => c.text).join(" ");
const boxOf = C => [Math.min(...C.map(c => c.x0)), Math.min(...C.map(c => c.y - c.h / 2)), Math.max(...C.map(c => c.x1)), Math.max(...C.map(c => c.y + c.h / 2))];
const confOf = C => Math.min(1, C.reduce((s, c) => s + c.conf * Math.max(1, c.text.length), 0) / Math.max(1, C.reduce((s, c) => s + Math.max(1, c.text.length), 0)));

/** Columns of rows whose cells line up: cells that share width share a column. null when two cells of a row fall in the same one */
function columns(R) {
  const all = R.flatMap(r => r.cells.map(c => { const p = Math.min((c.x1 - c.x0) * .18, c.h); return [c.x0 + p, c.x1 - p, c]; })).sort((a, b) => a[0] - b[0]), G = [];
  for (const [a, b, c] of all) { const g = G[G.length - 1]; if (g && a < g.b) { g.b = Math.max(g.b, b); g.C.push(c); } else G.push({ b, C: [c] }); }
  const at = new Map(); G.forEach((g, i) => g.C.forEach(c => at.set(c, i)));
  const rows = R.map(r => { const o = Array(G.length).fill(""); for (const c of r.cells) { const i = at.get(c); o[i] = o[i] ? null : c.text; if (o[i] === null) return null; } return o; });
  return rows.includes(null) || G.length < 2 ? null : rows;
}

// ---------------------------------------------------------------- items: a name, how many, at what price, how much
const bareRow = C => !C.some(c => /\p{L}{3}/u.test(c.text.replace(UNITS, "")) || /\p{L}{4}/u.test(c.text)  && !/^\W*\d/.test(c.text));
function items(R) {
  const I = []; let wait = [];
  const free = () => { for (const r of wait) I.push({ name: text(r), qty: null, unit: null, amount: null, rows: [r] }); wait = []; };
  for (let ri = 0; ri < R.length; ri++) {
    const r = R[ri], last = r.cells[r.cells.length - 1], C = [...r.cells]; let tag = ""; if (C.length > 2 && /^(\*?[A-Z]{1,3}|\*S?)$/.test(last.text) && strong(C[C.length - 2])) tag = C.pop().text;
    const z = C[C.length - 1], name = r => words(r), nm = name({ cells: C }), rate = RATE.test(text({ cells: C })), only = bareRow(C);
    const plain = money(z.text) && !/^0\d/.test(z.text) && !/\d{7}/.test(z.text); let am = strong(z); if (!am && C.length > 1 && plain && !QTY.test(z.text) || C.length > 1 && z.text === "0") am = money(z.text);
    const it = { name: "", qty: null, unit: null, amount: am ? am.value : null, shown: am ? z.text : "", tag, rows: [r] }, rest = am ? C.slice(0, -1) : C;
    const nums = [], names = []; for (const c of rest) { const t = c.text.replace(/^[xX@*]\s?|\s?[xX@]$/g, "").trim(), m = money(t); if (m) nums.push([c, m, t]); else names.push(c.text); }
    if (am && nums.length) { const u = nums.filter(n => n[1].cents || n[1].strong), q = nums.filter(n => !u.includes(n)); if (u.length) { it.unit = u[0][1].value; u.slice(1).forEach(n => names.push(n[0].text)); } if (q.length && QTY.test(q[0][2])) { it.qty = q[0][1].value; q.slice(1).forEach(n => names.push(n[0].text)); } else q.forEach(n => names.push(n[0].text)); }
    else nums.forEach(n => names.push(n[0].text));
    const many = wait.length > 1 && R[ri + 1] && R[ri + 1].cells.length === 1 && strong(R[ri + 1].cells[0]) && C.length === 1;
    if (only && am && wait.length && !many) { const w = wait.pop(); free(); it.name = text(w); it.note = names.join(" "); it.rows = [w, r]; I.push(it); continue; }     // the name was on the line above
    if (only && !am) { const p = I[I.length - 1]; if (rate && p && !wait.length && p.amount !== null) { p.note = [p.note, text(r)].filter(Boolean).join(" "); p.rows.push(r); } else wait.push(r); continue; }
    if (only && am && I.length && rate && I[I.length - 1].amount === null) { const p = I[I.length - 1]; p.amount = am.value; p.shown = z.text; p.qty ??= it.qty; p.unit ??= it.unit; p.note = [p.note, names.join(" ")].filter(Boolean).join(" "); p.rows.push(r); continue; }
    if (!am) { wait.push(r); continue; }
    if (wait.length && it.qty === null) { const w = wait[wait.length - 1], m = bareRow(w.cells) && text(w).match(/(\d{1,3})\s?[xX@*]+\s*@?\s*(\d+(?:[.,]\d+)*)/), u = m && money(m[2]); if (u && Math.abs(+m[1] * u.value - it.amount) < .02) { wait.pop(); it.qty = +m[1]; it.unit = u.value; it.rows = [w, r]; } }   // 3x @6500, and the name below
    free(); let n = names.join(" ").trim(); const m = it.qty === null && n.match(/^(\d{1,2})\s?[xX]?\s+(?=\p{L})/u); if (m) { it.qty = +m[1]; n = n.slice(m[0].length); }
    it.name = n || (it.amount < 0 ? "" : z.text); if (!n) it.bare = true; if (W.off.test(bare(n)) || it.amount < 0) it.discount = true; I.push(it);
  }
  free(); for (const i of I) { const t = i.note || i.name, m = t.match(/(\d+[.,]\d{1,3}|\d{1,3})\s?(kg|k|x|@|uds?)?\s*[xX@*]?\s*(\d+[.,]\d{2})\b/i); if (i.note && m) { const a = +m[1].replace(",", "."), b = +m[3].replace(",", "."); if (i.amount !== null && Math.abs(a * b - i.amount) <= .02 + .005 * Math.abs(i.amount)) { i.qty = a; i.unit = b; if (/kg/i.test(t)) i.measure = "kg"; } } }
  return I;
}

// ---------------------------------------------------------------- invoices: the titles of the columns say what each figure is
const TITLES = [["qty", /^(cant(?:idad)?|qty|quantity|uds?|unid(?:ades)?|units)\b\.?/], ["ref", /^(ref(?:erencia)?|cod(?:igo)?|code|sku)\b\.?/], ["name", /^(descripcion|description|concepto|articulo|producto|detalle|item)s?\b/], ["tax", /^(?:%\s*)?(?:i\.?v\.?a|igic|vat|gst|tax)\b\.?(?:\s*%)?/], ["off", /^(?:%\s*)?(?:dto|dcto|descuento|discount|disc|desc)\b\.?(?:\s*%)?/],
  ["unit", /^(?:p(?:recio|\.)?\s*(?:unit(?:ario)?|ud|u)\b\.?|precio|unit price|price|pvp)/], ["base", /^(base(?: imponible)?|neto|net)\b/], ["amount", /^(importe|total|amount|subtotal)\b/]];
const part = (c, a, b) => { const k = (c.x1 - c.x0) / Math.max(1, c.text.length); return { ...c, text: c.text.slice(a, b).trim(), x0: c.x0 + k * a, x1: c.x0 + k * b }; };
function titles(H) {
  const T = []; for (const c of H.cells) { let odd = 0, any = false; const s = bare(c.text), other = to => { const w = s.slice(odd, to).trim(); if (w && /[a-z€%]/.test(w)) T.push({ key: "?" + T.length, ...part(c, odd, to) }); }; for (let at = 0; at < s.length;) { const rest = s.slice(at), gap = rest.match(/^\s+/); if (gap) { at += gap[0].length; continue; } const f = TITLES.map(([key, re]) => [key, rest.match(re)]).find(x => x[1]), n = f ? f[1][0].length : rest.match(/^\S+/)[0].length; if (f) { if (!any) other(at); any = true; T.push({ key: f[0], ...part(c, at, at + n) }); } at += n; } if (!any) other(s.length); }
  if (!T.some(t => t.key === "name")) { const t = T.find(t => t.key === "off" && /^desc/i.test(t.text)); if (t) t.key = "name"; } const A = T.filter(t => t.key === "amount"); A.slice(0, -1).forEach(t => { t.key = "base"; });
  return new Set(T.map(t => t.key)).size === T.length ? T : [];
}
const val = s => { const m = money(s); return m ? m.value : /^-?\d+[.,]\d+$/.test(s.trim()) ? +s.trim().replace(",", ".") : null; }, rate = s => { const m = String(s || "").match(/(\d+(?:[.,]\d+)?)/); return m ? +m[1].replace(",", ".") : null; };
/** What a price can mean: 1.250 is a thousand and something or, with three decimals, one and a bit. The first is the usual one */
const prices = s => { const v = val(s), m = String(s || "").replace(/[€\s]/g, "").match(/^(\d{1,3})[.,](\d{3})$/); return v === null ? [] : m ? m[1] === "0" ? [+`0.${m[2]}`] : [v, +`${m[1]}.${m[2]}`] : [v]; };
/** Does quantity by price, less the discount, give the base or the amount of the line, with its tax or without? */
const gives = (q, p, off, tax, base, amount) => { if (q === null || p === null) return false; const n = q * p * (1 - (off || 0) / 100), eq = (a, b) => b !== null && Math.abs(a - b) < .0151; return eq(n, amount) || eq(n, base) || eq(n * (1 + (tax || 0) / 100), amount); };
/** The rows under four titles or more, each figure in the column it stands in. null when the titles do not explain the rows: then the rules for receipts decide.
 *  A title that is not in the list is a column all the same: words under it make it the name, and it is the quantity or the price only if the multiplication proves it */
function ruled(H, Z, mh) {
  const T = titles(H); let K = T.map(t => t.key); if (T.length < 4 || !K.includes("amount")) return null; const sure = K.filter(k => k[0] !== "?").length;
  if (!K.includes("name")) { const X = Z.map(r => r.cells.filter(c => /\p{L}{3}/u.test(c.text) && !money(c.text)).sort((a, b) => b.text.length - a.text.length)[0]).filter(Boolean).map(c => c.x0), t = X.length > .6 * Z.length && T.filter(t => t.key[0] === "?").sort((a, b) => Math.abs(a.x0 - med(X)) - Math.abs(b.x0 - med(X)))[0]; if (!t) return null; t.key = "name"; K = T.map(t => t.key); }
  const N = T[K.indexOf("name")], q = T.find(t => t.x0 < N.x0 && (t.key === "qty" || t.key[0] === "?")), out = [];
  for (const r of Z) {
    const o = T.map(() => ""), C = r.cells.flatMap(c => { const m = q && q.x0 < N.x0 && c.x0 < N.x0 - .5 * mh && c.text.match(/^(\d{1,4}(?:[.,]\d{1,3})?)\s+(?=.*\p{L}{2})/u); return m ? [part(c, 0, m[1].length), part(c, m[0].length, c.text.length)] : [c]; });
    for (const c of C) {
      const wordy = /\p{L}{2}/u.test(c.text) && !money(c.text), far = t => Math.max(0, t.x0 - c.x1, c.x0 - t.x1) + Math.abs(t.x1 - c.x1) * .05, S = T.map((t, i) => [t, i]).filter(([t]) => wordy ? t.key === "name" || t.key === "ref" : t.key !== "name" && (!/%/.test(c.text) || t.key === "tax" || t.key === "off" || t.key[0] === "?"));
      if (!S.length) return null; const i = S.reduce((a, b) => (wordy ? Math.abs(b[0].x0 - c.x0) < Math.abs(a[0].x0 - c.x0) : far(b[0]) < far(a[0])) ? b : a)[1]; if (o[i] && !wordy) return null; o[i] = o[i] ? o[i] + " " + c.text : c.text;
    }
    const n = K.indexOf("name"), p = out[out.length - 1]; if (p && o.every((s, i) => i === n || !s)) { p.o[n] = (p.o[n] + " " + o[n]).trim(); p.rows.push(r); } else out.push({ o, rows: [r], full: !!o[n] && !!money(o[K.indexOf("amount")]) });
  }
  const at = (o, k) => K.includes(k) ? o[K.indexOf(k)] : ""; if (!out.length || out.filter(x => x.full).length < .7 * out.length) return null;                                   // name on one line and figures on the next: a receipt
  // the columns with an unknown title, settled by the figures; and with less than four known titles, nothing is believed without that proof
  const all = (qk, uk) => { const f = out.map(({ o }) => o).filter(o => val(o[qk]) !== null && val(o[uk]) !== null), ok = f.filter(o => prices(o[uk]).some(p => gives(val(o[qk]), p, rate(at(o, "off")), rate(at(o, "tax")), val(at(o, "base")), val(at(o, "amount"))))); return f.length >= .6 * out.length && ok.length >= .7 * f.length; }, odd = () => K.map((k, i) => k[0] === "?" ? i : -1).filter(i => i >= 0);
  const Q0 = K.indexOf("qty"), U0 = K.indexOf("unit"); if (Q0 < 0 && U0 >= 0) { const i = odd().find(i => all(i, U0)); if (i !== undefined) K[i] = "qty"; } else if (Q0 >= 0 && U0 < 0) { const i = odd().find(i => all(Q0, i)); if (i !== undefined) K[i] = "unit"; }
  else if (Q0 < 0) { const O = odd(); for (const i of O) for (const j of O) if (i < j && !K.includes("qty") && all(i, j)) { const back = /€/.test(T[i].text) && !/€/.test(T[j].text) || out.some(({ o }) => /€/.test(o[i]) && !/€/.test(o[j])); K[back ? j : i] = "qty"; K[back ? i : j] = "unit"; } }
  if (sure < 4 && !(K.includes("qty") && K.includes("unit") && all(K.indexOf("qty"), K.indexOf("unit")))) return null;
  const price = o => { const P = prices(at(o, "unit")); return P.find(p => gives(val(at(o, "qty")), p, rate(at(o, "off")), rate(at(o, "tax")), val(at(o, "base")), val(at(o, "amount")))) ?? P[0] ?? null; };
  return { heads: T.map(t => t.text), rows: out.map(x => x.o), from: out.map(x => x.rows), items: out.map(({ o, rows }) => ({ name: at(o, "name"), ref: at(o, "ref") || null, qty: val(at(o, "qty")), unit: price(o), base: val(at(o, "base")), tax: rate(at(o, "tax")), off: rate(at(o, "off")), amount: val(at(o, "amount")), shown: at(o, "amount"), rows })) };
}
/** Quantity by price, less the discount, plus the tax: does each line give the amount printed on it? */
function lineCheck(I) {
  let n = 0, good = 0, cash = 0; const eq = (a, b) => Math.abs(a - b) < .0151;
  for (const i of I) { if (i.qty === null || i.unit === null || i.amount === null || i.base === null && i.tax === null && i.off === null) continue; n++; const g = i.qty * i.unit, up = 1 + (i.tax || 0) / 100, net = +(g * (1 - (i.off || 0) / 100)).toFixed(2), b = i.base ?? net; if (eq(net, b) && (eq(b * up, i.amount) || eq(b, i.amount))) good++; else if (i.off && (eq((g - i.off) * up, i.amount) || eq(g - i.off, i.amount))) cash++; }
  return n ? { check: "lines_add_up", ok: good === n, found: good, expected: n, ...(cash && cash === n - good ? { hint: "discount_is_money" } : {}) } : null;
}
const BUYER = /^(cliente|destinatario|receptor|datos del (?:cliente|destinatario|receptor)|facturar a|facturado a|bill(?:ed)? to|customer|sold to|comprador|arrendatario)\b/, SELLER = /^(emisor|proveedor|vendedor|arrendador|expedidor|profesional|autonomo|datos del (?:emisor|proveedor|vendedor)|seller|supplier|issued by)\W*$/, TAG = /^(nombre(?: y apellidos)?|razon social|nombre o razon social|n\.?i\.?f\.?|c\.?i\.?f\.?|domicilio|direccion|poblacion|localidad|c\.?p\.?|telefono|email|name|address)\W*$/, TAXNO = /(?:\b(?:n\.?i\.?f|c\.?i\.?f|n\.?i\.?e|vat|tax id)\b\.?(?:\s*\/\s*(?:cif|nif|nie|dni))?)\s*(?:no|n[ºo.]*)?\s*[.:]\s*([A-Z0-9][A-Z0-9.\-]{4,})/i;
const taxNo = s => { const n = nif(s); if (n) return n; const m = s.match(TAXNO); return m && /\d/.test(m[1]) ? m[1].replace(/[.\-]+$/, "") : null; };
/** The lines above and below one that belong to the same address: close, and under each other */
function around(c0, C, mh, up) {
  const G = [c0]; for (const d of up ? [1, -1] : [1]) { let y = c0.y; for (const c of C.filter(c => c !== c0 && (c.y - c0.y) * d > 0).sort((a, b) => (a.y - b.y) * d)) { if (Math.abs(c.y - y) > 2.6 * mh) break; const x0 = Math.min(...G.map(g => g.x0)), x1 = Math.max(...G.map(g => g.x1)); if (c.x0 > x1 || c.x1 < x0) continue; if (/^(factura|invoice|ticket|recibo|fecha|date|n[ºo.]* ?factura)\b/.test(bare(c.text)) || BUYER.test(bare(c.text)) || SELLER.test(bare(c.text))) break; G.push(c); y = c.y; } }
  for (const g of [...G]) if (TAG.test(bare(g.text))) { const v = C.filter(c => !G.includes(c) && c.x0 >= g.x1 - mh && Math.abs(c.y - g.y) < .5 * mh && c.x0 - g.x1 < 8 * mh && !TAG.test(bare(c.text))).sort((a, b) => a.x0 - b.x0)[0]; if (v) G.push(v); }          // "Nombre" and its value beside it
  return G.sort((a, b) => a.y - b.y || a.x0 - b.x0);
}

// ---------------------------------------------------------------- the document
export function twin(page) {
  const { w, h, tilt, cells, M: matrix } = level(page), good = cells.filter(c => !c.out), mh = med(good.map(c => c.h)) || 1, by = new Map(); for (const c of good) { if (!by.has(c.row)) by.set(c.row, []); by.get(c.row).push(...split(c)); }
  const R = [...by.values()].map(C => { C.sort((a, b) => a.x0 - b.x0); return { cells: C, y: med(C.map(c => c.y)), h: med(C.map(c => c.h)) }; }).sort((a, b) => a.y - b.y); R.forEach((r, i) => { const k = r.cells.findIndex(c => /^total a$/i.test(c.text.trim())), q = R[i + 1]; if (k >= 0 && q && q.cells.length === 1 && /^pagar:?$/i.test(q.cells[0].text.trim()) && q.y - r.y < 2.6 * mh) { r.cells.splice(k + 1, 0, q.cells[0]); R.splice(i + 1, 1); } });
  for (const r of R) { r.t = bare(text(r)); r.am = r.cells.map(strong).filter(Boolean); r.last = r.am.length ? r.am[r.am.length - 1] : null; }
  const F = {}, set = (k, value, C) => { F[k] ??= { value, text: C.map(c => c.text).join(" "), lines: [...new Set(C.map(c => c.i))], confidence: +confOf(C).toFixed(3) }; };

  // totals: the row that says so, its amount on the right or alone on a neighbouring row
  const near = i => { const r = R[i]; if (r.last) return [r.last, r.cells.filter(strong).pop()]; const n = r.cells.length > 1 && money(r.cells[r.cells.length - 1].text); if (n && !/%/.test(r.t)) return [n, r.cells[r.cells.length - 1]]; for (const j of [i + 1, i - 1]) { const q = R[j]; if (q && q.cells.length === 1 && Math.abs(q.y - r.y) < 2.2 * mh) { const m = strong(q.cells[0]); if (m) return [m, q.cells[0]]; } } return null; };
  const find = (re, no, pick) => { let best = null; R.forEach((r, i) => { const l = bare(words(r)) || r.t; if (!re.test(l) || no && no.test(l)) return; const a = near(i); if (!a || COUNT.test(l) && !a[0].cents) return; const s = pick ? pick(l, a[0].value, i, r) : -i; if (!best || s > best.s) best = { s, a, i, r }; }); return best; };
  const T = find(W.total, W.not, (l, v, i, r) => (W.best.test(l) ? 3 : 0) + (/^\W*(total|importe)\W*(rm|eur|€|\(.{1,4}\))?\W*$/.test(l) ? 2.5 : 0) + (v > 0 ? 2 : -4) + (r.h > 1.25 * mh ? 1 : 0) - i / R.length * .5);
  const says = (v, not) => { const i = R.findIndex(r => !(not || []).includes(r) && r.am.some(m => Math.abs(m.value - v) < .006)); return i < 0 ? null : { r: R[i], a: [{ value: v }, R[i].cells.find(c => { const m = strong(c); return m && Math.abs(m.value - v) < .006; })], i }; };
  const put = (k, f) => { if (f) set(k, f.a[0].value, [...f.r.cells.filter(c => !strong(c) || c === f.a[1]), ...(f.r.cells.includes(f.a[1]) ? [] : [f.a[1]])]); };
  const HELD = /\b(irpf|retencion(es)?)\b/, S = find(W.sub, HELD), X = find(W.tax, /(\birpf\b|\bretencion|incl|excl|total|reg|\bid\b|\bno\b|summary|invoice|amount|base)/), C$ = find(W.cash), G = find(W.change);

  // who it is for: the lines under "Cliente". What is there is not of who sends it
  const above = R.findIndex(r => r.cells.length > 1 && !/\d/.test(r.t) && (r.t.match(W.head) || []).length > 2), Q = (above < 0 ? R : R.slice(0, above)).flatMap(r => r.cells), B0 = Q.find(c => BUYER.test(bare(c.text)) && c.text.length < 60), buyer = B0 ? around(B0, Q, mh, false) : [], own = r => ({ ...r, cells: r.cells.filter(c => !buyer.includes(c)) }), Ro = R.map(own);
  if (buyer.length > 1) { const inline = B0.text.match(/^[^:]{4,30}:\s*(.*\p{L}{3}.*)$/u), n = inline ? B0 : buyer.slice(1).find(c => /\p{L}{3}/u.test(c.text) && !taxNo(c.text) && !TAG.test(bare(c.text))); if (n) set("customer", inline ? inline[1] : n.text, [n]); const k = buyer.find(c => taxNo(c.text)); if (k) set("customer_tax_id", taxNo(k.text), [k]); }
  else buyer.length = 0;

  // and who sends it, when a label says so
  { const c = Q.find(c => SELLER.test(bare(c.text)) && !buyer.includes(c)), G = c ? around(c, Q.filter(q => !buyer.includes(q)), mh, false).filter(q => q !== c) : [], n = G.find(c => /\p{L}{3}/u.test(c.text) && !taxNo(c.text) && !TAG.test(bare(c.text))), k = G.find(c => taxNo(c.text)); if (n && k) { set("merchant", n.text, [n]); set("tax_id", taxNo(k.text), [k]); } }

  // dates, numbers and who it is from
  const DUE = /\b(vencimiento|vence|vto|due|pagar antes)\b/; for (const r of R) { const d = !DUE.test(r.t) && date(text(r)); if (d) { set("date", d, r.cells); break; } }
  { const c = R.flatMap(r => DUE.test(r.t) ? r.cells : []).find(c => !DUE.test(bare(c.text)) && date(c.text)); if (c && (!F.date || R.findIndex(r => r.cells.includes(c)) < R.findIndex(r => !DUE.test(r.t) && date(text(r))))) { delete F.date; set("date", date(c.text), [c]); } }
  if (!F.date) for (const r of R) { const d = date(text(r)); if (d) { set("date", d, r.cells); break; } }
  const D = R.findIndex(r => date(text(r))); for (const i of [D, D + 1, D - 1, ...R.keys()]) { const r = R[i], m = r && time(text(r).replace(/\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}/, " ")); if (m && (Math.abs(i - D) < 2 || /hora|time|jam|\d:\d\d/.test(r.t))) { set("time", `${m[1].padStart(2, "0")}:${m[2]}`, r.cells); break; } }
  for (const r of Ro) { const n = nif(text(r)); if (n) { set("tax_id", n, r.cells); break; } }
  if (!F.tax_id) for (const r of Ro) { const m = text(r).match(/(?:GST|VAT|TAX|NPWP|SST|NIF|CIF)[^\d]{0,22}([A-Z]?[\d][\d.\-]{7,20}[A-Z]?)/i); if (m) { set("tax_id", m[1], r.cells); break; } }
  if (!F.tax_id && buyer.length) for (const r of Ro) { const c = r.cells.find(c => taxNo(c.text)); if (c) { set("tax_id", taxNo(c.text), [c]); break; } }
  for (const r of R) { const m = text(r).match(/(?:\bn[.ºo°]*\s*(?:de\s*)?factura|\bfactura\s*(?:n[uú]m(?:ero)?\b\.?|n[.ºo°]+)|\binvoice\s*(?:no|number|#))\s*[.:#]*\s*([A-Z]{0,4}[-/]?\d[\dA-Z]*(?:\s?[-/]\s?[\dA-Z]+)*)(?![\w])/i); if (m && !date(m[1])) { set("number", m[1].replace(/\s/g, ""), r.cells.filter(c => /factura|invoice|\d/i.test(c.text))); break; } }
  if (!F.number) { const C = R.flatMap(r => r.cells), c = C.find(c => /^((n[.ºo°]*|num(ero)?\.?)( de)? ?factura|factura|invoice (no|number)\.?)\s*:?$/.test(bare(c.text))) || C.find(c => /^num(ero|\.)?\s*:?$/.test(bare(c.text))), v = c && C.filter(q => q !== c && /^[A-Z]{0,4}[-/ ]?\d[\dA-Z]*(?:\s?[-/]\s?[\dA-Z]+)*$/i.test(q.text.trim()) && !date(q.text) && !(money(q.text)?.cents) && (Math.abs(q.y - c.y) < .6 * mh && q.x0 > c.x0 && q.x0 - c.x1 < 12 * mh || q.y > c.y && q.y - c.y < 2.6 * mh && q.x0 < c.x1 && q.x1 > c.x0)).sort((p, q) => Math.hypot(p.x0 - c.x0, p.y - c.y) - Math.hypot(q.x0 - c.x0, q.y - c.y))[0]; if (v) set("number", v.text.replace(/\s/g, ""), [c, v]); }
  for (const r of R) { const m = text(r).match(/(?:factura|invoice|ticket|inv|bill|receipt|recibo|doc(?:ument)?|n[.ºo]* ?(?:ticket|factura))\s*(?:simplificada)?\s*(?:no|num|n|nº|#)?\s*[.:#º]*\s*[:#]?\s*([A-Z]{0,4}[-/]?\d[\dA-Z/-]{3,})\b/i); if (m && !date(m[1])) { set("number", m[1], r.cells); break; } }
  const first = R.findIndex(r => date(text(r)) || r.last || nif(text(r)) || /\b(tel|cif|nif|fax|ticket|factura|invoice|receipt)\b/.test(r.t)), top = R.slice(0, Math.max(1, Math.min(first < 0 ? 6 : first + 1, 6))); let M = null;
  top.forEach((r, i) => { const t = text(r), L = (t.match(/\p{L}/gu) || []).length, s = (L / Math.max(t.replace(/\s/g, "").length, 1)) * 2 + Math.min(r.h / mh, 2.5) + (/\b(s\.? ?[la]\.?u?|sdn|bhd|ltd|gmbh|inc|enterprise|trading|restor\w*|cafe|super\w*|s\/b)(?![\w])/.test(r.t) ? 1.6 : 0) - i * .45 - (/(calle|avda|c\/|jalan|\bjln\b|street|plaza|tel|www|gracias|welcome|bienvenid|factura|invoice|receipt|ticket|copia|date|fecha|cashier|table|mesa|taman|cash sale|cash bill)/.test(r.t) ? 3 : 0) + confOf(r.cells) * 1.5; if (L > 2 && (!M || s > M.s)) M = { s, r }; });
  if (M && M.s > 2.2) { const i = R.indexOf(M.r), up = i > 0 && /^(\(|sdn|bhd|s\.?l|s\.?a\b)/i.test(text(M.r)) ? R[i - 1] : null; set("merchant", ((up ? text(up) + " " : "") + text(M.r)).replace(/\s*\((?=[^)]*\d)[^)]*\)?\s*$/, "").trim(), [...(up ? up.cells : []), ...M.r.cells]); }

  if (buyer.length && (!F.merchant || buyer.some(c => M.r.cells.includes(c)))) { const C = Q.filter(c => !buyer.includes(c)), k = C.find(c => taxNo(c.text)), G = k ? around(k, C, mh, true) : [], n = G.find(c => /\p{L}{3}/u.test(c.text) && !taxNo(c.text)); if (n && G.length > 1) { F.merchant = undefined; set("merchant", n.text, [n]); M = { s: 9, r: R.find(r => r.cells.includes(n)) }; } }

  const FIRM = /\p{L}{3}.*[\s,.]\(?(s\.?\s?l\.?(\s?[lup]\.?)?|s\.?\s?a\.?(\s?u\.?)?|s\.?\s?c\.?|s\.?\s?coop\.?|ltd\.?|limited|gmbh|inc\.?|llc|b\.?v\.?|lda\.?)\)?$/iu; if (buyer.length && !FIRM.test(F.merchant?.value || "")) { const c = Q.find(c => !buyer.includes(c) && c.text.length < 60 && FIRM.test(c.text.trim())); if (c) { F.merchant = undefined; set("merchant", c.text.trim(), [c]); M = { s: 9, r: R.find(r => r.cells.includes(c)) }; } }

  // a person has no "S.L." to be known by: the largest line above the items that is neither the customer nor the word "factura"
  if (buyer.length && !F.merchant) { const c = Q.filter(c => !buyer.includes(c) && c.h > 1.3 * mh && /\p{L}{3}.*\s\p{L}{3}/u.test(c.text) && !date(c.text) && !/\b(factura|invoice|fecha|vencimiento|total)\b/.test(bare(c.text))).sort((a, b) => b.h - a.h)[0]; if (c) { set("merchant", c.text.trim(), [c]); M = { s: 9, r: R.find(r => r.cells.includes(c)) }; } }

  // the region of the items: from the header or the first priced row down to the first total
  let headAt = R.findIndex(r => r.cells.length > 1 && !/\d/.test(r.t) && (r.t.match(W.head) || []).length > 1 && (!/summary|resumen|\bgst\b|\biva\b|\bbase\b/.test(r.t) || /desc|cant|qty|unid|item|articulo|concepto|producto|\buds?\b/.test(r.t))), sold = r => headAt >= 0 && r.cells.length > 2 && r.am.length > 1 && !W.sub.test(r.t) && !W.total.test(r.t) && !W.tax.test(r.t) && /\p{L}{3}/u.test(r.cells[0].text + r.cells[1].text), stop = r => { if (sold(r)) return false; const l = bare(words(r)) || r.t; return (W.sub.test(l) || W.total.test(l) && !/\bimporte\b.*\bprecio|precio.*importe/.test(l) || W.cash.test(l) || W.change.test(l) || W.tax.test(l) || W.card.test(l) && !W.off.test(l) || W.service.test(l) && r.last || /^\W*(items?|qty|articulos|total)\b/.test(l) || /^\W*(suma\b|(iva|base|cuota)\b.*\d\s*%)/.test(l)) && r !== R[headAt]; };
  const zero = r => r.cells.length > 1 && r.cells[r.cells.length - 1].text === "0", priced = (r, i) => r.last && (r.cells.length > 1 || RATE.test(r.t) || i > 0 && !R[i - 1].last && words(R[i - 1]).length > 3 && i - 1 > headAt && !date(text(R[i - 1])) && R.slice(i + 1, i + 6).some(q => q.last && q.cells.length > 1 && !stop(q))); let rule = null, a = R.findIndex((r, i) => i > headAt && priced(r, i) && !stop(r) && !date(text(r))), b = -1, item = [];
  if (a > 0 && (headAt < 0 || a - headAt > 3)) { const i = [a - 1, a].find(i => R[i].cells.length > 3 && !R[i].am.length && titles(R[i]).at(-1)?.key === "amount"); if (i !== undefined) { headAt = i; if (a === i) a++; } }                  // titles with no word of the list but the last: ruled() asks for the proof
  if (a >= 0) {
    const lim = R.findIndex((r, i) => i > a && stop(r)); b = lim < 0 ? R.length : lim; if (a > 0 && a - 1 > headAt && bareRow(R[a].cells) && !date(text(R[a - 1]))) a--; else if (headAt >= 0 && a - headAt < 3 && a - headAt > 1 && R.slice(headAt + 1, a).every(r => !date(text(r)) && !time(text(r)))) a = headAt + 1;
    while (b - 1 > a && !R[b - 1].last && !zero(R[b - 1]) && !(b < R.length && RATE.test(R[b - 1].t))) b--;                                // loose words after the last price are not items
    if (headAt >= 0 && a - headAt < 4) rule = ruled(R[headAt], R.slice(a, b), mh); item = rule ? rule.items : items(R.slice(a, b));
  }
  // what was handed over minus the change is what was paid: it settles rounded totals and totals whose label was not read
  { let t = T; const paid = C$ && G && C$.a[0].value > 0 ? C$.a[0].value - G.a[0].value : null, near5 = paid > 0 && (!T || Math.abs(T.a[0].value - paid) < .051 || !W.best.test(bare(words(T.r)))); if (near5 && !(T && Math.abs(T.a[0].value - paid) < .006)) t = says(paid, [C$.r, G.r]) || T;
    if (!t) { const p = [C$, find(W.card), R.some(r => r.last && r.last.value > 0 && (W.tax.test(r.t) || W.service.test(r.t))) ? null : S].filter(f => f && f.a[0].value > 0), sum = item.reduce((s, i) => s + (i.amount || 0), 0); t = p.find((f, i) => p.some((g, j) => i !== j && Math.abs(f.a[0].value - g.a[0].value) < .006) || Math.abs(f.a[0].value - sum) < .006) || null; } if (t) put("total", t); }
  const AM = "(\\d{1,3}(?:[.,]\\d{3})*[.,]\\d{2}|\\d+[.,]\\d{2})", vat = R.map(r => [r, bare(text(r)).match(new RegExp(`\\bbase\\D{0,25}?${AM}\\D{0,8}?(?:iva|igic|vat)\\D{0,4}(\\d{1,2}(?:[.,]\\d+)?)\\s*%?\\D{0,8}${AM}`))]).filter(x => x[1]);
  // what the customer keeps back for the tax office: a row of its own, or a column of the totals
  { const L = R.slice(Math.max(b, 0)).filter(r => HELD.test(r.t) && r.last); if (L.length) set("withholding", +L.reduce((s, r) => s + Math.abs(r.last.value), 0).toFixed(2), L.flatMap(r => r.cells.filter(c => HELD.test(bare(c.text)) || strong(c)).slice(-2)));
    else for (const h of R.slice(Math.max(b, 0))) { const c = !h.am.length && h.cells.length > 2 && h.cells.find(c => HELD.test(bare(c.text))); if (!c) continue; for (const r of R.filter(r => r.y > h.y && r.y - h.y < 4 * mh)) { const v = r.cells.find(k => k.x0 < c.x1 && k.x1 > c.x0 && /\d,\d{2}\s*€?$/.test(k.text)), m = v && v.text.match(/(\d[\d.]*,\d{2})\s*€?$/); if (m && money(m[1])) { set("withholding", money(m[1]).value, [v]); break; } } break; } }
  const kept = F.withholding?.value || 0;
  if (vat.length) { const sum = k => +vat.reduce((s, x) => s + money(x[1][k]).value, 0).toFixed(2), C = vat.flatMap(x => x[0].cells); set("subtotal", sum(1), C); set("tax", sum(3), C); }
  if (!vat.length) for (const h of R) {
    const to = h.cells.findIndex(c => /\d/.test(c.text)), top = to < 0 ? h.cells : h.cells.slice(0, to); if (top.length < 2) continue; const lo = top[0].x0 - 2 * mh, hi = top[top.length - 1].x1 + 2 * mh, col = re => top.find(c => re.test(bare(c.text))), B1 = col(/^(base|neto|net\b)/), X1 = col(/^(cuota|importe (de )?iva|total iva|tax amount|vat amount)/) || col(/^iva\b(?!.*%)/), T1 = col(/^total\b(?! iva)/); if (!B1 || !X1 || B1 === X1) continue;
    const G = new Map([[B1, []], [X1, []], ...(T1 ? [[T1, []]] : [])]); let y = h.y; for (const r of R.filter(r => r.y > h.y).map(r => ({ ...r, cells: r.cells.filter(c => c.x1 > lo && c.x0 < hi) })).filter(r => r.cells.length)) { if (r.y - y > 2.8 * mh || /\p{L}{4}/u.test(words(r))) break; y = r.y; for (const c of r.cells.filter(strong)) { const k = top.reduce((p, q) => Math.min(Math.abs(q.x1 - c.x1), Math.abs((q.x0 + q.x1 - c.x0 - c.x1) / 2)) < Math.min(Math.abs(p.x1 - c.x1), Math.abs((p.x0 + p.x1 - c.x0 - c.x1) / 2)) ? q : p); G.get(k)?.push(c); } }
    const add = C => +C.reduce((s, c) => s + money(c.text).value, 0).toFixed(2); if (!G.get(B1).length || G.get(B1).length !== G.get(X1).length) continue; set("subtotal", add(G.get(B1)), G.get(B1)); set("tax", add(G.get(X1)), G.get(X1)); if (T1 && !T && G.get(T1).length === 1) { F.total = undefined; set("total", add(G.get(T1)), G.get(T1)); } break;
  }
  // one line for each rate, base and tax: they are added only when the total proves it
  if (!F.subtotal && T) { const L = R.filter(r => r.last && /\d\s*%/.test(r.t) && !HELD.test(r.t)), P = L.filter(r => /^\W*base\b/.test(r.t) && r.am.length === 1), Y = L.filter(r => W.tax.test(r.t) && !P.includes(r) && !/^\W*total/.test(r.t)), add = Z => +Z.reduce((n, r) => n + r.last.value, 0).toFixed(2); if (P.length && Y.length && Math.abs(add(P) + add(Y) - kept - T.a[0].value) < .006) { set("subtotal", add(P), P.flatMap(r => r.cells)); set("tax", add(Y), Y.flatMap(r => r.cells)); } }
  if (!F.tax && S && T) { const L = R.filter(r => r.last && W.tax.test(r.t) && /\d\s*%/.test(r.t) && !W.sub.test(r.t) && !/^\W*total/.test(r.t)), s = L.reduce((n, r) => n + r.last.value, 0); if (L.length > 1 && Math.abs(S.a[0].value + s - kept - T.a[0].value) < .006) set("tax", +s.toFixed(2), L.flatMap(r => r.cells)); }
  put("subtotal", S && S.a[0].value ? S : null); put("tax", X && F.total && X.a[0].value < F.total.value ? X : null); put("cash", C$); put("change", G);
  if (F.subtotal && b >= 0) { const r = R.slice(b).find(r => r.last && /^\W*(descuento|dto|dcto)\b/.test(r.t) && !W.sub.test(r.t)), s = r && r.y < Math.max(...R.filter(q => W.sub.test(q.t)).map(q => q.y)) && R.slice(b).find(q => q.y < r.y && q.last && Math.abs(q.last.value - Math.abs(r.last.value) - F.subtotal.value) < .006); if (s) set("discount", Math.abs(r.last.value), r.cells); }          // a discount on the whole invoice, proved by the sum above it
  const pay = R.find(r => W.card.test(r.t)); if (pay) set("payment", "card", pay.cells); else if (C$) set("payment", "cash", C$.r.cells);
  const way = R.find(r => /(forma|medio|metodo) de pago|payment (method|terms)|paid by/.test(r.t)), how = way && [["cash", W.cash], ["transfer", /transf|\biban\b/], ["card", W.card], ["direct_debit", /domicilia|recibo banc|direct debit/]].find(([, re]) => re.test(way.t.replace(/.*?(pago|method|terms|paid by)/, ""))); if (how) { delete F.payment; set("payment", how[0], way.cells); }
  const all = R.map(r => text(r)).join(" "); const cur = /€|\bEUR\b/i.test(all) || F.tax_id && nif(F.tax_id.value) || /\bIVA\b/.test(all) ? "EUR" : /\bRM\b|\bSDN\b|\bBHD\b/i.test(all) ? "MYR" : /\bRp\b|\bPPN\b|\bPB ?1\b|tunai|kembali/i.test(all) ? "IDR" : /£/.test(all) ? "GBP" : /\$/.test(all) ? "USD" : null;

  // does the arithmetic of the receipt hold? It is the cheapest proof that the amounts were read well
  const checks = [], v = k => F[k]?.value, eq = (p, q) => Math.abs(p - q) < .006;
  if (item.length && F.total && item.every(i => i.amount !== null || !i.shown)) { const s = +item.reduce((t, i) => t + (i.amount || 0), 0).toFixed(2), x = R.slice(b).filter(r => r.last && (W.sub.test(r.t) || W.total.test(r.t))).map(r => r.last.value), hit = [v("total"), v("subtotal"), ...x].find(n => n !== undefined && eq(n, s)); checks.push({ check: "items_add_up", ok: hit !== undefined, found: s, expected: hit ?? v("total") }); }
  if (F.cash && F.change && F.total && v("cash") > 0) checks.push({ check: "cash_minus_change", ok: eq(v("cash") - v("change"), v("total")), found: +(v("cash") - v("change")).toFixed(2), expected: v("total") });

  if (rule) { const k = lineCheck(item); if (k) checks.push(k); }
  if ((vat.length || rule) && F.subtotal && F.tax && F.total) { const s = +(v("subtotal") + v("tax") - kept).toFixed(2); checks.push({ check: "base_plus_tax", ok: eq(s, v("total")), found: s, expected: v("total") }); }

  // blocks, in reading order
  const lines = r => [...new Set(r.cells.map(c => c.i))], B = [], used = new Set(), add = (type, rows, more = {}) => { rows.forEach(r => used.add(r)); const C = rows.flatMap(r => r.cells); B.push({ type, ...more, lines: [...new Set(C.map(c => c.i))], confidence: +confOf(C).toFixed(3), at: boxOf(C), y: rows[0].y }); };
  // rows of three columns or more under a row of titles that are not those of a receipt: a table, not a list of items
  if (item.length > 1 && a > 0 && !(headAt >= 0 && a - headAt < 4)) { const P = R[a - 1], Z = R.slice(a, b), g = !P.am.length && P.cells.length > 2 && P.cells.length === med(Z.map(r => r.cells.length)) && columns([P, ...Z]); if (g) { add("table", [P, ...Z], { rows: g, header: true, from: Z.map(lines) }); item = []; const k = checks.findIndex(c => c.check === "items_add_up"); if (k >= 0) checks.splice(k, 1); } }
  if (item.length > 0 && a >= 0) {
    const Z = R.slice(a, b), H = headAt >= 0 && a - headAt < 4 ? R[headAt] : null, wide = Z.filter(r => r.cells.length > 2).length, grid = !rule && H && H.cells.length > 2 && wide > .7 * Z.length ? columns([H, ...Z]) : null;
    if (rule) add("table", [H, ...Z], { role: "items", rows: [rule.heads, ...rule.rows], header: true, from: rule.from.map(r => [...new Set(r.flatMap(lines))]) });
    else if (grid) add("table", [H, ...Z], { role: "items", rows: grid, header: true, from: Z.map(lines) });
    else {
      const use = { qty: item.some(i => i.qty !== null), unit: item.some(i => i.unit !== null), tag: item.some(i => i.tag) }, f = (n, i) => n === null || n === undefined ? "" : String(n), sep = Z.map(text).join(" ").match(/\d,\d\d(?!\d)/) ? "," : ".", num = (n, two) => n === null ? "" : (two ? n.toFixed(2) : f(n)).replace(".", sep);
      const cents = item.some(i => i.unit !== null && i.unit % 1), rows = item.map(i => [...(use.qty ? [num(i.qty) + (i.measure ? " " + i.measure : "")] : []), i.name + (i.note && !(i.qty !== null && i.unit !== null) ? ` (${i.note})` : ""), ...(use.unit ? [num(i.unit, cents)] : []), i.shown || "", ...(use.tag ? [i.tag || ""] : [])]);
      add("table", H ? [H, ...Z] : Z, { role: "items", rows, from: item.map(i => [...new Set(i.rows.flatMap(lines))]), keys: [...(use.qty ? ["qty"] : []), "name", ...(use.unit ? ["unit"] : []), "amount", ...(use.tag ? ["tag"] : [])] });
    }
  }
  // other tables: rows next to each other whose cells line up in three columns or more
  for (let i = 0; i < R.length; i++) {
    if (used.has(R[i]) || R[i].cells.length < 2) continue; let j = i; while (j < R.length && !used.has(R[j]) && R[j].cells.length > 1 && R[j].y - R[Math.max(i, j - 1)].y < 3.2 * mh) j++;
    for (let e = j; e - i > 1; e--) { const Q = R.slice(i, e); if (Q.filter(r => r.cells.length > 2).length < e - i - (e - i > 2 ? 1 : 0)) continue; const g = columns(Q); if (g && g[0].length > 2 && g[0].length < 9 && g.flat().filter(Boolean).length > .6 * g.flat().length && Q.slice(1).some(r => r.am.length)) { add("table", Q, { rows: g, header: !Q[0].am.length, from: (Q[0].am.length ? Q : Q.slice(1)).map(lines) }); i = e - 1; break; } }
  }
  if (buyer.length) {
    const P = R.filter(r => !used.has(r) && r.cells.some(c => buyer.includes(c))), of = P.map(r => ({ ...r, cells: r.cells.filter(c => buyer.includes(c)) })); if (of.length) add("text", of, { role: "customer", text: of.map(text).join("\n") });
    for (const r of P) { r.cells = r.cells.filter(c => !buyer.includes(c)); if (!r.cells.length) used.add(r); else { r.t = bare(text(r)); r.am = r.cells.map(strong).filter(Boolean); r.last = r.am.length ? r.am[r.am.length - 1] : null; } }
  }
  const label = r => r.cells.length > 1 && money(r.cells[r.cells.length - 1].text) && words(r) || r.cells.length === 1 && r.last;
  for (let i = 0; i < R.length; i++) {
    const r = R[i]; if (used.has(r)) continue;
    if (label(r) && r.cells.length > 1) { let j = i; const P = []; while (j < R.length && !used.has(R[j]) && label(R[j])) P.push(R[j++]); add("pairs", P, { rows: P.map(q => { const c = q.cells; if (c.length === 1) return ["", c[0].text]; return [c.slice(0, -1).map(x => x.text).join(" ").replace(/[\s:]+$/, ""), c[c.length - 1].text.replace(/^:\s*/, "")]; }) }); i = j - 1; continue; }
    if (M && r === M.r && F.merchant) { add("title", [r], { text: text(r) }); continue; }
    if (r.h > 1.55 * mh && words(r).length > 2 && R.length > 4) { add("heading", [r], { text: text(r) }); continue; }
    let j = i + 1; const P = [r]; while (j < R.length && !used.has(R[j]) && !(label(R[j]) && R[j].cells.length > 1) && !(M && R[j] === M.r) && R[j].h <= 1.55 * mh && R[j].y - R[j - 1].y < 2.3 * mh) P.push(R[j++]);
    // two texts side by side are read one after the other, not line by line
    let cut = null; if (P.length > 1) { const two = P.filter(q => q.cells.length > 1); if (two.length > 1) { const lo = Math.max(...two.map(q => q.cells[0].x1)), hi = Math.min(...two.map(q => q.cells[1].x0)); if (hi - lo > 1.5 * mh && P.every(q => q.cells.every(c => c.x1 <= lo + 1 || c.x0 >= hi - 1))) cut = (lo + hi) / 2; } }
    if (cut) { P.forEach(q => used.add(q)); for (const side of [c => c.x1 < cut, c => c.x0 > cut]) { const Q = P.map(q => ({ ...q, cells: q.cells.filter(side) })).filter(q => q.cells.length); if (Q.length) add("text", Q, { text: Q.map(text).join("\n") }); } }
    else add("text", P, { text: P.map(q => q.cells.map(c => c.text).join("  ")).join("\n") }); i = j - 1;
  }
  B.sort((p, q) => p.y - q.y); B.forEach((q, i) => { q.id = i + 1; delete q.y; });
  const I = item.filter(i => !i.bare || i.amount !== null).map(i => ({ name: i.bare ? "" : i.name, quantity: i.qty, ...(i.measure ? { measure: i.measure } : {}), unit_price: i.unit, ...(i.ref ? { ref: i.ref } : {}), ...(i.off ? { discount_rate: i.off } : {}), ...(i.base ?? null) !== null ? { base: i.base } : {}, ...(i.tax ?? null) !== null ? { tax_rate: i.tax } : {}, amount: i.amount, ...(i.discount ? { discount: true } : {}), lines: [...new Set(i.rows.flatMap(r => r.cells.map(c => c.i)))] }));
  return { width: w, height: h, tilt: +tilt.toFixed(2), matrix, cells: cells.map(c => ({ ...c, y: +c.y.toFixed(1) })), blocks: B, fields: F, currency: cur, items: I, checks };
}

/** The pictures found on the page go into the document, in reading order: { x0, y0, x1, y1, kind, data } in pixels of the photo */
export function place(d, pics, page = 1) {
  const [a, b, c, e, f, g] = d.matrix; pics.forEach((p, n) => { const Q = [[p.x0, p.y0], [p.x1, p.y0], [p.x1, p.y1], [p.x0, p.y1]].map(([x, y]) => [a * x + c * y + f, b * x + e * y + g]), X = Q.map(q => q[0]), Y = Q.map(q => q[1]); d.blocks.push({ type: "picture", kind: p.kind, data: p.data, file: `images/p${page}-${n + 1}.png`, lines: [], confidence: 1, at: [Math.max(0, Math.min(...X)), Math.max(0, Math.min(...Y)), Math.min(d.width, Math.max(...X)), Math.min(d.height, Math.max(...Y))] }); });
  // letters read inside a picture: one or two loose ones are part of the drawing, not text; the rest stays in the text but is not drawn over it
  for (const c of d.cells) { const x = (c.x0 + c.x1) / 2; if (!d.blocks.some(b => b.type === "picture" && x > b.at[0] && x < b.at[2] && c.y > b.at[1] - c.h * .3 && c.y < b.at[3] + c.h * .3)) continue; c.within = true; if (!c.out && c.text.length < 3) { c.out = true; const b = d.blocks.find(b => b.lines.length === 1 && b.lines[0] === c.i); if (b) d.blocks.splice(d.blocks.indexOf(b), 1); else c.out = false; } }
  d.blocks.sort((p, q) => p.at[1] - q.at[1]).forEach((q, i) => { q.id = i + 1; });
  // Spanish invoices since VeriFactu carry a QR with the tax number, the date and the total: a second reading of the same facts
  for (const p of pics) { const m = /[?&]nif=([^&]+)/i.exec(p.data || "") && new URLSearchParams(p.data.split("?")[1]), v = m && +m.get("importe"); if (m && v) { d.checks.push({ check: "qr_total", ok: !!d.fields.total && Math.abs(d.fields.total.value - v) < .006, found: d.fields.total?.value ?? null, expected: v }); } }
  return d;
}

// ---------------------------------------------------------------- pictures: ink on the paper that is not text
/** Logos, codes, stamps and drawings: [{ x0, y0, x1, y1 }] in the pixels of the grey picture. said: the lines read, with their boxes */
export function pictures(g, said) {
  const tall = l => Math.hypot(l.box[3][0] - l.box[0][0], l.box[3][1] - l.box[0][1]), typ = med(said.map(tall)), T = said.map(l => l.box), loose = said.filter(l => l.text.length < 3 && tall(l) > 1.5 * typ).map(l => ({ x0: Math.min(...l.box.map(p => p[0])), y0: Math.min(...l.box.map(p => p[1])), x1: Math.max(...l.box.map(p => p[0])), y1: Math.max(...l.box.map(p => p[1])) }));          // a big loose letter is part of the drawing it touches
  if (T.length < 2) return []; const z = Math.max(1, Math.max(g.w, g.h) / 560), w = Math.floor(g.w / z), h = Math.floor(g.h / z), lo = new Uint8Array(w * h).fill(255), av = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0, n = 0, m = 255; for (let Y = Math.floor(y * z); Y < Math.min(g.h, (y + 1) * z); Y++) for (let X = Math.floor(x * z); X < Math.min(g.w, (x + 1) * z); X++) { const v = g.d[Y * g.w + X]; s += v; n++; if (v < m) m = v; } av[y * w + x] = s / n; lo[y * w + x] = m; }
  const Q = T.map(q => q.map(p => [p[0] / z, p[1] / z])), mh = med(Q.map(q => Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]))), inside = new Uint8Array(w * h);
  for (const q of Q) { const cx = q.reduce((s, p) => s + p[0], 0) / 4, cy = q.reduce((s, p) => s + p[1], 0) / 4, ux = q[1][0] - q[0][0], uy = q[1][1] - q[0][1], a = Math.hypot(ux, uy) || 1, b = Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]), c = ux / a, s = uy / a, X = a / 2 + mh * .35, Y = b / 2 * 1.25 + 1, r = Math.ceil(Math.hypot(X, Y)); for (let y = Math.max(0, Math.floor(cy - r)); y < Math.min(h, cy + r); y++) for (let x = Math.max(0, Math.floor(cx - r)); x < Math.min(w, cx + r); x++) { const dx = x - cx, dy = y - cy; if (Math.abs(dx * c + dy * s) < X && Math.abs(dy * c - dx * s) < Y) inside[y * w + x] = 1; } }
  // how light the paper is around each spot: the 85th percentile of a window
  const st = 12, gw = Math.ceil(w / st), gh = Math.ceil(h / st), L = new Float32Array(gw * gh); for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) { const s = []; for (let y = Math.max(0, j * st - 18); y < Math.min(h, j * st + 30); y += 2) for (let x = Math.max(0, i * st - 18); x < Math.min(w, i * st + 30); x += 2) s.push(av[y * w + x]); s.sort((a, b) => a - b); L[j * gw + i] = s[Math.floor(s.length * .85)]; }
  const near = []; for (let p = 0; p < w * h; p += 3) if (inside[p]) near.push(L[Math.floor((p / w | 0) / st) * gw + Math.floor(p % w / st)]); const paper = med(near), lit = (x, y) => L[Math.min(gh - 1, y / st | 0) * gw + Math.min(gw - 1, x / st | 0)];
  const ink = new Uint8Array(w * h); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const p = y * w + x, l = lit(x, y); ink[p] = !inside[p] && l > .62 * paper && (av[p] < l * .74 || lo[p] < l * .5) ? 1 : 0; }
  // join what is close, then take each piece
  const r = Math.max(1, Math.round(mh * .45)), sum = new Int32Array((w + 1) * (h + 1)); for (let y = 0; y < h; y++) for (let x = 0, s = 0; x < w; x++) { s += ink[y * w + x]; sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + s; }
  const has = (x0, y0, x1, y1) => { x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(w, x1); y1 = Math.min(h, y1); return x1 <= x0 || y1 <= y0 ? 0 : sum[y1 * (w + 1) + x1] - sum[y0 * (w + 1) + x1] - sum[y1 * (w + 1) + x0] + sum[y0 * (w + 1) + x0]; };
  const fat = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) fat[y * w + x] = has(x - r, y - r, x + r + 1, y + r + 1) > 0 ? 1 : 0;
  const seen = new Uint8Array(w * h), out = [], tx0 = Math.min(...Q.flat().map(p => p[0])), tx1 = Math.max(...Q.flat().map(p => p[0])), ty0 = Math.min(...Q.flat().map(p => p[1])), ty1 = Math.max(...Q.flat().map(p => p[1])), tw = tx1 - tx0;
  for (let p = 0; p < w * h; p++) {
    if (!fat[p] || seen[p]) continue; const S = [p]; seen[p] = 1; let x0 = w, x1 = 0, y0 = h, y1 = 0, n = 0; while (S.length) { const q = S.pop(), x = q % w, y = q / w | 0; if (ink[q]) { n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } for (const [k, ok] of [[q - 1, x > 0], [q + 1, x < w - 1], [q - w, y > 0], [q + w, y < h - 1]]) if (ok && fat[k] && !seen[k]) { seen[k] = 1; S.push(k); } }
    const W = x1 - x0 + 1, H = y1 - y0 + 1, d = n / (W * H); if (W < 1.7 * mh || H < 1.7 * mh || W / H > 9 || H / W > 3 || d < .06 || W * H > .45 * w * h) continue;
    if (x0 < tx0 - .3 * tw || x1 > tx1 + .3 * tw || y0 < ty0 - .6 * tw || y1 > ty1 + .7 * tw) continue;
    // it has to stand on paper on all four sides, not at the edge of the table
    const e = Math.max(2, Math.round(mh * .4)); let ok = 0, all = 0, side = 1; const ring = [[], [], [], []]; for (let x = x0; x <= x1; x++) { ring[0].push([x, y0 - e]); ring[1].push([x, y1 + e]); } for (let y = y0; y <= y1; y++) { ring[2].push([x0 - e, y]); ring[3].push([x1 + e, y]); }
    for (const s of ring) { let k = 0; for (const [x, y] of s) if (x >= 0 && y >= 0 && x < w && y < h && (inside[y * w + x] || av[y * w + x] > .74 * paper)) k++; ok += k; all += s.length; side = Math.min(side, k / s.length); } if (ok / all < .85 || side < .6) continue;
    let t = 0; for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) t += inside[y * w + x]; if (t > .55 * W * H) continue;
    out.push({ x0: Math.max(0, (x0 - 2) * z), y0: Math.max(0, (y0 - 2) * z), x1: Math.min(g.w, (x1 + 3) * z), y1: Math.min(g.h, (y1 + 3) * z), ink: d });
  }
  for (const o of out) for (const l of loose) if (l.x0 < o.x1 && o.x0 < l.x1 && l.y0 < o.y1 && o.y0 < l.y1) { o.x0 = Math.min(o.x0, l.x0); o.y0 = Math.min(o.y0, l.y0); o.x1 = Math.max(o.x1, l.x1); o.y1 = Math.max(o.y1, l.y1); }
  // pieces that touch are one picture
  for (let go = true; go;) { go = false; for (let i = 0; i < out.length && !go; i++) for (let j = i + 1; j < out.length; j++) { const a = out[i], b = out[j], m = mh * z * .6; if (a.x0 - m < b.x1 && b.x0 - m < a.x1 && a.y0 - m < b.y1 && b.y0 - m < a.y1) { out[i] = { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1), ink: Math.max(a.ink, b.ink) }; out.splice(j, 1); go = true; break; } } }
  return out.sort((a, b) => a.y0 - b.y0).slice(0, 12);
}

// ---------------------------------------------------------------- what leaves the page
const HEADS = { en: { qty: "Qty", name: "Item", unit: "Unit price", amount: "Amount", tag: "Code" }, es: { qty: "Cant.", name: "Artículo", unit: "Precio", amount: "Importe", tag: "Clave" } };
/** A table as rows of cells, its header first */
export const grid = (b, lang = "en") => b.keys ? [b.keys.map(k => HEADS[lang][k]), ...b.rows] : b.header ? b.rows : [b.rows[0].map((_, i) => (lang === "es" ? "Columna " : "Column ") + (i + 1)), ...b.rows];
const cell = s => String(s).replace(/([|<])/g, "\\$1").replace(/\s*\n\s*/g, " "), yaml = s => JSON.stringify(String(s)), safe = s => s.replace(/^(\s*)([#>]|[-+*](?=\s)|\d+[.)](?=\s))/gm, "$1\\$2").replace(/([*_`<\[])/g, "\\$1");
export const table = (G, right = []) => [`| ${G[0].map(cell).join(" | ")} |`, `|${G[0].map((_, i) => right.includes(i) ? "---:" : "---").join("|")}|`, ...G.slice(1).map(r => `| ${r.map(cell).join(" | ")} |`)].join("\n");
const rights = G => G[0].map((_, i) => i).filter(i => { const c = G.slice(1).map(r => r[i]).filter(Boolean); return c.length && c.filter(t => money(t)).length > .6 * c.length; });

/** Everything known about the document from its pages: the first page that has a field wins, the last one for totals */
export function gather(docs) { const f = {}; docs.forEach((d, p) => { for (const [k, v] of Object.entries(d.fields)) if (!f[k] || ["total", "subtotal", "tax"].includes(k)) f[k] = { ...v, page: p + 1 }; }); return { fields: f, currency: docs.map(d => d.currency).find(Boolean) || null, items: docs.flatMap((d, p) => d.items.map(i => ({ ...i, page: p + 1 }))), checks: docs.flatMap(d => d.checks) }; }

/** Markdown an assistant can use: the known fields on top, tables as tables, pictures named, doubtful lines listed */
export function markdown(docs, name, lang = "en") {
  const g = gather(docs), by = docs.map(d => d.source === "pdf_text" ? "text of the PDF" : "many-ocr-19"), o = ["---", `source: ${yaml(name)}`, `pages: ${docs.length}`]; for (const k of ["merchant", "tax_id", "customer", "customer_tax_id", "number", "date", "time", "subtotal", "tax", "total", "payment"]) if (g.fields[k]) o.push(`${k}: ${typeof g.fields[k].value === "number" ? g.fields[k].value : yaml(g.fields[k].value)}`);
  if (g.currency) o.push(`currency: ${g.currency}`); const bad = g.checks.filter(c => !c.ok), ok = g.checks.filter(c => c.ok); if (ok.length) o.push(`checks_passed: [${ok.map(c => c.check).join(", ")}]`); if (bad.length) o.push(`checks_failed: [${bad.map(c => c.check).join(", ")}]`);
  const low = docs.flatMap(d => d.cells.filter(c => !c.out && c.conf < .9).map(c => c.text)); if (low.length) o.push("unsure:", ...low.map(t => `  - ${yaml(t)}`)); o.push(new Set(by).size < 2 ? `read_by: ${by[0] || "many-ocr-19"}` : `read_by: [${by.map((b, i) => `"page ${i + 1}: ${b}"`).join(", ")}]`, "---");
  docs.forEach((d, p) => {
    if (docs.length > 1) o.push("", `<!-- page ${p + 1} -->`);
    for (const b of d.blocks) { o.push(""); if (b.type === "title") o.push(`# ${safe(b.text)}`); else if (b.type === "heading") o.push(`## ${safe(b.text)}`); else if (b.type === "table") { const G = grid(b, lang); o.push(table(G, rights(G))); } else if (b.type === "pairs") o.push(...b.rows.map(([k, v]) => k ? `- ${safe(k)}: **${safe(v)}**` : `- **${safe(v)}**`)); else if (b.type === "picture") o.push(b.data ? `![${b.kind}](${b.file})\n\n${b.kind === "qr" ? "QR" : "Code"}: \`${b.data}\`` : `![${b.kind}](${b.file})`); else o.push(safe(b.text).replace(/\n/g, "  \n")); }
  });
  return o.join("\n") + "\n";
}

/** The same as data: every value with the page, the box and the certainty it was read with */
export function data(docs, name, pages) {
  const g = gather(docs), r1 = v => +v.toFixed(1), box = (p, L) => { const c = docs[p - 1].cells.filter(c => L.includes(c.i)); return c.length ? boxOf(c).map(r1) : null; }, f = {}; for (const [k, v] of Object.entries(g.fields)) f[k] = { value: v.value, text: v.text, page: v.page, box: box(v.page, v.lines), confidence: v.confidence };
  return { source: name, read_by: [...new Set(docs.map(d => d.source === "pdf_text" ? "pdf_text" : "many-ocr-19"))].join(", "), fields: f, currency: g.currency, items: g.items.map(({ lines, ...i }) => ({ ...i, box: box(i.page, lines) })), checks: g.checks,
    pages: docs.map((d, p) => ({ page: p + 1, read_by: d.source === "pdf_text" ? "pdf_text" : "many-ocr-19", width: Math.round(d.width), height: Math.round(d.height), turned: pages[p].turned, levelled: d.tilt, blocks: d.blocks.map(({ id, type, role, kind, text, rows, keys, header, file, data, at, confidence }) => ({ id, type, role, kind, text, rows: rows && type === "table" ? grid({ rows, keys, header }) : rows, file, data, box: at.map(r1), confidence })), unread: d.cells.filter(c => c.out).map(c => ({ text: c.text, confidence: +c.conf.toFixed(3) })) })) };
}
export const csv = G => "\ufeff" + G.map(r => r.map(c => { c = String(c ?? ""); if (/^[=+@]|^-(?!\d)/.test(c)) c = "'" + c; return /[",;\n]/.test(c) ? `"${c.replace(/"/g, '""')}"` : c; }).join(",")).join("\r\n");
