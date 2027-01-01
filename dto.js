// From the pages of a document to one invoice: a plain object with a fixed shape, and where on the page each value was read.
// No network and no guessing: what was not read stays null. What the person corrects is kept apart from what was read.
import { twin, place, date, money } from "./twin.js";

/**
 * @typedef {Object} InvoiceDTO  what the portal exports, one per document
 * @property {"many-ocr.invoice/1"} schema
 * @property {{file: string, archive: ?string, pages: number, sha256: string, read_by: string[]}} source  read_by: for each page, "pdf_text" or "many-ocr"
 * @property {"invoice"|"receipt"} type
 * @property {{name: ?string, tax_id: ?string}} issuer
 * @property {{name: ?string, tax_id: ?string}} customer
 * @property {?string} number
 * @property {?string} issue_date  2026-12-31
 * @property {?string} due_date    2026-12-31
 * @property {?string} currency    EUR
 * @property {?number} subtotal    before tax
 * @property {?number} tax
 * @property {?number} withholding  what the customer keeps back (IRPF); the total is base + tax - withholding
 * @property {?number} total
 * @property {?string} payment_method  card, cash, transfer, direct_debit
 * @property {{description: string, quantity: ?number, unit_price: ?number, tax_rate: ?number, amount: ?number, page: number}[]} lines
 * @property {{check: string, ok: boolean, found: ?number, expected: ?number}[]} checks
 * @property {{status: "ready"|"review"|"reviewed", reasons: string[], corrected: string[]}} review
 * @property {Object<string, {page: number, bbox: number[], text: string, confidence: number}>} evidence  bbox: x, y, width, height, from 0 to 1
 */
export const SCHEMA = "many-ocr.invoice/1", LOW = .9;
export const FIELDS = ["issuer", "issuer_tax_id", "customer", "customer_tax_id", "number", "issue_date", "due_date", "subtotal", "tax", "withholding", "total", "payment_method"];
const FROM = { issuer: "merchant", issuer_tax_id: "tax_id", customer: "customer", customer_tax_id: "customer_tax_id", number: "number", issue_date: "date", subtotal: "subtotal", tax: "tax", withholding: "withholding", discount: "discount", total: "total", payment_method: "payment" };
export const NUMBERS = new Set(["subtotal", "tax", "withholding", "discount", "total"]), DATES = new Set(["issue_date", "due_date"]);
const bare = s => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase(), near = (a, b) => Math.abs(a - b) < .006, r2 = v => Math.round(v * 100) / 100, DUE = /\b(vencimiento|vence|vto|due date|due on|payment due|pagar antes)\b/;

/** The corners of some lines on the photo as it was given, from 0 to 1 */
function quad(d, page, C) {
  const [a, b, c, e, f, g] = d.matrix, k = a * e - b * c, x0 = Math.min(...C.map(q => q.x0)), x1 = Math.max(...C.map(q => q.x1)), y0 = Math.min(...C.map(q => q.y - q.h / 2)), y1 = Math.max(...C.map(q => q.y + q.h / 2));
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => [(e * (x - f) - c * (y - g)) / k / page.width, (a * (y - g) - b * (x - f)) / k / page.height].map(v => +Math.max(0, Math.min(1, v)).toFixed(4)));
}
/** Of the lines of a field, the one that holds the value: the box points at the figure, not at the whole row */
function exact(key, f, C) {
  const v = f.value, hit = C.filter(c => NUMBERS.has(key) ? (c.text.match(/\d[\d.,]*\d/g) || []).some(t => { const m = money(t); return m && near(Math.abs(m.value), Math.abs(v)); }) : DATES.has(key) ? date(c.text) === v : bare(c.text).replace(/[\s.-]/g, "").includes(bare(String(v)).replace(/[\s.-]/g, "")));
  return hit.length ? [hit[hit.length - 1]] : C;
}
/** When it has to be paid: the date beside or right under the word that says so */
function due(d) {
  const C = d.cells.filter(c => !c.out); for (const c of C) {
    const t = bare(c.text), m = t.match(DUE); if (!m) continue; const own = date(c.text.slice(m.index)); if (own) return { value: own, text: c.text, lines: [c.i], confidence: c.conf };
    const side = C.filter(q => q !== c && date(q.text) && (Math.abs(q.y - c.y) < .6 * c.h && q.x0 > c.x0 || q.y > c.y && q.y - c.y < 2.6 * c.h && q.x0 < c.x1 && q.x1 > c.x0)).sort((p, q) => Math.hypot(p.x0 - c.x0, p.y - c.y) - Math.hypot(q.x0 - c.x0, q.y - c.y))[0];
    if (side) return { value: date(side.text), text: `${c.text} ${side.text}`, lines: [c.i, side.i], confidence: side.conf };
  }
  return null;
}

/** pages: [{ page, pics }] as worker.js gives them -> { type, currency, fields, lines, said, pages, numbers } */
export function build(pages) {
  const D = pages.map((p, n) => place(twin(p.page), p.pics.map(q => ({ ...q })), n + 1)), F = {}, lines = [], said = []; let words = "";
  D.forEach((d, n) => {
    const page = pages[n].page, of = L => d.cells.filter(c => L.includes(c.i)), put = (key, f) => {
      const C = of(f.lines); if (!C.length || F[key] && !NUMBERS.has(key)) return; const E = exact(key, f, C), q = quad(d, page, E), X = q.map(p => p[0]), Y = q.map(p => p[1]), conf = Math.min(...E.map(c => c.conf));
      F[key] = { value: f.value, page: n + 1, quad: q, bbox: [Math.min(...X), Math.min(...Y), Math.max(...X) - Math.min(...X), Math.max(...Y) - Math.min(...Y)].map(v => +v.toFixed(4)), text: E.map(c => c.text).join(" "), confidence: +conf.toFixed(3) };
    };
    words += " " + bare(page.text); for (const [key, k] of Object.entries(FROM)) if (d.fields[k]) put(key, d.fields[k]); const v = due(d); if (v) put("due_date", v);
    for (const i of d.items) if (i.amount !== null || i.name) { const C = of(i.lines); lines.push({ description: i.name, quantity: i.quantity, unit_price: i.unit_price, tax_rate: i.tax_rate ?? null, amount: i.amount, net: i.base ?? i.amount, off: i.discount_rate || 0, page: n + 1, quad: C.length ? quad(d, page, C) : null, confidence: C.length ? +Math.min(...C.map(c => c.conf)).toFixed(3) : 1 }); }
    for (const c of d.checks) if (c.check === "lines_add_up" || c.check === "qr_total") said.push(c);
  });
  // a loose digit is the easiest thing to miss: amount by price gives it back, and it is marked as worked out
  for (const l of lines) { const p = l.unit_price * (1 - l.off / 100), n = Math.round(l.net / p); if (l.quantity === null && p > .02 && l.net > 0 && n >= 1 && n < 1000 && Math.abs(n * p - l.net) < (l.off ? .00501 : 1e-4)) { l.quantity = n; l.inferred = ["quantity"]; } delete l.net; delete l.off; }
  const numbers = [...new Set(D.map(d => d.fields.number?.value).filter(Boolean))], currency = D.map(d => d.currency).find(Boolean) || null;
  return { type: /\b(factura|invoice)\b/.test(words) && !/factura simplificada/.test(words) ? "invoice" : "receipt", currency, fields: F, lines, said, numbers, text: words.trim().length > 0 };
}

/** The value of a field: what the person wrote, or else what was read */
export const value = (doc, k) => doc.edits && k in doc.edits ? doc.edits[k] : doc.fields?.[k]?.value ?? null;

/** Do the figures agree? Counted again on every correction */
export function checks(doc) {
  const o = [], s = value(doc, "subtotal"), t = value(doc, "tax"), T = value(doc, "total"), W = value(doc, "withholding") || 0, off = value(doc, "discount") || 0, L = doc.lines || [];
  if (s !== null && t !== null && T !== null) o.push({ check: "base_plus_tax", ok: near(s + t - W, T), found: r2(s + t - W), expected: T });
  if (L.length && (T !== null || s !== null) && L.every(l => l.amount !== null)) { const n = r2(L.reduce((a, l) => a + l.amount, 0) - off), with_ = T === null ? null : r2(T + W), hit = near(s ?? NaN, n) ? s : with_ !== null && Math.abs(with_ - n) < .006 + (L.some(l => l.tax_rate) ? .005 * L.length : 0) ? with_ : undefined; o.push({ check: "lines_sum", ok: hit !== undefined, found: n, expected: hit ?? s ?? T }); }
  for (const c of doc.said || []) o.push(c.check === "qr_total" ? { ...c, found: T, ok: T !== null && near(T, c.expected) } : c);
  return o;
}
const same = s => bare(String(s)).replace(/[^a-z0-9]/g, "");
/** One key for the same invoice sent twice: who, number and total */
export const twinKey = doc => { const n = value(doc, "number"), w = value(doc, "issuer_tax_id") || value(doc, "issuer"), t = value(doc, "total"); return n && w && t !== null ? `${same(w)}|${same(n)}|${t}` : null; };

/** Why somebody should look at it: [[reason, field or check]] */
export function reasons(doc, twice) {
  const o = []; if (doc.state !== "done") return o; if (!doc.text) return [["empty"]];
  for (const k of ["issuer", "issue_date", "total", ...(doc.type === "invoice" ? ["number", "issuer_tax_id", "customer"] : [])]) if (value(doc, k) === null) o.push(["missing", k]);
  for (const k of FIELDS) if (doc.fields[k] && !(k in doc.edits) && doc.fields[k].confidence < LOW) o.push(["unsure", k]);
  for (const c of checks(doc)) if (!c.ok) o.push(["check", c.check]); if (twice) o.push(["twice"]); if (doc.numbers?.length > 1) o.push(["several"]); return o;
}
export const status = (doc, twice) => doc.state !== "done" ? doc.state : doc.reviewed ? "reviewed" : reasons(doc, twice).length ? "review" : "ready";

/** @returns {InvoiceDTO} */
export function dto(doc, twice) {
  const v = k => value(doc, k), E = {}; for (const k of FIELDS) { const f = doc.fields[k]; if (f) E[k] = { page: f.page, bbox: f.bbox, text: f.text, confidence: f.confidence }; }
  return { schema: SCHEMA, source: { file: doc.path, archive: doc.archive, pages: doc.pages.length, sha256: doc.sha, read_by: doc.by || doc.pages.map(() => "many-ocr") }, type: doc.type, issuer: { name: v("issuer"), tax_id: v("issuer_tax_id") }, customer: { name: v("customer"), tax_id: v("customer_tax_id") }, number: v("number"), issue_date: v("issue_date"), due_date: v("due_date"), currency: doc.currency,
    subtotal: v("subtotal"), tax: v("tax"), withholding: v("withholding"), total: v("total"), payment_method: v("payment_method"), lines: doc.lines.map(({ quad, confidence, ...l }) => l), checks: checks(doc), review: { status: status(doc, twice), reasons: reasons(doc, twice).map(r => r.join(":")), corrected: Object.keys(doc.edits) }, evidence: E };
}
