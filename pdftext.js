// The text a PDF already carries, as lines with their boxes, the same shape the reader gives. When it cannot be trusted it says why, and the page is read.
// It is not trusted when the page is a picture with somebody else's reading hidden behind it, when its letters have no known meaning, or when a form was filled in.
import { rows } from "./engine.js";

const mul = (a, b) => [a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3], a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5]];

/** How much of the page is covered by pictures, and how much of the text is drawn without ink */
function drawn(L, O, view, W, H) {
  const N = 64, on = new Uint8Array(N * N), S = []; let M = view, mode = 0, ink = 0, blind = 0;
  const box = m => { const X = [m[4], m[4] + m[0], m[4] + m[2], m[4] + m[0] + m[2]].map(v => v / W * N), Y = [m[5], m[5] + m[1], m[5] + m[3], m[5] + m[1] + m[3]].map(v => v / H * N); for (let y = Math.max(0, Math.round(Math.min(...Y))); y < Math.min(N, Math.round(Math.max(...Y))); y++) for (let x = Math.max(0, Math.round(Math.min(...X))); x < Math.min(N, Math.round(Math.max(...X))); x++) on[y * N + x] = 1; };
  L.fnArray.forEach((f, i) => {
    const a = L.argsArray[i];
    if (f === O.save || f === O.beginGroup) S.push([M, mode]); else if (f === O.restore || f === O.endGroup || f === O.paintFormXObjectEnd) { if (S.length) [M, mode] = S.pop(); }
    else if (f === O.transform) M = mul(M, a); else if (f === O.paintFormXObjectBegin) { S.push([M, mode]); if (a?.[0]) M = mul(M, a[0]); }
    else if (f === O.setTextRenderingMode) mode = a[0]; else if (f === O.showText) { const n = (a[0] || []).filter(g => g && typeof g === "object").length; if (mode === 3 || mode === 7) blind += n; else ink += n; }
    else if ([O.paintImageXObject, O.paintInlineImageXObject, O.paintImageMaskXObject].includes(f)) box(M);
    else if (f === O.paintImageXObjectRepeat) for (let k = 0; k < (a[3]?.length || 0); k += 2) box(mul(M, [a[1], 0, 0, a[2], a[3][k], a[3][k + 1]]));
    else if (f === O.paintImageMaskXObjectRepeat) for (let k = 0; k < (a[5]?.length || 0); k += 2) box(mul(M, [a[1], a[2], a[3], a[4], a[5][k], a[5][k + 1]]));
    else if (f === O.paintImageMaskXObjectGroup) for (const q of a[0]) box(mul(M, q.transform)); else if (f === O.paintInlineImageXObjectGroup) for (const q of a[1]) box(mul(M, q.transform));
  });
  return { pictures: on.reduce((s, v) => s + v, 0) / (N * N), blind: blind / Math.max(1, ink + blind) };
}

/** Is there ink under a box? Words that nobody can see on the paper are left out */
function seen(g, x0, y0, x1, y1) {
  let lo = 255, hi = 0; const a = Math.max(0, Math.floor(x0)), b = Math.min(g.w, Math.ceil(x1)), s = Math.max(1, Math.floor((y1 - y0) / 24));
  for (let y = Math.max(0, Math.floor(y0)); y < Math.min(g.h, y1); y += s) for (let x = a; x < b; x++) { const v = g.d[y * g.w + x]; if (v < lo) lo = v; if (v > hi) hi = v; } return hi - lo > 30;
}

const tidy = s => s.replace(/[\uFB00-\uFB06]/g, c => c.normalize("NFKC")).replace(/[\u00AD\u200B-\u200F\u2060\uFEFF]/g, "").replace(/[\u00A0\u2000-\u200A\u202F\t]/g, " ");
const strange = s => (s.match(/[\uFFFD\uE000-\uF8FF\u0000-\u001F\u007F-\u009F]/g) || []).length;

/** page: a page of PDF.js; w: its viewport, as it was drawn; g: the grey picture of that drawing -> { page } or { why } */
export async function layer(page, w, g, lib) {
  const T = await page.getTextContent(), all = T.items.filter(i => i.str && i.str.trim()).map(i => i.str).join(""), n = all.replace(/\s/g, "").length; if (n < 20) return { why: "none" };
  // letters that stand for other letters: control characters, private ones, or Latin text without its vowels
  const plain = all.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase(), count = re => (plain.match(re) || []).length, abc = count(/[a-z]/g), vowels = count(/[aeiouy]/g) / Math.max(1, abc);
  if (strange(all) > .02 * n || abc > 60 && count(/[a-z0-9]/g) > .5 * n && (vowels < .22 || vowels > .62)) return { why: "strange" };
  const d = drawn(await page.getOperatorList(), lib.OPS, w.transform, w.width, w.height); if (d.pictures > .3 || d.pictures > .08 && n < 200 || d.blind > .1) return { why: "scan" };
  if ((await page.getAnnotations()).some(a => a.subtype === "FreeText" || a.subtype === "Widget" && a.fieldValue && a.fieldValue !== "Off" && !a.hidden)) return { why: "form" };

  // pieces: a run of letters with its place. Long runs of spaces are the gap between two columns; bold made by printing twice counts once
  const P = []; let level = 0, other = 0;
  for (const i of T.items) {
    if (!i.str?.trim()) continue; const m = lib.Util.transform(w.transform, i.transform), fs = Math.hypot(m[2], m[3]), W = i.width * w.scale; if (!(fs > 2) || !(W > 0)) continue; const c = i.str.replace(/\s/g, "").length;
    if (Math.abs(Math.atan2(m[1], m[0])) > .02 || T.styles[i.fontName]?.vertical) { other += c; continue; } level += c; const s = tidy(i.str), each = W / s.length;
    for (const k of s.matchAll(/\S+(?: {1,2}\S+)*/g)) { const x0 = m[4] + k.index * each, x1 = x0 + k[0].length * each, y = m[5]; if (x1 < 0 || x0 > w.width || y < 0 || y - fs > w.height) continue; if (!P.some(p => p.s === k[0] && Math.abs(p.x0 - x0) < .2 * fs && Math.abs(p.y - y) < .2 * fs)) P.push({ s: k[0], x0, x1, y, fs }); }
  }
  if (other > .1 * (level + other) || !P.length) return { why: "turned" };

  // the same baseline and no gap wider than a few spaces: one line
  P.sort((a, b) => a.y - b.y); const R = []; for (const p of P) { const r = R.find(r => Math.abs(r.y - p.y) < .3 * Math.min(r.fs, p.fs)); if (r) { r.P.push(p); if (p.fs > r.fs) { r.fs = p.fs; r.y = p.y; } } else R.push({ y: p.y, fs: p.fs, P: [p] }); }
  const L = []; for (const r of R) { r.P.sort((a, b) => a.x0 - b.x0); let c = null; for (const p of r.P) { const f = c && Math.max(c.fs, p.fs), gap = c && p.x0 - c.x1; if (c && gap < .8 * f && gap > -.5 * f) { c.s += (gap > .14 * f ? " " : "") + p.s; c.x1 = Math.max(c.x1, p.x1); c.fs = f; c.y = Math.max(c.y, p.y); } else L.push(c = { ...p }); } }
  const out = []; let lost = 0; for (const l of L) { if (!seen(g, l.x0, l.y - .75 * l.fs, l.x1, l.y)) { lost += l.s.length; continue; } const x0 = l.x0 - .1 * l.fs, x1 = l.x1 + .1 * l.fs, y0 = l.y - .86 * l.fs, y1 = l.y + .26 * l.fs; out.push({ text: l.s.replace(/ +/g, " "), confidence: 1, box: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(q => q.map(v => +v.toFixed(3))) }); }
  if (!out.length || lost > .1 * level) return { why: "scan" };
  rows(out.map(l => l.box)).forEach((k, i) => { out[i].row = k; }); out.sort((p, q) => p.row - q.row || p.box[0][0] - q.box[0][0]); const by = []; for (const l of out) (by[l.row] ||= []).push(l.text);
  return { page: { width: g.w, height: g.h, turned: 0, source: "pdf_text", text: by.map(r => r.join("  ")).join("\n"), lines: out, doubtful: [] } };
}
