// many-ocr-18 in the browser: the fast mode of many_ocr/engine.py, step by step, in plain JavaScript.
// Grey picture in, lines of text out. The four networks are the .onnx files of the Python package, run by ONNX Runtime Web (WebAssembly, one core).
// The names of the functions are those of engine.py. web/compare.mjs measures how often both give the same text.

const CHARS = [..."0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ áéíóúüñÁÉÍÓÚÜÑ¿¡ºª€çÇ"];
const NCLS = CHARS.length + 1, MASK = NCLS, NL = NCLS + 1;
const SURE = -.06, LT = Math.log(.9), DROP = -.2, SHR = .22, LONG = 1280, WLIM = 960, FEAT = 1264;
const CUT = [-.08, -.08];
export const FILES = { lines: "lines.onnx", small: "read_e.onnx", big: "big_c.onnx", fix: "fix_a.onnx" };

const clip = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v;
const round = v => { const f = Math.floor(v), d = v - f; return d > .5 || (d === .5 && f % 2 !== 0) ? f + 1 : f; };      // like Python: halves go to the even number
const median = v => { const a = Float64Array.from(v).sort(), n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; };
const hyp = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// ---------------------------------------------------------------- pictures: { w, h, d }
/** RGBA bytes (a canvas) -> grey, on white where it is transparent */
export function grey(rgba, w, h) {
  const d = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < d.length; i++, j += 4) {
    let r = rgba[j], g = rgba[j + 1], b = rgba[j + 2]; const a = rgba[j + 3];
    if (a < 255) { const k = a / 255; r = r * k + 255 - a; g = g * k + 255 - a; b = b * k + 255 - a; }
    d[i] = (r * 9798 + g * 19235 + b * 3735 + 16384) >> 15;
  }
  return { w, h, d };
}

/** Quarter turns against the clock, like np.rot90 */
export function rot90(g, k) {
  if (!k) return g;
  const { w: W, h: H, d } = g, w = k % 2 ? H : W, h = k % 2 ? W : H, o = new Uint8Array(w * h);
  for (let i = 0, n = 0; i < h; i++) for (let j = 0; j < w; j++) o[n++] = k === 1 ? d[j * W + W - 1 - i] : k === 2 ? d[(H - 1 - i) * W + W - 1 - j] : d[(H - 1 - j) * W + i];
  return { w, h, d: o };
}

function percentile(v, q) { const a = Uint8Array.from(v).sort(), p = (a.length - 1) * q / 100, i = Math.floor(p); return a[i] + (a[Math.min(i + 1, a.length - 1)] - a[i]) * (p - i); }

/** Only for pictures with no light part at all: stretch the greys */
export function lamp(g) {
  const { w, h, d } = g, s = []; for (let y = 0; y < h; y += 4) for (let x = 0; x < w; x += 4) s.push(d[y * w + x]);
  const hi = percentile(s, 99); if (hi >= 110) return g;
  const lo = percentile(s, 1), K = [-3, -2, -1, 0, 1, 2, 3].map(v => Math.exp(-v * v / (2 * .8 * .8))), sum = K.reduce((a, b) => a + b), z = 235 / Math.max(hi - lo, 12);
  const at = (i, n) => n === 1 ? 0 : i < 0 ? -i : i >= n ? 2 * n - 2 - i : i, t = new Float32Array(w * h), o = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0; for (let k = -3; k <= 3; k++) v += K[k + 3] * d[y * w + clip(at(x + k, w), 0, w - 1)]; t[y * w + x] = v / sum; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0; for (let k = -3; k <= 3; k++) v += K[k + 3] * t[clip(at(y + k, h), 0, h - 1) * w + x]; o[y * w + x] = clip((round(v / sum) - lo) * z, 0, 255); }
  return { w, h, d: o };
}

// Resizing as OpenCV does it: by areas when it shrinks, linear when it grows. taps = [first source pixel, weights]
function areaTaps(S, D) {
  const z = S / D, T = [];
  for (let i = 0; i < D; i++) {
    const a = i * z, b = a + z, c = Math.min(z, S - a), s2 = Math.min(Math.floor(b), S - 1), s1 = Math.min(Math.ceil(a), s2), w = []; let first = s1;
    if (s1 - a > 1e-3) { first = s1 - 1; w.push((s1 - a) / c); }
    for (let s = s1; s < s2; s++) w.push(1 / c);
    if (b - s2 > 1e-3) w.push(Math.min(Math.min(b - s2, 1), c) / c);
    T.push([first, w]);
  }
  return T;
}
function linearTaps(S, D, area) {
  const z = S / D, T = [];
  for (let i = 0; i < D; i++) {
    let s, f;
    if (area) { s = Math.floor(i * z); f = (i + 1) - (s + 1) / z; f = f <= 0 ? 0 : f - Math.floor(f); } else { f = (i + .5) * z - .5; s = Math.floor(f); f -= s; }
    if (s < 0) { s = 0; f = 0; } if (s >= S - 1) { s = S - 1; f = 0; }
    T.push(f ? [s, [1 - f, f]] : [s, [1]]);
  }
  return T;
}
function resample(g, X, Y) {
  const { w: W, d } = g, w = X.length, h = Y.length, o = new Float32Array(w * h), row = new Map();
  const line = y => {
    let r = row.get(y); if (r) return r; r = new Float32Array(w); const at = y * W;
    for (let i = 0; i < w; i++) { const [s, k] = X[i]; let v = 0; for (let j = 0; j < k.length; j++) v += k[j] * d[at + s + j]; r[i] = v; }
    row.set(y, r); return r;
  };
  for (let i = 0; i < h; i++) {
    const [s, k] = Y[i]; for (const y of row.keys()) if (y < s) row.delete(y);
    for (let j = 0; j < k.length; j++) { const r = line(s + j), q = k[j]; for (let x = 0, n = i * w; x < w; x++, n++) o[n] += q * r[x]; }
  }
  return o;
}

// ---------------------------------------------------------------- finding the lines
function hull(P) {
  P.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = Q => { const H = []; for (const p of Q) { while (H.length > 1 && cross(H[H.length - 2], H[H.length - 1], p) <= 0) H.pop(); H.push(p); } H.pop(); return H; };
  const H = half(P).concat(half([...P].reverse())); return H.length ? H : [P[0]];
}

/** Smallest rectangle around the points: centre, width, height and slant in radians, between -45 and 45 degrees */
function minAreaRect(P) {
  const H = hull(P); if (H.length < 2) return [H[0][0], H[0][1], 0, 0, 0]; let best = null;
  for (let i = 0; i < H.length; i++) {
    const a = H[i], b = H[(i + 1) % H.length], n = hyp(a, b); if (!n) continue; const c = (b[0] - a[0]) / n, s = (b[1] - a[1]) / n; let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
    for (const [x, y] of H) { const u = x * c + y * s, v = y * c - x * s; if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v; }
    const A = (u1 - u0) * (v1 - v0); if (!best || A < best.A - 1e-6) best = { A, c, s, u0, u1, v0, v1 };
  }
  const { c, s, u0, u1, v0, v1 } = best, u = (u0 + u1) / 2, v = (v0 + v1) / 2; let w = u1 - u0, h = v1 - v0, t = Math.atan2(s, c); const q = Math.PI / 2;
  while (t > q / 2 + 1e-9) { t -= q; [w, h] = [h, w]; } while (t < -q / 2 - 1e-9) { t += q; [w, h] = [h, w]; }
  return [u * c - v * s, u * s + v * c, w, h, t];
}

/** The map of the detector (h x w scores) -> boxes, four corners each, in pixels of the W x H picture */
function boxes(l, w, h, W, H, thr = .4, keep = .55) {
  const cutoff = Math.log(thr / (1 - thr)), seen = new Uint8Array(w * h), out = [], st = new Int32Array(w * h);
  for (let p = 0; p < l.length; p++) {
    if (seen[p] || !(l[p] > cutoff)) continue;
    let n = 0, sum = 0; st[n++] = p; seen[p] = 1;
    for (let i = 0; i < n; i++) {
      const q = st[i], x = q % w; sum += 1 / (1 + Math.exp(-l[q]));
      const go = r => { if (!seen[r] && l[r] > cutoff) { seen[r] = 1; st[n++] = r; } };
      if (x) go(q - 1); if (x < w - 1) go(q + 1); if (q >= w) go(q - w); if (q < w * (h - 1)) go(q + w);
    }
    if (n < 6 || sum / n < keep) continue;
    const lo = new Map(), hi = new Map(); for (let i = 0; i < n; i++) { const y = (st[i] / w) | 0, x = st[i] % w; if (!(lo.get(y) <= x)) lo.set(y, x); if (!(hi.get(y) >= x)) hi.set(y, x); }
    const P = []; for (const [y, x] of lo) { P.push([x, y]); if (hi.get(y) !== x) P.push([hi.get(y), y]); }
    let [cx, cy, rw, rh, t] = minAreaRect(P); rw += 1; rh += 1;
    const d = rh * SHR / (1 - 2 * SHR), c = Math.cos(t), s = Math.sin(t), a = rw / 2 + d, b = rh / 2 + d;
    out.push([[-a, -b], [a, -b], [a, b], [-a, b]].map(([x, y]) => [(x * c - y * s + cx + .5) * W / w, (x * s + y * c + cy + .5) * H / h]));
  }
  const m = q => (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4;
  return out.sort((a, b) => m(a) - m(b));
}

// ---------------------------------------------------------------- one box, straight and 32 pixels high
const CUBIC = Array.from({ length: 32 }, (_, i) => {
  const x = i / 32, A = -.75, a = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A, b = ((A + 2) * x - (A + 3)) * x * x + 1, c = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
  return [a, b, c, 1 - a - b - c];
});

/** Resizing as Pillow does it (BILINEAR), one direction */
function pilTaps(S, D) {
  const z = S / D, f = Math.max(z, 1), T = [];
  for (let i = 0; i < D; i++) {
    const c = (i + .5) * z, a = Math.max(0, Math.trunc(c - f + .5)), b = Math.min(S, Math.trunc(c + f + .5)), k = []; let n = 0;
    for (let x = a; x < b; x++) { const v = Math.max(0, 1 - Math.abs((x - c + .5) / f)); k.push(v); n += v; }
    T.push([a, k.map(v => v / n)]);
  }
  return T;
}

export function cut(g, q, top = CUT[0], bottom = CUT[1]) {
  const v = [0, 1].map(i => ((q[3][i] - q[0][i]) + (q[2][i] - q[1][i])) / 2);
  q = q.map((p, i) => i < 2 ? [p[0] - v[0] * top, p[1] - v[1] * top] : [p[0] + v[0] * bottom, p[1] + v[1] * bottom]);
  let w = round(Math.max(hyp(q[1], q[0]), hyp(q[2], q[3]))); const h = round(Math.max(hyp(q[3], q[0]), hyp(q[2], q[1])));
  if (w < 6 || h < 6) return null;
  const { w: W, h: H, d } = g, a = new Uint8Array(w * h), ux = (q[1][0] - q[0][0]) / w, uy = (q[1][1] - q[0][1]) / w, vx = (q[3][0] - q[0][0]) / h, vy = (q[3][1] - q[0][1]) / h;
  for (let y = 0, n = 0; y < h; y++) for (let x = 0; x < w; x++, n++) {
    const X = round((q[0][0] + x * ux + y * vx) * 32), Y = round((q[0][1] + x * uy + y * vy) * 32), ix = X >> 5, iy = Y >> 5, kx = CUBIC[X & 31], ky = CUBIC[Y & 31]; let s = 0;
    for (let j = 0; j < 4; j++) { const r = clip(iy - 1 + j, 0, H - 1) * W; let t = 0; for (let i = 0; i < 4; i++) t += kx[i] * d[r + clip(ix - 1 + i, 0, W - 1)]; s += ky[j] * t; }
    a[n] = clip(round(s), 0, 255);
  }
  const w0 = w; w = clip(round(w * 32 / h), 8, WLIM - 24);
  const byte = x => clip(Math.floor(x + .5), 0, 255), A = pilTaps(w0, w), B = pilTaps(h, 32); let m = a;
  if (w !== w0) { m = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const [s, k] = A[x]; let t = 0; for (let i = 0; i < k.length; i++) t += k[i] * a[y * w0 + s + i]; m[y * w + x] = byte(t); } }
  const o = new Float32Array(w * 32);
  for (let y = 0; y < 32; y++) for (let x = 0; x < w; x++) { let t = 0; if (h === 32) t = m[y * w + x]; else { const [s, k] = B[y]; for (let i = 0; i < k.length; i++) t += k[i] * m[(s + i) * w + x]; t = byte(t); } o[y * w + x] = t / 127.5 - 1; }
  const L = (w + 23 >> 3) << 3, edge = []; for (let y = 0; y < 32; y++) edge.push(o[y * w], o[y * w + w - 1]);
  const x = new Float32Array(L * 32).fill(median(edge)); for (let y = 0; y < 32; y++) x.set(o.subarray(y * w, y * w + w), y * L);
  return { w: L, d: x };
}

function wider(x) {
  const w = Math.max(16, round(x.w * 1.25 / 8) * 8), T = pilTaps(x.w, w), o = new Float32Array(w * 32); let lo = Infinity, hi = -Infinity; for (const v of x.d) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const z = Math.max(hi - lo, 16 / 255);
  for (let y = 0; y < 32; y++) for (let i = 0; i < w; i++) { const [s, k] = T[i]; let t = 0; for (let j = 0; j < k.length; j++) t += k[j] * x.d[y * x.w + s + j]; o[y * w + i] = (t - lo) / z * 2 - 1; }
  return { w, d: o };
}

// ---------------------------------------------------------------- reading one line
/** What a reader says, frame by frame: p probabilities, a best letter, lp its log-probability, c certainty of the line */
function soft(l, T) {
  const p = new Float32Array(T * NCLS), a = new Int32Array(T), lp = new Float64Array(T); let s = 0, n = 0;
  for (let t = 0; t < T; t++) {
    const o = t * NCLS; let m = -Infinity, k = 0, z = 0; for (let c = 0; c < NCLS; c++) if (l[o + c] > m) { m = l[o + c]; k = c; }
    for (let c = 0; c < NCLS; c++) z += p[o + c] = Math.exp(l[o + c] - m);
    for (let c = 0; c < NCLS; c++) p[o + c] /= z;
    const q = p[o + k]; a[t] = k; lp[t] = Math.log(Math.max(q, 1e-6)); if (k > 0 || q < .98) { s += lp[t]; n++; }
  }
  return { p, a, lp, c: s / Math.max(1, n), T };
}
const runs = a => { const R = []; for (let i = 0; i < a.length;) { let j = i + 1; while (j < a.length && a[j] === a[i]) j++; if (a[i] > 0) R.push([a[i], i, j]); i = j; } return R; };

/** The steps from one text to the other, in the same order as rapidfuzz: [equal?, from i, to j, from k, to l] */
export function opcodes(A, B) {
  let pre = 0; while (pre < A.length && pre < B.length && A[pre] === B[pre]) pre++;
  let suf = 0; while (suf < A.length - pre && suf < B.length - pre && A[A.length - 1 - suf] === B[B.length - 1 - suf]) suf++;
  const a = A.slice(pre, A.length - suf), b = B.slice(pre, B.length - suf), n = a.length, m = b.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Int32Array(m + 1); r[0] = i; return r; });
  for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] !== b[j - 1]));
  const E = []; let i = n, j = m;
  while (i && j) {
    if (D[i][j] === D[i - 1][j] + 1) { i--; E.push(["d", i + pre, j + pre]); }
    else { j--; if (j && D[i][j] === D[i - 1][j] - 1) E.push(["i", i + pre, j + pre]); else { i--; if (a[i] !== b[j]) E.push(["r", i + pre, j + pre]); } }
  }
  while (i) { i--; E.push(["d", i + pre, j + pre]); } while (j) { j--; E.push(["i", i + pre, j + pre]); }
  E.reverse(); const O = []; let s = 0, d = 0;
  for (let e = 0; e < E.length;) {
    if (s < E[e][1] || d < E[e][2]) { O.push([true, s, E[e][1], d, E[e][2]]); s = E[e][1]; d = E[e][2]; }
    const t = E[e][0], s0 = s, d0 = d; do { if (t !== "i") s++; if (t !== "d") d++; e++; } while (e < E.length && E[e][0] === t && E[e][1] === s && E[e][2] === d);
    O.push([false, s0, s, d0, d]);
  }
  if (s < A.length || d < B.length) O.push([true, s, A.length, d, B.length]); return O;
}

/** Both readings as slots: [letter of f, letter of g, winner, doubtful, frames of f, frames of g], with empty slots around every doubt */
function align(f, g) {
  const A = runs(f.a), T = f.T, top = (v, s, e) => { let m = -Infinity; for (let i = s; i < e; i++) if (v[i] > m) m = v[i]; return m; }, pa = A.map(([, s, e]) => top(f.lp, s, e)); let S = [];
  const gap = (R, i, T) => [Math.min(Math.max(0, (i ? R[i - 1][2] : 0) - 1), T - 1), Math.min(T, (i < R.length ? R[i][1] : T) + 1)];
  if (!g) S = A.map(([c, s, e], k) => [c, c, c, pa[k] < LT, [s, e], null]);
  else {
    const B = runs(g.a), U = g.T, pb = B.map(([, s, e]) => top(g.lp, s, e));
    const sure = (r, R, i, j) => { const lo = i ? R[i - 1][2] : 0, hi = j < R.length ? R[j][1] : r.T; let s = 0, n = 0; for (let t = lo; t < hi; t++) if (r.a[t] > 0 || r.lp[t] < Math.log(.98)) { s += r.lp[t]; n++; } return n ? s / n : 0; };
    for (const [eq, i, j, k, l] of opcodes(A.map(x => x[0]), B.map(x => x[0]))) {
      const win = eq || !(sure(g, B, k, l) + g.c > sure(f, A, i, j) + f.c);
      for (let q = 0; q < Math.max(j - i, l - k); q++) {
        const x = i + q < j, y = k + q < l, a = x ? A[i + q][0] : 0, b = y ? B[k + q][0] : 0;
        S.push([a, b, win ? a : b, !eq || Math.min(pa[i + q], pb[k + q]) < LT, x ? A[i + q].slice(1) : gap(A, j, T), y ? B[k + q].slice(1) : gap(B, l, U)]);
      }
    }
  }
  const out = [];
  S.forEach((s, q) => {
    if (s[3] || (q && S[q - 1][3])) {
      const p = q ? S[q - 1] : null, mid = (z, T) => { const u = [Math.max(0, (p ? p[z][1] : 0) - 1), Math.max(1, Math.min(T, s[z][0] + 1))], lo = Math.min(...u); return [lo, Math.max(...u, lo + 1)]; };
      out.push([0, 0, 0, true, mid(4, T), g ? mid(5, g.T) : null]);
    }
    out.push(s);
  });
  const s = S[S.length - 1]; if (s && s[3]) out.push([0, 0, 0, true, [Math.min(s[4][1], T - 1), Math.min(s[4][1] + 3, T)], g ? [Math.min(s[5][1], g.T - 1), Math.min(s[5][1] + 3, g.T)] : null]);
  return out;
}

// ---------------------------------------------------------------- after reading
const CENTS = /(?<![\d.,:/-])(\d{1,3}(?:[.,]\d{3})*|\d+)([.,])(\d\d)(?![\d.,:/%-]|\s?%)/g;
/** A receipt writes its cents in one way: the clear majority decides (three to one, five amounts or more) */
export function decimals(T) {
  const n = { ",": 0, ".": 0 }; for (const t of T) for (const m of t.matchAll(CENTS)) n[m[2]]++;
  const all = n[","] + n["."], how = n[","] > n["."] ? "," : "."; if (all < 5 || n[how] < .75 * all) return T;
  return T.map(t => t.replace(CENTS, (_, a, b, c) => a.replace(/[.,]/g, how === "," ? "." : ",") + how + c));
}

/** Row number of every box: boxes that overlap along the slant of the page share a row */
export function rows(B) {
  if (!B.length) return [];
  const u = B.map(q => [q[1][0] - q[0][0], q[1][1] - q[0][1]]), k = B.length > 2 ? median(u.map(([x, y]) => y / Math.max(Math.abs(x), 1e-3) * Math.sign(x))) : 0;
  const y = B.map(q => (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4 - k * (q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4), h = B.map(q => hyp(q[3], q[0])), lo = B.map(q => Math.min(...q.map(p => p[0]))), hi = B.map(q => Math.max(...q.map(p => p[0]))), R = [];
  for (const i of B.map((_, i) => i).sort((a, b) => y[a] - y[b])) {
    const r = R[R.length - 1];
    if (r && y[i] - r.reduce((s, j) => s + y[j], 0) / r.length < .45 * Math.min(h[i], median(r.map(j => h[j]))) && !r.some(j => Math.min(hi[i], hi[j]) - Math.max(lo[i], lo[j]) > .3 * Math.min(hi[i] - lo[i], hi[j] - lo[j]))) r.push(i); else R.push([i]);
  }
  const o = new Array(B.length); R.forEach((r, n) => r.forEach(i => { o[i] = n; })); return o;
}

const back = (q, k, W, H) => q.map(([x, y]) => [[x, y], [W - y, x], [W - x, H - y], [y, H - x]][k]);

// ---------------------------------------------------------------- the reader of whole pages
export class Reader {
  /** ort: ONNX Runtime Web; nets: { lines, small, big, fix } sessions */
  constructor(ort, nets) { this.ort = ort; this.n = nets; }

  static async load(ort, get, options = {}) {
    const n = {}; for (const [k, f] of Object.entries(FILES)) n[k] = await ort.InferenceSession.create(await get(f), { executionProviders: ["wasm"], ...options }); return new Reader(ort, n);
  }

  async detect(g) {
    const { w: W, h: H } = g, z = Math.min(LONG / Math.max(H, W), 2), h = Math.max(32, round(H * z / 32) * 32), w = Math.max(32, round(W * z / 32) * 32);
    const area = z < 1, both = W >= w && H >= h, taps = (S, D) => area && both ? areaTaps(S, D) : linearTaps(S, D, area), x = resample(g, taps(W, w), taps(H, h));
    for (let i = 0; i < x.length; i++) x[i] = (round(x[i]) / 255 - .5) * 4;
    const y = (await this.n.lines.run({ x: new this.ort.Tensor("float32", x, [1, 1, h, w]) })).y; return boxes(y.data, y.dims[2], y.dims[1], W, H);
  }

  async net(n, x) { const o = await this.n[n].run({ x: new this.ort.Tensor("float32", x.d, [1, 1, 32, x.w]) }), T = o.lg.dims[1]; return Object.assign(soft(o.lg.data, T), { h: o.h.data, dim: o.h.dims[2] }); }

  /** -> text and certainty of one strip */
  async member(x) {
    const f = await this.net("small", x); let g = null, conf = f.c; if (f.c < SURE) { g = await this.net("big", wider(x)); conf = Math.max(f.c, g.c); }
    const S = align(f, g), w = S.map(s => s[2]), D = S.map((s, i) => s[3] ? i : -1).filter(i => i >= 0);
    if (D.length) {
      const T = S.length + 1, abw = new BigInt64Array(T * 3).fill(BigInt(NL)), d = new BigInt64Array(T), z = new BigInt64Array(T).fill(BigInt(NL)), F = new Float32Array(T * FEAT), P = new Float32Array(T * NCLS), R = new Float32Array(T * NCLS);
      S.forEach((s, i) => { for (let j = 0; j < 3; j++) abw[i * 3 + j] = BigInt(s[j]); z[i] = BigInt(s[3] ? MASK : s[2]); if (s[3]) d[i] = 1n; });
      const pool = (r, [s, e], at) => {
        const v = new Float32Array(NCLS); for (let c = 0; c < NCLS; c++) { let m = c ? -Infinity : Infinity; for (let t = s; t < e; t++) { const q = r.p[t * NCLS + c]; if (c ? q > m : q < m) m = q; } v[c] = m; }
        const n = Math.max(v.reduce((a, b) => a + b, 0), 1e-6); for (let c = 0; c < NCLS; c++) v[c] /= n;
        for (let c = 0; c < r.dim; c++) { let m = 0; for (let t = s; t < e; t++) m += r.h[t * r.dim + c]; F[at + c] = m / (e - s); } return v;
      };
      for (const i of D) {
        let v = pool(f, S[i][4], i * FEAT); if (g) { const u = pool(g, S[i][5], i * FEAT + f.dim); v = v.map((a, c) => (a + u[c]) / 2); }
        P.set(v, i * NCLS); const r = v.map(a => Math.log(Math.max(a, 1e-4))); r[w[i]] = Math.max(...r) + .5; R.set(r, i * NCLS);
      }
      const t = (k, v, s) => new this.ort.Tensor(k, v, s), y = (await this.n.fix.run({ state: t("int64", z, [1, T]), abw: t("int64", abw, [1, T, 3]), d: t("int64", d, [1, T]), feat: t("float32", F, [1, T, FEAT]), prob: t("float32", P, [1, T, NCLS]), prior: t("float32", R, [1, T, NCLS]) })).y.data;
      for (const i of D) { let m = -Infinity; for (let c = 0; c < NCLS; c++) if (y[i * NCLS + c] > m) { m = y[i * NCLS + c]; w[i] = c; } }
    }
    return [w.filter(c => c > 0 && c < NCLS).map(c => CHARS[c - 1]).join("").replace(/^ +| +$/g, ""), conf];
  }

  /** Quarter turns the picture needs: the turn whose eight longest boxes read as most text, surely */
  async upright(g, B) {
    if (B.length < 3) return [0, B]; const P = [];
    for (const k of [0, 2, 1, 3]) {
      const a = rot90(g, k), b = k ? await this.detect(a) : B, v = [];
      for (const q of [...b].sort((p, q) => hyp(q[1], q[0]) - hyp(p[1], p[0])).slice(0, 8)) { const x = cut(a, q); if (x) { const f = await this.net("small", x); v.push([runs(f.a).length, f.c]); } }
      const n = v.length ? median(v.map(u => u[0])) : 0, c = v.length ? median(v.map(u => u[1])) : -9; P.push([Math.min(n, 12) * Math.exp(6 * c) * (k ? 1 : 1.3), k, b]);
      if (!k && n >= 6 && c > -.12) break;
    }
    const [, k, b] = P.reduce((m, p) => p[0] > m[0] ? p : m); return [k, b];
  }

  /** grey picture -> { width, height, turned, text, lines, doubtful }, the same fields as Page.to_dict() */
  async read(g, step = () => {}) {
    g = lamp(g); const { w: W, h: H } = g; let B = await this.detect(g), k; [k, B] = await this.upright(g, B); const a = rot90(g, k), L = [], U = [];
    for (let i = 0; i < B.length; i++) { step(i, B.length, back(B[i], k, W, H)); const x = cut(a, B[i]); if (!x) continue; const [t, c] = await this.member(x); if (t) (c > DROP ? L : U).push({ text: t, confidence: Math.min(1, Math.exp(c)), box: B[i] }); }
    decimals(L.map(l => l.text)).forEach((t, i) => { L[i].text = t; }); rows(L.map(l => l.box)).forEach((n, i) => { L[i].row = n; });
    const left = l => Math.min(...l.box.map(p => p[0])); L.sort((p, q) => p.row - q.row || left(p) - left(q));
    const out = []; for (const l of L) (out[l.row] ||= []).push(l.text); for (const l of [...L, ...U]) l.box = back(l.box, k, W, H);
    return { width: W, height: H, turned: k * 90, text: out.map(r => r.join("  ")).join("\n"), lines: L, doubtful: U };
  }
}
