// A .zip without compression: enough to hand over a few files at once.
const T = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ n >>> 1 : n >>> 1; return n >>> 0; });
const crc = b => { let c = ~0; for (const v of b) c = T[(c ^ v) & 255] ^ c >>> 8; return ~c >>> 0; };
/** files: [[name, text or bytes]] -> Blob */
export function zip(files) {
  const out = [], dir = []; let at = 0, size = 0; const d = new Date(), time = d.getHours() << 11 | d.getMinutes() << 5 | d.getSeconds() >> 1, day = d.getFullYear() - 1980 << 9 | d.getMonth() + 1 << 5 | d.getDate();
  for (const [name, body] of files) {
    const n = new TextEncoder().encode(name), b = typeof body === "string" ? new TextEncoder().encode(body) : body, c = crc(b);
    const head = (sig, extra) => { const v = new DataView(new ArrayBuffer(extra ? 46 : 30)); let o = 0; const u2 = x => { v.setUint16(o, x, true); o += 2; }, u4 = x => { v.setUint32(o, x, true); o += 4; }; u4(sig); if (extra) u2(20); u2(20); u2(0x800); u2(0); u2(time); u2(day); u4(c); u4(b.length); u4(b.length); u2(n.length); u2(0); if (extra) { u2(0); u2(0); u2(0); u4(0); u4(at); } return new Uint8Array(v.buffer); };
    const h = head(0x04034b50, false); dir.push(head(0x02014b50, true), n); size += 46 + n.length; out.push(h, n, b); at += h.length + n.length + b.length;
  }
  const e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, size, true); e.setUint32(16, at, true);
  return new Blob([...out, ...dir, new Uint8Array(e.buffer)], { type: "application/zip" });
}
