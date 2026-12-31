// Opens a .zip without loading it whole: the list comes from its end, and each file is unpacked only when it is asked for.
const CP437 = "ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜ¢£¥₧ƒáíóúñÑªº¿⌐¬½¼¡«»░▒▓│┤╡╢╖╕╣║╗╝╜╛┐└┴┬├─┼╞╟╚╔╩╦╠═╬╧╨╤╥╙╘╒╓╫╪┘┌█▄▌▐▀αßΓπΣσµτΦΘΩδ∞φε∩≡±≥≤⌠⌡÷≈°∙·√ⁿ²■\u00a0", BIG = 0xffffffff;
export const isZip = head => head[0] === 0x50 && head[1] === 0x4b && (head[2] === 3 && head[3] === 4 || head[2] === 5 && head[3] === 6);

function name(bytes, utf8) {
  if (utf8) return new TextDecoder().decode(bytes);
  try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch { return Array.from(bytes, b => b < 128 ? String.fromCharCode(b) : CP437[b - 128]).join(""); }
}

/** blob -> [{ name, size, locked, bytes(limit) -> Blob }]. Throws "bad" when it is not a whole .zip */
export async function entries(blob) {
  const view = async (a, b) => new DataView(await blob.slice(a, b).arrayBuffer()), from = Math.max(0, blob.size - 65557), tail = await view(from, blob.size);
  let e = tail.byteLength - 22; while (e >= 0 && tail.getUint32(e, true) !== 0x06054b50) e--; if (e < 0) throw new Error("bad");
  let count = tail.getUint16(e + 10, true), size = tail.getUint32(e + 12, true), at = tail.getUint32(e + 16, true);
  if (count === 0xffff || size === BIG || at === BIG) {                                      // zip64: the real numbers are in a second record
    if (e < 20 || tail.getUint32(e - 20, true) !== 0x07064b50) throw new Error("bad"); const o = Number(tail.getBigUint64(e - 12, true)), v = await view(o, o + 56); if (v.byteLength < 56 || v.getUint32(0, true) !== 0x06064b50) throw new Error("bad");
    count = Number(v.getBigUint64(32, true)); size = Number(v.getBigUint64(40, true)); at = Number(v.getBigUint64(48, true));
  }
  const d = await view(at, at + size), out = [];
  for (let p = 0, n = 0; n < count; n++) {
    if (p + 46 > d.byteLength || d.getUint32(p, true) !== 0x02014b50) throw new Error("bad");
    const flags = d.getUint16(p + 8, true), method = d.getUint16(p + 10, true), nl = d.getUint16(p + 28, true), xl = d.getUint16(p + 30, true), cl = d.getUint16(p + 32, true); let packed = d.getUint32(p + 20, true), full = d.getUint32(p + 24, true), head = d.getUint32(p + 42, true);
    for (let x = p + 46 + nl; x + 4 <= p + 46 + nl + xl;) { const id = d.getUint16(x, true), l = d.getUint16(x + 2, true); if (id === 1) { let q = x + 4; if (full === BIG) { full = Number(d.getBigUint64(q, true)); q += 8; } if (packed === BIG) { packed = Number(d.getBigUint64(q, true)); q += 8; } if (head === BIG) head = Number(d.getBigUint64(q, true)); } x += 4 + l; }
    out.push({
      name: name(new Uint8Array(d.buffer, p + 46, nl), flags & 0x800), size: full, locked: !!(flags & 1),
      async bytes(limit) {
        const h = await view(head, head + 30); if (h.byteLength < 30 || h.getUint32(0, true) !== 0x04034b50) throw new Error("bad"); const s = head + 30 + h.getUint16(26, true) + h.getUint16(28, true), part = blob.slice(s, s + packed);
        if (full > limit) throw new Error("big"); if (method === 0) return part; if (method !== 8) throw new Error("method");
        const r = part.stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader(), o = []; let got = 0;      // the size written in the file is not trusted: it stops at the limit
        for (;;) { const { done, value } = await r.read(); if (done) break; got += value.length; if (got > limit) { r.cancel(); throw new Error("big"); } o.push(value); } return new Blob(o);
      },
    });
    p += 46 + nl + xl + cl;
  }
  return out;
}
