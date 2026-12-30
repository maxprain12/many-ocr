// The page: takes a photo, hands its grey pixels to worker.js and shows what comes back. Nothing is sent anywhere.
import { grey } from "./engine.js";

const $ = id => document.getElementById(id), LOW = .9, MOST = 16e6;            // a line under LOW is marked; bigger photos are shrunk to MOST pixels, the limit of phones
const ES = {
  code: "Código", title: "Lee un ticket sin subirlo a internet", lead: "Elige una foto y te devuelve su texto. La lectura ocurre en esta pestaña, en tu propio dispositivo.",
  choose: "Elegir una foto", hint: "También puedes arrastrarla aquí o pegarla.", or: "¿No tienes un ticket a mano? Prueba con", s1: "un café de Madrid", or2: "o", s2: "un supermercado inventado",
  papertitle: "Lo que ha leído", none: "El texto saldrá aquí.", doubt: "Las líneas marcadas en rosa son las que menos claras tiene.", copy: "Copiar el texto", json: "Descargar JSON", report: "Cuéntanos qué tal ha leído",
  reporthint: "El mensaje se abre en GitHub, que es público. No pongas nombres, números de tarjeta ni nada privado.",
  f1: "Qué esperar", f1p: "Está hecho para tickets impresos, no para otros documentos ni para letra a mano. Las fotos pequeñas o lejanas son su punto débil. Comprueba siempre los importes.",
  f2: "Tu foto se queda aquí", f2p: "La primera visita descarga el lector (unos 13 MB). Después puedes quedarte sin conexión y sigue leyendo mientras esta pestaña esté abierta.",
  f3: "Qué está funcionando", f3p: "many-ocr-18, el mismo modelo que el paquete de Python, en un solo núcleo con", f3l: "Resultados frente a otros lectores", credits: "Fotos de prueba:",
};
const SAY = {
  en: { loading: p => `Downloading the reader: ${p} %`, ready: "Ready.", wait: p => `Your photo is waiting for the reader: ${p} %`, look: "Looking for the lines…", line: (i, n) => `Reading line ${i} of ${n}`, done: (n, s) => `${n} lines in ${s} s`, turned: d => `, after turning the photo ${d}°`, left: n => n === 1 ? " One piece was too unclear and was left out." : ` ${n} pieces were too unclear and were left out.`, empty: "It found no text. Try a closer photo, with the receipt filling the frame.", bad: "This browser cannot open that file. Try a JPG or PNG photo.", broken: "The reader did not load. Check the connection and reload the page.", failed: "The reading stopped halfway. Try a smaller photo.", copied: "Copied", report: "Tell us how it did",
    issue: f => `What did it read wrong? (Please leave out private data)\n\n\nWhat is the receipt like? (shop type, country, crumpled, dark...)\n\n\n---\n${f}` },
  es: { loading: p => `Descargando el lector: ${p} %`, ready: "Listo.", wait: p => `Tu foto espera al lector: ${p} %`, look: "Buscando las líneas…", line: (i, n) => `Leyendo la línea ${i} de ${n}`, done: (n, s) => `${n} líneas en ${s} s`, turned: d => `, tras girar la foto ${d}°`, left: n => n === 1 ? " Ha dejado fuera un trozo que no veía claro." : ` Ha dejado fuera ${n} trozos que no veía claros.`, empty: "No ha encontrado texto. Prueba con una foto más cercana, con el ticket llenando la imagen.", bad: "Este navegador no puede abrir ese archivo. Prueba con una foto JPG o PNG.", broken: "El lector no se ha cargado. Comprueba la conexión y recarga la página.", failed: "La lectura se ha parado a medias. Prueba con una foto más pequeña.", copied: "Copiado", report: "Qué tal ha leído",
    issue: f => `¿Qué ha leído mal? (Sin datos privados, por favor)\n\n\n¿Cómo es el ticket? (tipo de tienda, país, arrugado, oscuro...)\n\n\n---\n${f}` },
};
const EN = {}; for (const e of document.querySelectorAll("[data-t]")) EN[e.dataset.t] = e.textContent;

let lang = "en", up = false, dead = false, part = 0, id = 0, page = null, ms = 0, url = null, last = () => "";
const num = v => v.toLocaleString(lang, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
function say(f, bad) { last = f; $("state").textContent = f(SAY[lang]); $("state").classList.toggle("bad", !!bad); }
function bar(p) { $("bar").hidden = p === null; if (p !== null) $("bar").firstElementChild.style.width = `${p * 100}%`; }
function speak(l) {
  lang = l; document.documentElement.lang = l; for (const e of document.querySelectorAll("[data-t]")) e.textContent = (l === "es" ? ES : EN)[e.dataset.t];
  $("lang").textContent = l === "es" ? "English" : "Español"; $("lang").lang = l === "es" ? "en" : "es"; $("state").textContent = last(SAY[l]); if (page) facts();
}

const worker = new Worker("worker.js", { type: "module" });
worker.onerror = () => { dead = true; bar(null); say(s => s.broken, true); };
worker.onmessage = ({ data: m }) => {
  if (m.is === "loading") { part = m.part; const p = Math.floor(part * 100); bar(part); say(s => id && !page ? s.wait(p) : s.loading(p)); }
  else if (m.is === "ready") { up = true; bar(null); say(s => id ? s.look : s.ready); }
  else if (m.is === "broken") { dead = true; bar(null); say(s => s.broken, true); }
  else if (m.id !== id) return;
  else if (m.is === "line") { bar((m.i + 1) / m.n); say(s => s.line(m.i + 1, m.n)); poly(m.box); }
  else if (m.is === "failed") { bar(null); say(s => s.failed, true); }
  else if (m.is === "page") { page = m.page; ms = m.ms; bar(null); print(); }
};

function poly(box) { const p = document.createElementNS("http://www.w3.org/2000/svg", "polygon"); p.setAttribute("points", box.map(q => q.map(v => v.toFixed(1)).join()).join(" ")); $("over").append(p); return p; }

function facts() {
  const n = page.lines.length; if (!n) return say(s => s.empty, true); say(() => "");
  $("facts").textContent = SAY[lang].done(n, num(ms / 1000)) + (page.turned ? SAY[lang].turned(page.turned) : "") + "." + (page.doubtful.length ? SAY[lang].left(page.doubtful.length) : "");
  const f = `many-ocr-18 web, ${n} lines, ${(ms / 1000).toFixed(1)} s, photo ${page.width}x${page.height}, turned ${page.turned}\n${navigator.userAgent}`;
  $("report").href = `https://github.com/maxprain12/many-ocr/issues/new?title=${encodeURIComponent("[web] ")}&body=${encodeURIComponent(SAY[lang].issue(f))}`;
}

function print() {
  $("over").replaceChildren(); $("lines").replaceChildren(); let row = -1, li, low = 0;
  for (const l of page.lines) {
    if (l.row !== row) { li = document.createElement("li"); $("lines").append(li); row = l.row; }
    const t = document.createElement("span"), p = poly(l.box), on = v => () => { t.classList.toggle("on", v); p.classList.toggle("on", v); };
    t.textContent = l.text; t.tabIndex = 0; if (l.confidence < LOW) { low++; t.classList.add("low"); p.classList.add("low"); }
    for (const e of [t, p]) { e.addEventListener("pointerenter", on(true)); e.addEventListener("pointerleave", on(false)); } t.addEventListener("focus", on(true)); t.addEventListener("blur", on(false)); li.append(t);
  }
  for (const l of page.doubtful) poly(l.box).classList.add("out");
  const n = page.lines.length; $("paper").classList.toggle("empty", !n); $("after").hidden = !n; $("doubt").hidden = !low; facts();
  if (n && matchMedia("(max-width: 820px)").matches) $("paper").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

async function read(blob) {
  const mine = ++id; page = null; $("after").hidden = true; $("paper").classList.add("empty"); $("lines").replaceChildren(); $("over").replaceChildren();
  let b; try { b = await createImageBitmap(blob); } catch { $("photo").hidden = true; return say(s => s.bad, true); }
  if (mine !== id) return;
  const z = Math.min(1, Math.sqrt(MOST / (b.width * b.height))), w = Math.max(1, Math.round(b.width * z)), h = Math.max(1, Math.round(b.height * z)), c = document.createElement("canvas"); c.width = w; c.height = h;
  const x = c.getContext("2d", { willReadFrequently: true }); x.imageSmoothingQuality = "high"; x.drawImage(b, 0, 0, w, h); b.close();
  const g = grey(x.getImageData(0, 0, w, h).data, w, h); c.width = c.height = 0;
  if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(blob); $("img").src = url; $("over").setAttribute("viewBox", `0 0 ${w} ${h}`); $("over").setAttribute("preserveAspectRatio", "none"); $("photo").hidden = false; document.body.classList.add("has");
  if (dead) return say(s => s.broken, true); say(s => up ? s.look : s.wait(Math.floor(part * 100))); worker.postMessage({ id: mine, w, h, d: g.d }, [g.d.buffer]);
}

$("file").addEventListener("change", e => { const f = e.target.files[0]; e.target.value = ""; if (f) read(f); });
for (const b of document.querySelectorAll("[data-sample]")) b.addEventListener("click", async () => { try { const r = await fetch(b.dataset.sample); if (!r.ok) throw 0; read(await r.blob()); } catch { say(s => s.broken, true); } });
addEventListener("dragover", e => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", e => { e.preventDefault(); $("drop").classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) read(f); });
addEventListener("paste", e => { const f = [...e.clipboardData.files].find(f => f.type.startsWith("image/")); if (f) read(f); });
$("lang").addEventListener("click", () => speak(lang === "es" ? "en" : "es"));
$("copy").addEventListener("click", async () => { await navigator.clipboard.writeText(page.text); $("copy").textContent = SAY[lang].copied; setTimeout(() => { $("copy").textContent = (lang === "es" ? ES : EN).copy; }, 1500); });
$("json").addEventListener("click", () => {
  const d = l => ({ text: l.text, confidence: +l.confidence.toFixed(3), box: l.box.map(p => p.map(v => +v.toFixed(1))), row: l.row ?? 0 }), o = { ...page, lines: page.lines.map(d), doubtful: page.doubtful.map(d) };
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(o, null, 1)], { type: "application/json" })); a.download = "receipt.json"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
});
speak((navigator.language || "en").toLowerCase().startsWith("es") ? "es" : "en");
