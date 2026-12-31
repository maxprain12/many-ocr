// What the page says. English is the text of index.html; this file has the Spanish of it and the messages of both.
export const ES = {
  skip: "Ir al lector", n1: "Lector", n2: "Qué obtienes", n3: "Resultados", n4: "En tu código",
  h1a: "Convierte tickets en datos.", h1b: "Nada sale de tu navegador.", lead: "many-ocr lee una foto o un PDF y lo reconstruye junto al original: el texto en su sitio, las tablas, las imágenes y un Markdown preparado para la IA.",
  choose: "Elegir una foto o un PDF", use: "Usarlo en Python", try: "Prueba con", s1: "Café de Madrid", s2: "Supermercado", s3: "Factura en PDF",
  tab1: "Gemelo digital", tab2: "Datos", zip: "Todo (.zip)", drop: "Suéltalo aquí", report: "Cuéntanos qué ha leído mal",
  o0a: "Una lectura,", o0b: "cuatro formas de usarla.",
  o1: "El gemelo conserva la forma", o1p: "Cada línea vuelve a donde estaba impresa, recta y nítida. Toca una línea en un lado y se ilumina en el otro: así compruebas una cifra de un vistazo.",
  o2: "Las tablas vuelven a ser tablas", o2p: "Cada artículo recupera su cantidad, su precio y su importe, aunque el ticket los reparta en dos líneas. Después se rehacen las sumas: si cuadran con el total, es muy buena señal de que las cifras se han leído bien.",
  o3: "Las imágenes se recortan", o3p: "Los logotipos, sellos y códigos se guardan como imágenes. Si hay un código QR, también se lee su contenido.",
  o4: "Un Markdown que la IA entiende", o4p: "Arriba van la tienda, la fecha, el NIF y el total; después, el texto y las tablas en orden. Las líneas dudosas salen en una lista, para que el asistente sepa qué revisar.",
  q: "Cant.", i: "Artículo", p: "Precio", a: "Importe",
  r0a: "Medido con tickets reales,", r0b: "también donde pierde.", r1: "Lectura", rw: "Palabras acertadas (F1)", ra: "Tickets escaneados", rb: "Fotos de tickets (CORD)", rc: "Fotos de campo", rd: "Segundos por página, en Python y un núcleo",
  r2: "Estructura", r2h: "Encontrado y correcto", r2n: "Tickets no usados para escribir las reglas", r2a: "Total", r2b: "Fecha", r2c: "Emisor", r2d: "Artículos con su precio",
  rn: "Las fotos pequeñas o lejanas son su punto débil, y está hecho para tickets impresos: espera menos en documentos largos y nada con letra a mano. En el navegador tarda alrededor de un segundo por ticket en un ordenador de sobremesa. Comprueba siempre los importes.", rl: "Todos los resultados",
  c0a: "El mismo lector,", c0b: "en tu propio programa.", cp: "El paquete de Python lee fotos con un solo núcleo del procesador, sin tarjeta gráfica ni conexión. Ocupa 20 MB y es libre (MIT). El gemelo, las tablas y el Markdown de momento solo están en esta página; su código está abierto en el mismo repositorio.",
  fp: "many-ocr es un proyecto abierto de Many Agents. Tus archivos se leen en esta pestaña y no se envían a ningún sitio; la primera visita descarga el lector, unos 13 MB.",
  credits: "Fotos de prueba:", credits2: "La factura en PDF es inventada. Hecho con",
};
export const LABEL = {
  en: { theme: "Light or dark", prev: "Previous page", next: "Next page", tabs: "Output" }, es: { theme: "Claro u oscuro", prev: "Página anterior", next: "Página siguiente", tabs: "Resultado" },
};
export const SAY = {
  en: {
    loading: p => `Downloading the reader: ${p} %`, ready: "Ready", example: "An example, already read. Choose your own file.", wait: p => `Your file is waiting for the reader: ${p} %`, look: "Looking for the lines…", line: (i, n) => `Reading line ${i} of ${n}`, on: (p, n) => `Page ${p} of ${n}. `, opening: "Opening the PDF…",
    empty: "It found no text. Try a closer photo, with the receipt filling the frame.", bad: "This browser cannot open that file. Try a JPG, a PNG or a PDF.", locked: "This PDF has a password. Save a copy without it and try again.", broken: "The reader did not load. Check the connection and reload the page.", failed: "The reading stopped halfway. Try a smaller file.", copied: "Copied", nothing: "There is no table here",
    done: (n, s, p) => `${n} lines in ${s} s${p > 1 ? `, ${p} pages` : ""}.`, turned: d => ` The photo was turned ${d}°.`, left: n => ` ${n === 1 ? "One piece was" : n + " pieces were"} too unclear: the twin shows ${n === 1 ? "it" : "them"} faded and the data leaves ${n === 1 ? "it" : "them"} out.`, low: " The lines in amber are the ones it is least sure of.",
    page: (p, n) => `${p} of ${n}`, fields: "What it says", items: "Items", table: "Table", pics: "Pictures", unread: "Too unclear to trust", unsure: "Not sure: check it", none: "The twin will appear here.", nofields: "It found no shop, date or total here.",
    merchant: "Issued by", tax_id: "Tax number", number: "Number", date: "Date", time: "Time", subtotal: "Subtotal", tax: "Tax", total: "Total", payment: "Paid with", card: "Card", cash: "Cash", picture: "Picture", qr: "QR code",
    sum: (ok, a, b) => ok ? `The items add up to ${a}, as printed.` : `The items add up to ${a}, but the receipt says ${b}. A line may be missing or misread.`, change: (ok, a, b) => ok ? `Cash minus change is ${a}, the same as the total.` : `Cash minus change is ${a}, but the total says ${b}.`, qrt: (ok, a, b) => ok ? `The QR code gives the same total, ${b}.` : `The QR code says ${b}, but the text says ${a}.`,
    copy: { twin: "Copy text", doc: "Copy table", md: "Copy Markdown", json: "Copy JSON" }, save: { twin: "Download twin (SVG)", doc: "Download table (CSV)", md: "Download .md", json: "Download .json" },
    issue: f => `What did it get wrong? (Please leave out private data)\n\n\nWhat is the document like? (shop type, country, crumpled, dark...)\n\n\n---\n${f}`,
  },
  es: {
    loading: p => `Descargando el lector: ${p} %`, ready: "Listo", example: "Un ejemplo, ya leído. Elige tu propio archivo.", wait: p => `Tu archivo espera al lector: ${p} %`, look: "Buscando las líneas…", line: (i, n) => `Leyendo la línea ${i} de ${n}`, on: (p, n) => `Página ${p} de ${n}. `, opening: "Abriendo el PDF…",
    empty: "No ha encontrado texto. Prueba con una foto más cercana, con el ticket llenando la imagen.", bad: "Este navegador no puede abrir ese archivo. Prueba con un JPG, un PNG o un PDF.", locked: "Este PDF tiene contraseña. Guarda una copia sin ella y vuelve a probar.", broken: "El lector no se ha cargado. Comprueba la conexión y recarga la página.", failed: "La lectura se ha parado a medias. Prueba con un archivo más pequeño.", copied: "Copiado", nothing: "Aquí no hay ninguna tabla",
    done: (n, s, p) => `${n} líneas en ${s} s${p > 1 ? `, ${p} páginas` : ""}.`, turned: d => ` Ha girado la foto ${d}°.`, left: n => n === 1 ? " Hay un trozo demasiado dudoso: el gemelo lo muestra atenuado y los datos no lo incluyen." : ` Hay ${n} trozos demasiado dudosos: el gemelo los muestra atenuados y los datos no los incluyen.`, low: " Las líneas en ámbar son las que menos claras tiene.",
    page: (p, n) => `${p} de ${n}`, fields: "Lo que dice", items: "Artículos", table: "Tabla", pics: "Imágenes", unread: "Demasiado dudoso para fiarse", unsure: "No está seguro: compruébalo", none: "El gemelo aparecerá aquí.", nofields: "Aquí no ha encontrado tienda, fecha ni total.",
    merchant: "Emisor", tax_id: "NIF", number: "Número", date: "Fecha", time: "Hora", subtotal: "Subtotal", tax: "Impuesto", total: "Total", payment: "Pago", card: "Tarjeta", cash: "Efectivo", picture: "Imagen", qr: "Código QR",
    sum: (ok, a, b) => ok ? `Los artículos suman ${a}, como está impreso.` : `Los artículos suman ${a}, pero el ticket dice ${b}. Puede faltar una línea o haberse leído mal.`, change: (ok, a, b) => ok ? `Lo entregado menos el cambio da ${a}, igual que el total.` : `Lo entregado menos el cambio da ${a}, pero el total dice ${b}.`, qrt: (ok, a, b) => ok ? `El código QR da el mismo total, ${b}.` : `El código QR dice ${b}, pero el texto dice ${a}.`,
    copy: { twin: "Copiar texto", doc: "Copiar tabla", md: "Copiar Markdown", json: "Copiar JSON" }, save: { twin: "Descargar gemelo (SVG)", doc: "Descargar tabla (CSV)", md: "Descargar .md", json: "Descargar .json" },
    issue: f => `¿Qué ha leído mal? (Sin datos privados, por favor)\n\n\n¿Cómo es el documento? (tipo de tienda, país, arrugado, oscuro...)\n\n\n---\n${f}`,
  },
};
