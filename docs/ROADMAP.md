# Hoja de ruta

El criterio es siempre el mismo: acierto, milisegundos en un núcleo y segundos de entrenamiento.

## Modelo
- [ ] Refinador de difusión sobre el lector de many-ocr-03, contra su control sin difusión
- [x] Líneas sintéticas de recibo: CORD sube de 49,6 % a 62,5 % en el examen (many-ocr-04)
- [x] Difusión como maestra: solo al entrenar, gratis al leer. No mejora a su control
- [ ] Símbolos compuestos: «,000», «00» o «ll» como una sola clase (en marcha)
- [ ] Lectura elástica: primero a 16 px de alto, y a 32 px solo lo dudoso
- [ ] Cabeza de difusión preentrenada solo con texto
- [ ] INT8
- [ ] Repetir con varias semillas

## Entrenamiento
- [ ] Comparar a igual tiempo, no a igual número de pasadas
- [ ] Destilar de un lector más grande
- [ ] Generador que fabrica más líneas del tipo que más falla

## Rivales
- [x] Tesseract 5, PP-OCRv5 y v6
- [x] OCRia-nano-1.5 (LlamaIndex), lector de líneas
- [ ] Página completa: LiteParse con OCRia-nano-1.5
- [ ] Modelos de visión y lenguaje abiertos: OCRia-1, LightOnOCR-3, PaddleOCR-VL, Chandra 2
- [ ] Reducto (r-1 y r-1-mini)

Los modelos grandes y las API leen páginas enteras, a menudo en GPU o en la nube. Se compararán en acierto, tiempo y coste por página, nunca mezclados en la gráfica de un núcleo. Eso exige que many-ocr sepa antes encontrar las líneas.
