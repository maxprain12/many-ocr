# Hoja de ruta

El criterio es siempre el mismo: acierto, milisegundos en un núcleo y segundos de entrenamiento.

## Modelo
- [ ] Refinador de difusión sobre el lector de many-ocr-03, contra su control sin difusión
- [ ] Líneas sintéticas de recibo: coma de miles, texto espaciado, fotos con poco contraste
- [ ] INT8
- [ ] Repetir con varias semillas

## Entrenamiento
- [ ] Comparar a igual tiempo, no a igual número de pasadas
- [ ] Destilar de un lector más grande

## Rivales
- [x] Tesseract 5, PP-OCRv5 y v6
- [x] OCRia-nano-1.5 (LlamaIndex), lector de líneas
- [ ] Página completa: LiteParse con OCRia-nano-1.5
- [ ] Modelos de visión y lenguaje abiertos: OCRia-1, LightOnOCR-3, PaddleOCR-VL, Chandra 2
- [ ] Reducto (r-1 y r-1-mini)

Los modelos grandes y las API leen páginas enteras, a menudo en GPU o en la nube. Se compararán en acierto, tiempo y coste por página, nunca mezclados en la gráfica de un núcleo. Eso exige que many-ocr sepa antes encontrar las líneas.
