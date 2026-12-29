# Hoja de ruta

El criterio es siempre el mismo: acierto, milisegundos en un núcleo y segundos de entrenamiento.

## Modelo
- [ ] Refinador de difusión sobre el lector de many-ocr-03, contra su control sin difusión
- [x] Líneas sintéticas de recibo: CORD sube de 49,6 % a 62,5 % en el examen (many-ocr-04)
- [x] Difusión como maestra: solo al entrenar, gratis al leer. No mejora a su control
- [x] Símbolos compuestos: «,000», «00» o «ll» como una sola clase. No mejoran
- [x] Segunda mirada, más ancha, solo si duda: CORD sube de 62,5 % a 67,5 % (many-ocr-05)
- [x] Difusión entre dos miradas: tapar solo donde las dos lecturas no coinciden. Empata con su control sin difusión
- [x] Cascada: el lector grande solo lee lo que el pequeño duda. SROIE sube de 81,4 % a 82,3 % en el examen (many-ocr-06)
- [x] Puerta aprendida: llamar al grande solo cuando es probable que lo arregle. No mejora en recibos
- [ ] Lectura elástica: primero a 16 px de alto, y a 32 px solo lo dudoso
- [x] Difusión entre los dos lectores, repetida con la máscara corregida: empata con su control
- [x] Difusión como juez entre las dos lecturas: empata con su control
- [x] Corrector de letras dudosas, línea a línea: SROIE sube de 83,4 % a 85,4 % y CORD de 69,8 % a 72,1 % en el examen (many-ocr-08)
- [x] Difusión con el recibo entero: gana a su control en CORD, pero no a ver una sola línea
- [x] Que el corrector no empeore las líneas que no son recibos: recupera 2,3 puntos en validación, a cambio de algo de SROIE
- [x] Contexto con mando: regular cuánto influye el resto del recibo. Subirlo empeora CORD; idea abandonada
- [x] Páginas enteras con detector propio: primer examen, F1 87,9 en SROIE y 82,6 en CORD, unos 0,2 s por página (many-ocr-09)
- [x] Renglones pegados: que el lector ignore trozos de los vecinos. Mejora CORD en líneas recortadas; en páginas, con recorte ceñido, no se distingue del ruido
- [x] Segunda mirada que vuelve a recortar desde la página. No mejora
- [x] Corrector reentrenado sobre los lectores que conocen a los vecinos. Mejora CORD en líneas; en páginas empata con many-ocr-08
- [x] Corrector sobre los lectores entrenados con fotos reales: unos 7 puntos más en líneas de CORD; en páginas empata con many-ocr-08
- [x] Exigir más certeza a los trozos de una o dos letras. No gana a un corte único
- [x] Un solo separador de miles por recibo, decidido por toda la página: suma poco, dentro del ruido
- [x] Decidir letra a letra entre los dos lectores: mejora en validación (many-ocr-07)
- [x] Difusión que parte de la primera lectura, tapada por orden de duda. No gana a su control
- [x] Una segunda mirada que aprovecha lo que ya calculó la primera. Sola supera al grande; votando, no
- [x] INT8 en los lectores: una cuarta parte menos de tiempo por página, mismo acierto (many-ocr-11). En el detector va más lento
- [ ] Repetir con varias semillas

## Entrenamiento
- [x] Estudiar fotos movidas, borrosas y pequeñas: +2,1 en fotos estropeadas, pero −0,5 en CORD. No entra
- [x] Impresora térmica simulada punto a punto. No gana a la letra normal
- [x] Mezclar pesos viejos y nuevos al 75 %. Con otras semillas no se confirma
- [x] Lectores que estudiaron fotos movidas, solo como segunda opinión: +0,46 en recibos estropeados del examen (many-ocr-16)
- [x] Deshacer el movimiento de la foto midiéndolo en toda la página: +9,1 en fotos movidas por nosotros, en validación
- [x] Lo mismo con el desenfoque: +2,7 en fotos desenfocadas por nosotros
- [ ] Medir el desenfoque más barato (hoy, 86 ms por página) antes de meterlo en el paquete
- [x] Comprobarlo con fotos reales: el desenfoque ayuda (+1,6 ± 0,6 en 43 fotos), el movimiento no se ve (+0,9 ± 1,0 en 48)
- [x] Separar encontrar y leer en los 6,9 puntos que nos saca PP-OCRv6 small en WildReceipt: 6,5 son del lector y 1,0 del detector
- [x] Lector que estudia con 1.889 archivos de letra abiertos en vez de 105 (`gfonts.py`): +0,2 ± 0,2 contra los mismos textos con las de siempre, no se distingue
- [x] Textos y letras nuevas más fotos de CORU sin etiquetar: +1,1 ± 0,2 en WildReceipt para el lector pequeño. Falta confirmarlo en otras fotos
- [x] Estudiar las líneas que el propio lector falla, contra el mismo número al azar (`hard.py`): +0,1 ± 0,1, no entra
- [x] El lector grande con esos mismos datos: +1,0 ± 0,2. El modo rápido con los dos pierde 0,6 en recibos estropeados y no se publica
- [x] Lector que ve la línea entera, con atención, contra bloques normales que tardan lo mismo (`globalread.py`): +0,7 ± 0,2 en WildReceipt
- [x] Importes del lector con atención en CORD (`amounts_why.py`): la caída contra la 12 venía de 79 recibos; contra el mismo modo sin atención sí pierde algo en cifras
- [x] Confirmar el modo rápido nuevo en 844 fotos no usadas para elegir: +0,72 ± 0,19
- [x] Examen de ese modo rápido (many-ocr-17): CORD +0,5 ± 0,6, no sustituye a la 12
- [x] Lector con atención que mira la línea entera solo donde duda: +0,39 ± 0,22 en importes con miles, no llega al listón, se cierra (`v46_prep.py`)
- [x] Entrenar con tickets turcos reales: +12,4 ± 0,8 en tickets turcos nuevos, +0,26 ± 0,16 en WildReceipt, no llega al listón (`turk.py`)
- [ ] Cuántos tickets reales hacen falta para aprender un país: 10, 50 o 200 (`few.py`, en marcha)
- [x] Difusión como maestra del lector que ve la línea entera, solo al entrenar: −0,06 ± 0,11 contra su control, se cierra (`v45_prep.py`)
- [x] Leer varios renglones a la vez en un núcleo: ahorra entre un 8 y un 15 % en el mejor caso, no compensa (`batch_ms.py`)
- [x] Estropear también las líneas nuevas: +0,37 ± 0,17 en recibos estropeados, no llega al listón (`textocr.py`)
- [x] Entrenar con fotos corrientes de TextOCR (CC BY 4.0): −0,95 ± 0,18 contra su control, se cierra (`textocr.py`)
- [ ] Añadir £ y otros signos al alfabeto
- [x] Difusión que redibuja la letra pequeña con ayuda del resto de la página: empeora 4,4 puntos, se cierra
- [x] Estudiar lo estropeado con el lector publicado de guía. No aporta
- [x] Ajustar a cada recibo las estadísticas internas del lector, sin entrenar: ayuda en movidas y resta en el resto. No entra
- [x] Tipografías inventadas mezclando dos fuentes. No mejoran
- [x] Lector más grande con líneas de recibo: mejora con dos semillas
- [ ] Comparar a igual tiempo, no a igual número de pasadas
- [x] Destilar de un lector más grande. No gana a entrenar el pequeño más tiempo
- [x] Pequeño con 10 pasadas: mejora con dos semillas (many-ocr-07)
- [x] Fotos reales de recibos (CORU): CORD sube en validación
- [x] Pérdida ciega a los espacios en esas fotos: CORD sube unos 3 puntos más en validación
- [x] Comas de impresora térmica, con el rabito corto: CORD +1,35 ± 0,51 en líneas (validación); en páginas, dentro del ruido
- [x] Entrenar al lector con los recortes de nuestro propio detector: +0,59 ± 0,12 en páginas de CORD (800 recibos de validación)
- [x] Recorte que no corta el pie de la coma, con el lector entrenado para él: menos comas mal leídas, mismo total
- [x] Jurado: dos recortes, dos lecturas más si discrepan, y la discrepancia como duda. CORD sube de 82,6 a 84,9 en el examen de páginas (many-ocr-10)
- [x] Qué miembro sumar al jurado: el recorte contrario empeora; otra semilla, +0,20 ± 0,10, sin confirmar
- [x] Aligerar el jurado llamándolo menos: siempre pierde acierto
- [x] Votar letra a letra entre las cuatro lecturas: +0,27 ± 0,06 en validación (many-ocr-11)
- [x] Difusión que ve las cuatro lecturas y decide donde chocan. No gana a su control, y las dos redes empeoran CORD
- [x] Lectores que estudian lo que falla su compañero del jurado: el jurado no cambia (−0,01 ± 0,06)
- [x] Sombras, manchas, dobleces y letras estrechas o anchas dibujadas línea a línea: no ayudan (−0,02 ± 0,09)
- [x] Recibos sintéticos enteros, doblados, fotografiados y recortados por nuestro detector: +0,44 ± 0,09 en un lector suelto (validación)
- [x] Lo mismo en el jurado completo y en el lector rápido, con correctores nuevos: +0,16 ± 0,15 y +0,18 ± 0,21, no llega a versión
- [x] Escaneos reales de SROIE por la misma cámara, con pliegues: −0,15 ± 0,08, no ayuda
- [x] Usar la suma del recibo para decidir las cifras dudosas del jurado: +0,080 ± 0,023 en validación
- [x] La misma regla sobre many-ocr-11: +0,069 ± 0,020 en CORD y sin cambios en SROIE (validación); irá en la próxima versión del jurado
- [x] Fotos reales sin transcribir, etiquetadas por nuestro jurado: el examen no confirma la mejora (many-ocr-13)
- [x] La coma leída como punto: castigar la errata frente a la etiqueta no ayuda (−0,05 ± 0,09 contra su control)
- [x] Una red mínima que vuelve a mirar cada coma: +0,91 ± 0,13 en validación; el examen no lo confirma (many-ocr-14 y 15)
- [x] ¿Se pierde la coma a 32 píxeles? No: se distingue igual que en la foto original
- [x] Las letras claras del recibo como molde de las dudosas, con fuerza fija: el recibo enseña algo, pero la lectura no mejora
- [x] Lo mismo, aprendiendo cuándo fiarse del molde: −0,03 ± 0,08, se cierra
- [x] Comas de fotos reales, sin CORD, para la red que las vuelve a mirar: −0,12 ± 0,04, se cierra
- [x] Un segundo profesor (PP-OCRv6 small) corrige las etiquetas de nuestro jurado en fotos sin etiquetar: +0,08 ± 0,07, se cierra
- [x] Paquete instalable con los pesos y un comando
- [x] Prueba de campo con fotos nunca vistas
- [x] Elegir en cada recibo el ancho al que se leen las letras: −2,2 ± 0,3 en CORD, se cierra
- [ ] Letra térmica estrecha: la M se lee V y la coma fina se pierde
- [ ] Prueba con al menos 50 tickets españoles reales
- [x] many-ocr-09 en INT8: mismo acierto, 2,1 ms por línea y 150 ms por página (many-ocr-12)
- [ ] Aligerar lo que no son lectores: detector, correctores y recortes
- [ ] Generador que fabrica más líneas del tipo que más falla

## Rivales
- [x] Tesseract 5, PP-OCRv5 y v6
- [x] OCRia-nano-1.5 (LlamaIndex), lector de líneas
- [x] OCRia-nano-1.5 sobre los renglones de nuestro detector (validación): lee mejor las fotos de CORD
- [ ] Página completa: LiteParse con OCRia-nano-1.5, con su propio detector
- [ ] Modelos de visión y lenguaje abiertos: OCRia-1, LightOnOCR-3, PaddleOCR-VL, Chandra 2
- [ ] Reducto (r-1 y r-1-mini)

Los modelos grandes y las API leen páginas enteras, a menudo en GPU o en la nube. Se compararán en acierto, tiempo y coste por página, nunca mezclados en la gráfica de un núcleo. Eso exige que many-ocr sepa antes encontrar las líneas.
