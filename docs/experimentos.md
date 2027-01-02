# Experimentos

Qué hemos probado y qué dio, también cuando no funcionó. Cada párrafo se escribió al terminar su prueba, así que «aún no está en el paquete» o «recomendamos la 12» se refieren a ese día: hoy el modo rápido es many-ocr-19. El detalle y las fechas están en el [registro](REGISTRO.md).

Los nombres entre paréntesis son programas: `python tools/run.py` dice en qué carpeta está cada uno.

## Últimos

**Sin el corrector, entrenar más el lector grande sí ayuda.** 16 millones de líneas ganan 0,48 ± 0,06 puntos al lector grande de hoy, con dos semillas, y 0,31 ± 0,05 al control de 2 millones. Con él y sin corrector, el modo rápido lee 0,91 ± 0,08 puntos mejor que many-ocr-19 en la media de seis conjuntos de validación y tarda un 6 % menos (`alone.py`). Con el corrector detrás no había pasado. No hay versión nueva: falta el examen.

**En el modo rápido el corrector sobra; en el preciso, no.** Repetido con 422 fotos en las que nunca se había comparado, quitarlo gana 0,65 ± 0,16 y 0,67 ± 0,15 puntos con dos parejas de lectores, y ahorra un 7 % de tiempo. Cuesta 0,39 puntos en los importes de SROIE y en los de recibos estropeados. Un corrector nuevo no mejora a no tener ninguno, con difusión (+0,01 ± 0,05) ni sin ella (−0,03 ± 0,05) (`nofix.py`). En el modo preciso publicado sí ayuda: 0,45 ± 0,08 (`alone.py`). No hay versión nueva todavía.

**Sin su corrector, many-ocr lee algo mejor.** Dejar el voto de los dos lectores gana 0,47 ± 0,05 puntos de media a many-ocr-19 en validación, a cambio de unos 0,4 puntos en los importes de SROIE. Un corrector nuevo, entrenado sobre los lectores de hoy y con más fuentes, gana 0,51 ± 0,06: casi lo mismo. Con difusión o sin ella da igual, +0,03 ± 0,02 (`fixread.py`). No cambia nada hasta repetirlo con fotos y semillas nuevas (`nofix.py`, en marcha).

**El lector grande, entrenado tanto como el pequeño, no entra.** Con 16 millones de líneas gana 0,16 ± 0,07 y 0,30 ± 0,07 puntos de media en cinco conjuntos (pedíamos 0,3 con cada semilla) y pierde 0,31 en CORD. En recibos estropeados suma 0,80 ± 0,22 (`bigread.py`).

**La £ se aprende con una pieza aparte, sin tocar el lector.** Una red de 57.000 pesos junto al lector congelado lee 316 y 315 de 356 £ (many-ocr-19, ninguna), con 6 falsas en 423 fotos, y lo demás cambia como mucho 0,22 puntos a peor. Enseñar a todo el lector leía las mismas, pero con 11 falsas (el tope era 10) y −0,71 ± 0,30 en recibos estropeados. Falta el examen; no está en el paquete (`letters.py`, `side.py`).

**Promediar seis lectores lee peor que usar uno.** −1,52 ± 0,36 puntos en 210 fotos de WildReceipt; promediar sus pesos en una sola red, −1,43 ± 0,31. No colocan las letras en las mismas franjas. Se cierra sin entrenar (`crowd.py`). En marcha: letras que many-ocr no sabe escribir, como £ o à (`letters.py`).

**Dos lectores según la altura del renglón: no hacen daño, pero ayudan menos de lo pedido.** El de pocos píxeles lee solo los renglones de 12 píxeles o menos. +1,55 puntos en 423 fotos encogidas a 0,5× y 0,71× (pedíamos 2) y nada perdido en los cinco juegos a su tamaño. No entra y se cierra (`route.py`).

**Estudiar renglones de pocos píxeles ayuda en fotos pequeñas y cuesta en las demás.** +2,31 puntos de texto leído en 423 fotos encogidas a 0,5× y 0,71×, pero −1,05 ± 0,16 en WildReceipt y −1,16 ± 0,21 en CORD a su tamaño. No entra (`tiny.py`).

**many-ocr-19: la coma de los importes se cura con ejemplos.** El lector había estudiado 92 renglones reales con decimal con coma y unos 48.900 con punto. Decidir el signo sumando la evidencia de todo el ticket no ayuda (137 comas como punto en 68 tickets, frente a 134). Dibujar el rabito de la coma en 25.112 importes reales, sí: 25, frente a 143 del control. En el examen, 87 tickets de España, pasa de 38 a 4 y los importes ganan 3,86 ± 1,30 puntos. A cambio, en tickets de otros países que mezclan signos lee más puntos como coma: 56, antes 27 (`comma.py`, `comma_train.py`, `exam19.py`).

**SumoOCR tiny, el rival más parecido, lee peor y no es más lento.** −5,38 ± 0,29 puntos en palabras y −3,87 ± 0,49 en importes contra many-ocr-18, media de cinco juegos de validación; en 1 núcleo, mediana de 126 ms frente a 129. Los dos siguen en la frontera. En esa media PP-OCRv6 small nos gana por 0,63 ± 0,25 (`sumo.py`, [detalle](sumoocr.md)).

**Elegir las líneas difíciles no gana a quitar la mitad a ciegas.** +0,26 ± 0,14 en WildReceipt, con una semilla en −0,01 y la otra en +0,53; en los otros cuatro juegos, entre −0,05 y +0,15. Cuatro entrenamientos de 16 millones de líneas. Se cierra (`choose.py`).

**En fotos pequeñas falla el lector, no el detector.** Entrenar el detector con más tamaños suma 3,7 ± 0,7 puntos de texto encontrado a 0,35× (pedíamos 5). Ampliar más la foto antes de buscar suma 18,6 ± 2,1 sin entrenar y pasa a PP-OCRv6 small. Pero el texto bien leído no cambia (+0,1 ± 0,4), y small lee 8 puntos más. No entra ninguno de los dos (`sizes.py`, `enlarge.py`, `enlarge_text.py`).

**Un modelo de visión y lenguaje abierto no lee mejor nuestros recibos.** PaddleOCR-VL-1.6 queda a −3,25 ± 1,09 puntos de many-ocr-18 en la media de SROIE, CORD y las fotos de campo (validación). En 23 de 1.153 páginas repite texto sin parar; sin ellas la distancia es −1,96 ± 0,64 y en CORD 800 empata. En importes de CORD, PP-OCRv6 small nos gana por 2,65 ± 0,74: es el siguiente punto débil (`vlm.py`, [detalle](modelo-grande.md)).

**El modo rápido entero sin textos de Wikipedia empata, menos en CORD.** +0,1 ± 0,4 en WildReceipt y +0,2 ± 0,4 en recibos estropeados, pero −1,7 ± 0,3 en CORD (validación, dos entrenamientos por lado). Casi toda esa pérdida son recibos derechos que el programa gira por error. No hay versión nueva (`stack.py`, `turned.py`).

**En recibos más variados la distancia crece.** Medido con la 12: en 472 fotos de WildReceipt, el modo rápido encuentra el 79,2 % de los textos anotados y PP-OCRv6 small el 86,0 % (6,9 ± 0,6 puntos más). PP-OCRv6 tiny queda en 78,4 %. La diferencia está en leer, no en encontrar los renglones: el lector explica 6,5 ± 0,5 puntos y el detector 1,0 ± 0,3 (`gapwhy.py`, 423 fotos). Con textos, letras y fotos nuevas, un lector pequeño en pruebas sube 1,1 ± 0,2 en esas 423; aún no está en el paquete. Con él y el lector grande reentrenado, el modo rápido gana 1,2 ± 0,3 en CORD (validación), pero pierde 0,6 ± 0,3 en recibos estropeados, y por eso no se publica. Con un lector que además ve la línea entera (`globalread.py`) gana 0,7 ± 0,2 en 844 fotos nunca usadas para elegir. Es many-ocr-17, que fue al examen y no pasó el listón en CORD (+0,5 ± 0,6) y no se publicó.

**Le faltaba entrenamiento.** El mismo lector, con ocho pasadas en lugar de una, sube 3,3 ± 0,3 puntos en 423 fotos de WildReceipt y mejora en las otras cuatro pruebas de validación. Es una sola semilla y aún no está en el paquete (`v52_prep.py`).

**Más horas ayudan, con un tope.** Con 28 millones de líneas en lugar de 3,5, sube otros 1,4 ± 0,3 puntos en las mismas fotos. Desde los 12 millones ya no sube con claridad. También es una sola semilla (`long.py`).

**Más fotos no pasan el listón.** Con 6.024 fotos de recibos más, tickets portugueses y 400.000 líneas dibujadas, a igual entrenamiento, +0,6 ± 0,3 con una semilla y −0,2 ± 0,3 con otra; pedíamos 3 errores típicos (`big.py`, `whole.py`).

**Exigir la misma lectura en dos copias de cada línea no ayuda.** −5,3 ± 0,3 en WildReceipt (validación, una semilla), casi todo porque el lector duda más y el corte de confianza le quita líneas; a igual proporción de líneas, −0,6 ± 0,2 (`long.py --twin`, `samekeep.py`).

**many-ocr-18: esas horas, en el examen.** El lector de 16 millones de líneas saca 92,7 de F1 en páginas de SROIE y 84,7 en CORD (PP-OCRv6 small: 88,1 y 84,6). En recibos estropeados gana a PP-OCRv6 small por 1,8 ± 0,4, donde la 16 perdía por 2,6. Desde el 30-12 es el modo rápido del paquete: +2,3 ± 0,3 sobre la 12 en las 193 fotos de arriba, en el mismo tiempo (`exam18.py`, `worn18.py`, `pack18.py`).

**Estudiar antes fotos sin etiqueta (JEPA) no ayuda.** Con el mismo tiempo de tarjeta, −0,5 ± 0,2 en WildReceipt (validación, dos nacimientos) contra gastarlo todo en líneas con etiqueta (`jepa.py`).

**En un país nuevo, también.** En 3.000 recortes de tickets turcos que nunca había visto, many-ocr-12 lee sin errores el 76,0 % y PP-OCRv6 small el 87,9 %. Casi la mitad de nuestros fallos son solo de signos, sobre todo la coma decimal leída como punto. Un lector que estudia tickets de ese país sube 12,4 ± 0,8 puntos ahí, pero en otras fotos solo 0,3 ± 0,2: no hay versión nueva (`turk.py`).

**Y se aprende con pocos tickets.** Estudiar unos 50 tickets turcos sube 10,1 ± 0,9 puntos en otros tickets turcos; con 200 no se nota más. En las otras fotos no cambia casi nada. PP-OCRv6 small sigue 3,3 ± 1,2 puntos por delante ahí, sin haberlos estudiado (`few.py`).

**En menos de un minuto de tarjeta gráfica, con un precio.** Partiendo del lector ya entrenado, 50 tickets turcos y un repaso de líneas antiguas suben 11,3 ± 0,9 puntos en tickets turcos nuevos, pero quitan 0,7 ± 0,2 en otras fotos. Sin el repaso sube 12,9 ± 1,0 y olvida el resto (−12,2 ± 0,5). Aprendiendo tres veces más despacio conserva +10,8 ± 0,8 y en WildReceipt la pérdida queda dentro del error (−0,2 ± 0,2), aunque baja 0,6 ± 0,2 en recibos estropeados. Falta repetirlo con otros tickets. No hay versión nueva (`quick.py`).

## Anteriores

**Lo último que no funcionó:** una segunda mirada que recuerda la primera. Leyendo sola supera al lector grande, pero al votar con el pequeño aporta menos que él.

**Corrección:** publicamos que la difusión entre los dos lectores empataba con su control y se abandonaba. La máscara tapaba cerca del 80 % de la línea en vez de solo los desacuerdos, así que aquella prueba no valía.

Repetida con la máscara corregida, la difusión entre los dos lectores empata con su control, también como juez.

**El recibo entero no ayuda por ahora:** corregir viendo todas las líneas no supera a ver una sola. Con todo el recibo, la difusión sí gana en CORD a la misma red sin difusión (+1,4 ± 0,5 en validación), pero parte de más abajo.

Un mando que regula cuánto pesa el resto del recibo tampoco ayuda: subirlo empeora CORD. Esta idea se abandona.

Enseñar al lector trozos de los renglones vecinos sube CORD 2,8 ± 0,6 puntos en líneas recortadas (validación); en páginas, con el recorte ceñido que usamos, la ventaja no se distingue del ruido. Volver a recortar el renglón desde la página cuando hay duda no mejora.

Entrenar con fotos reales de recibos (CORU), con una pérdida que ignora los espacios porque sus etiquetas no los traen bien, sube las líneas de CORD de 64,7 % a 70,7 % en el lector pequeño (validación, dos semillas) y baja SROIE casi un punto. Está en many-ocr-09.

Con el corrector reentrenado sobre esos lectores, las líneas de CORD suben unos 7 puntos en validación, pero en 100 páginas de validación empataban con many-ocr-08. Con 800 recibos de validación la mejora sí se ve: +1,7 ± 0,2.

El fallo de signos más repetido es la coma de miles: el lector pequeño lee como punto el 26 %, porque la impresora térmica le dibuja un rabito muy corto.

Entrenar con líneas que imitan esa coma (`thermal.py`) baja el fallo al 19 % y sube CORD 1,35 ± 0,51 puntos en líneas sobre su control (validación, dos semillas).

Entrenar al lector con los recortes que hace nuestro detector (`pboxes.py`) suma 0,6 ± 0,1 puntos en páginas de CORD (validación) frente a los mismos renglones recortados por la etiqueta.

Nuestro recorte se come el rabito de la coma. Entrenar al lector con el pie del renglón entero baja las comas leídas como punto de 499 a 331, pero el total empata (+0,2 ± 0,2). Lo que sí funciona es juntar los dos recortes: es many-ocr-10.

Sumar al jurado un miembro con el recorte contrario lo empeora, y llamarlo menos veces cuesta acierto. Decidir letra a letra entre las cuatro lecturas gana +0,27 ± 0,06 en validación de CORD, sin entrenar nada; está en many-ocr-11.

Una red con difusión que ve las cuatro lecturas y decide donde chocan (`juror.py`) no gana a la misma red sin difusión, y las dos empeoran CORD frente a ese voto sin red.

Que un lector estudie lo que falla su compañero del jurado (`train3.py --boost`) no cambia el jurado: −0,01 ± 0,06.

Dibujar sombras, arrugas, dobleces y letras estrechas o anchas línea a línea (`scene.py`) no ayuda: −0,02 ± 0,09 en páginas de CORD (validación, tres semillas).

Hacerlo con el recibo entero, doblado en tres dimensiones, fotografiado y recortado por nuestro detector (`fold.py`), sí ayuda a un lector suelto: +0,44 ± 0,09 contra las mismas palabras de la hoja plana (validación, tres semillas). Con corrector o jurado detrás la mejora no se distingue del ruido (+0,16 ± 0,15 en el jurado completo, +0,18 ± 0,21 en el lector rápido), así que no está en ninguna versión.

La suma del recibo sirve para decidir cifras dudosas del jurado (`balance.py`): +0,069 ± 0,020 sobre many-ocr-11 en validación, y nada si se usan los importes de otro recibo. Todavía no está en ninguna versión.

Las etiquetas que pone nuestro jurado a 2.412 fotos reales (`wild.py`) enseñan lo mismo que las de un solo lector, y lo que suman no se distingue del ruido con tres semillas (+0,09 ± 0,07).

Castigar al lector cuando prefiere el separador equivocado (`train3.py --foil sep`) no mejora sobre el mismo castigo con una cifra cambiada: −0,05 ± 0,09.

Volver a mirar cada coma o punto entre cifras con una red mínima (`eye.py`) suma 0,91 ± 0,13 en páginas de CORD en validación, pero el examen no lo confirma: +0,50 ± 0,29 en la versión 14 y +0,15 ± 0,23 en la 15, que es la 11 con el mismo ojo. En CORD gana lo mismo que dar siempre ventaja a la coma; en SROIE estropea menos.

La coma no se pierde por resolución: la misma red la distingue igual a 32 píxeles que en la foto original (`sign_eye.py`).

Usar las letras claras de un recibo como molde de las dudosas (`glyph.py`) supera a usar las de otro recibo (+0,26 ± 0,11), pero con una fuerza fija no mejora la lectura (+0,09 ± 0,13).

Que una red mínima aprenda cuándo fiarse de esos moldes (`glyph_fit.py`) tampoco ayuda: −0,03 ± 0,08 en CORD. Se cierra.

Enseñar comas de fotos reales a la red que las vuelve a mirar (`eye_real.py`) hace que las distinga mejor, pero baja el F1 de páginas de CORD 0,12 ± 0,04 en validación. Se cierra.

**PP-OCRv6 small corrige las etiquetas de nuestro jurado** (`outside.py`): +0,08 ± 0,07 en 800 recibos de CORD. No llega al margen que fijamos y se cierra.

**Elegir en cada recibo el ancho al que se leen las letras** (`adapt.py`), sin entrenar: −2,2 ± 0,3 en CORD y −0,2 ± 0,4 en la mitad reservada de las fotos nuevas. La certeza del lector no sabe elegir el ancho. Se cierra.

**Lectores que estudian fotos movidas, borrosas y con pocos píxeles** (`shake.py`): +6,8 ± 0,9 puntos en fotos movidas y +2,1 ± 0,3 en el conjunto de fotos estropeadas. A cambio pierden 0,5 ± 0,2 en CORD y 0,4 ± 0,2 en SROIE, más de lo que admitía el margen escrito antes de mirar. No entran solos en el paquete; como segunda pareja del jurado, sí: es many-ocr-16.

**Una impresora térmica simulada punto a punto** (`printer.py`): −0,21 ± 0,14 en CORD contra los mismos textos con letra normal, y −0,32 ± 0,07 en los tickets españoles generados. En el único ticket real acierta algún importe más, pero un ticket no decide. No entra.

**Mezclar los pesos viejos con un 75 % de los que estudiaron fotos movidas** (`blend.py`): parecía ganar 1,5 puntos en fotos estropeadas, pero con semillas nuevas queda en +0,8 ± 0,6 en el modo rápido y no pasa el listón. Se cierra.

**Deshacer el movimiento o el desenfoque de la foto antes de leerla** (`move2.py`, `move3.py`, `realshake.py`): una red pequeña mide en toda la página qué le pasó a la foto. En recibos movidos por nosotros suma 9,1 ± 1,0 puntos, pero en 48 fotos reales que cree movidas la mejora no se distingue del ruido (+0,9 ± 1,0). En 43 reales desenfocadas sí ayuda: +1,6 ± 0,6. Cuesta 86 ms más en todas las páginas, así que no está en ninguna versión.

**Difusión que vuelve a dibujar la letra pequeña antes de leerla** (`lens.py`): −4,4 ± 0,5 puntos contra la misma red sin difusión, y esa red tampoco mejora a no tocar la foto. Se cierra.

**Estudiar las líneas que el propio lector falla** (`hard.py`): +0,1 ± 0,1 en WildReceipt contra el mismo número de líneas al azar. No entra.

**Un lector que se ajusta a cada recibo antes de leerlo** (`norm_page.py`), sin entrenar: +2,9 ± 0,8 en fotos movidas, pero −0,7 ± 0,2 en las fotos nuevas tal cual. No entra.
