# many-ocr

OCR de líneas diseñado para **un solo núcleo de CPU**: un lector pequeño lee la línea de una pasada y un modelo de difusión vuelve a mirar solo donde duda. Buscamos la mejor relación entre acierto, velocidad y coste de entrenamiento, y publicamos también lo que no funciona.

*English: a one-CPU-core text-line OCR experiment (tiny CTC reader + masked-diffusion re-look on doubtful spots). Everything is measured on the same lines, including the negative results.*

## Usarlo

```
pip install "git+https://github.com/maxprain12/many-ocr"
many-ocr ticket.jpg                      # rápido: many-ocr-18
many-ocr ticket.jpg --accurate           # cuatro lectores y voto: many-ocr-16
many-ocr ticket.jpg --decimal ,          # tickets con coma decimal, como los españoles
many-ocr carpeta --json --out salida     # texto, confianza y posición de cada renglón
```

```python
import many_ocr
print(many_ocr.read("ticket.jpg").text)
```

Python 3.10 o posterior, sin GPU, sin PyTorch y sin conexión al leer. Los modelos van dentro (20 MB).

**Qué esperar.** En 193 fotos de tickets con las que no hemos entrenado, el modo rápido (many-ocr-18) consigue 89,6 de F1 en palabras y PP-OCRv6 small 90,1 (0,5 ± 0,4 puntos más). many-ocr tarda 0,15 s por foto en un núcleo; PP-OCRv6 small, medido otro día en el mismo equipo, 1,58 s. **Usa el modo rápido:** el preciso (many-ocr-16) es anterior, tarda más y en estas fotos lee 1,1 ± 0,3 puntos peor. En el único ticket español real que hemos podido probar, con las versiones 12 y 16, fallaban la mayoría de los importes, así que revisa los resultados. El informe de aquellas versiones está en [docs/PRUEBAS.md](docs/PRUEBAS.md).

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

![193 fotos, nunca entrenadas](docs/pruebas-fotos.svg)

![Acierto frente a latencia](docs/pareto.svg)

## Dónde estamos (30-12-2026)

Líneas leídas sin ningún error, un núcleo de un i7-12700, línea a línea:

| Sistema | SROIE (recibos escaneados) | CORD (fotos de recibos) | Sintéticas | ms por línea, recibos |
|---|---|---|---|---|
| **many-ocr-12, la 09 en enteros de 8 bits** (3,35 M) | 87,0 % | 77,2 % | 85,2 % | 2,1 |
| **many-ocr-18, la 17 entrenada más horas** (3,76 M; modo rápido del paquete) | **91,6 %** | 83,5 % | **89,6 %** | 2,2 |
| many-ocr-17, con un lector que ve la línea entera (3,76 M) | 87,6 % | 78,1 % | 85,0 % | 2,8 |
| many-ocr-16, el jurado de páginas leyendo líneas sueltas (8,2 M) | sin recalcular | 78,0 % | 86,4 % | 4,8 |
| many-ocr-14, la 12 mirando otra vez cada coma (3,44 M) | 86,9 % | 77,1 % | 85,2 % | 2,2 |
| many-ocr-13, con fotos etiquetadas por nuestro jurado (3,35 M) | 86,8 % | 77,6 % | 84,7 % | 2,1 |
| many-ocr-09, entrenado con fotos reales y nuestros recortes (3,35 M) | 86,7 % | 76,8 % | 85,4 % | 3,2 |
| many-ocr-08, corrige las letras dudosas (3,35 M) | 85,7 % | 72,1 % | 85,3 % | 3,2 |
| many-ocr-07, decide letra a letra (2,35 M) | 84,1 % | 69,8 % | 87,0 % | 2,8 |
| many-ocr-06, el grande si hay duda (2,35 M) | 82,9 % | 68,3 % | 85,1 % | 3,1 |
| many-ocr-05, dos miradas (0,72 M) | 81,8 % | 67,5 % | 83,2 % | 2,2 |
| many-ocr-04, solo lector (0,72 M) | 80,6 % | 62,5 % | 82,4 % | **1,2** |
| many-ocr-03, solo lector | 81,2 % | 49,6 % | 82,6 % | 1,2 |
| many-ocr-02 (lector + difusión) | 52,0 % | 38,9 % | 83,7 % | 1,8 |
| OCRia-nano-1.5, lector latino | 84,1 % | **85,8 %** | 87,0 % | 3,4 |
| Tesseract 5 (spa+eng) | 66,0 % | 52,3 % | 73,0 % | 3,2 |
| PP-OCRv6 tiny | 74,1 % | 60,5 % | 69,7 % | 5,1 |
| PP-OCRv5 latin mobile | 85,0 % | 64,6 % | 86,0 % | 22,9 |
| PP-OCRv6 small | 84,7 % | 66,4 % | 87,4 % | 24,3 |

**Corrección del 29-12-2026.** Hasta ese día las notas de SROIE usaban unas etiquetas cortadas en la primera coma, que perjudicaban a los rivales. La columna de SROIE de las dos tablas y las gráficas ya están corregidas: many-ocr-12 empata con PP-OCRv6 small en páginas (+0,1 ± 0,3; antes decíamos +4,2). Las diferencias en SROIE que citan los textos de abajo son las antiguas. Nuestros lectores publicados aprendieron con esas etiquetas y a veces se paran en la coma. El detalle está en [docs/REGISTRO.md](docs/REGISTRO.md).

**Cómo leerlo sin engañarse**

- many-ocr-03 a 09 entrenaron con recibos de SROIE (los de entrenamiento, no los del examen) y con líneas sintéticas del mismo tipo que las de prueba. De los demás no sabemos con qué datos entrenaron.
- CORD es la prueba de generalización: many-ocr nunca entrena con él, y ahí OCRia-nano-1.5 nos gana con claridad. **Ojo con esta comparación:** el [artículo de OCRia-nano-1](https://arxiv.org/abs/2611.38018) cita CORD entre sus datos de entrenamiento. No aclara qué parte usó ni si vale para la 1.5, pero su ventaja en CORD probablemente no mide solo cómo lee recibos nuevos. La mejora de la versión 04 viene de líneas sintéticas de recibo cuyos formatos se escribieron mirando fallos de su validación.
- La difusión todavía no aporta una mejora medible a ninguna versión publicada. Como maestra, solo al entrenar, tampoco: dos intentos, y los dos empatan con su control. El corrector de la 08 se entrenó con difusión y lee en una pasada; su gemelo sin difusión acierta lo mismo. Las versiones 03 a 07 no la incluyen.
- La versión 05 son los pesos de la 04, que lee otra vez, más ancha, la línea en la que duda. La mejora se repite con dos entrenamientos en validación. A los rivales no les hemos aplicado el mismo truco.
- La versión 06 deja la segunda mirada a un lector mayor.
- La versión 07 alinea las dos lecturas y decide cada desacuerdo por separado, con un lector pequeño entrenado más tiempo. En el examen gana a la 06 por 1,1 ± 0,4 puntos en SROIE y 1,5 ± 0,8 en CORD. En SROIE supera a PP-OCRv5 por 1,7 ± 0,7 y tarda ocho veces menos; en CORD pierde contra OCRia por 16.
- La versión 08 añade una red que corrige solo las letras dudosas. En el examen gana a la 07 por 2,0 ± 0,4 puntos en SROIE y 2,2 ± 0,7 en CORD, pero **pierde 1,7 en líneas generales**: solo ha visto recibos al entrenar. Para textos que no sean recibos es mejor la 07.
- La versión 09 usa la misma red que la 08 con mejores datos: fotos reales de recibos (CORU), comas de impresora térmica y recortes de nuestro propio detector. En el examen de líneas gana a la 08 por 0,9 ± 0,4 puntos en SROIE y 4,7 ± 0,9 en CORD. OCRia sigue 9 puntos por delante en CORD.
- La versión 12 son los pesos de la 09 con los lectores en enteros de 8 bits: acierta lo mismo (diferencias dentro del ruido) y tarda una tercera parte menos por línea. Es más rápida que todos los rivales medidos, a los que no les hemos aplicado los 8 bits.
- La versión 13 es la red de la 12 entrenada además con recibos doblados y fotos reales que transcribió nuestro jurado. En el examen no mejora con claridad: +0,4 ± 0,8 puntos en CORD y −0,2 ± 0,4 en SROIE. Recomendamos la 12, y la 13 no sale en las gráficas.
- La versión 14 añade a la 12 una red mínima que vuelve a mirar cada coma o punto entre cifras. En líneas no mejora, y en páginas de CORD la mejora no llega a dos errores típicos (+0,5 ± 0,3). Seguimos recomendando la 12; la 14 no sale en las gráficas.
- La versión 17 cambia los dos lectores de la 12: el pequeño ve la línea entera y el grande conoce más tipos de letra. Gana en páginas de SROIE (+0,53 ± 0,10), pero en CORD la mejora no llega a dos errores típicos (+0,54 ± 0,59) y tarda un 12 % más por página. Seguimos recomendando la 12; la 17 no sale en las gráficas. Sus 2,8 ms por línea se midieron un día en que la 12 tardó 2,6.
- Ocho recibos del examen de SROIE son la misma imagen que uno de entrenamiento. Están dentro de esta tabla, en todas las versiones, y fuera de la de páginas. Sin ellos, many-ocr-09 pasa de 86,3 % a 86,4 % y el orden no cambia.
- Cada cifra de la tabla es de un único entrenamiento. Diferencias de un punto pueden ser ruido.
- Esta tabla solo mide leer líneas ya recortadas. Las páginas enteras van aparte, más abajo.

**Lo último que no funcionó:** una segunda mirada que recuerda la primera. Leyendo sola supera al lector grande, pero al votar con el pequeño aporta menos que él.

**Corrección:** publicamos que la difusión entre los dos lectores empataba con su control y se abandonaba. La máscara tapaba cerca del 80 % de la línea en vez de solo los desacuerdos, así que aquella prueba no valía.

Repetida con la máscara corregida, la difusión entre los dos lectores empata con su control, también como juez.

**El recibo entero no ayuda por ahora:** corregir viendo todas las líneas no supera a ver una sola. Con todo el recibo, la difusión sí gana en CORD a la misma red sin difusión (+1,4 ± 0,5 en validación), pero parte de más abajo.

Un mando que regula cuánto pesa el resto del recibo tampoco ayuda: subirlo empeora CORD. Esta idea se abandona.

**Páginas enteras, en el examen.** many-ocr encuentra los renglones él mismo, con un detector propio de 0,28 M de parámetros. Palabras exactas (F1), un núcleo, rivales con sus ajustes de fábrica:

![Páginas enteras: acierto frente a tiempo](docs/paginas.svg)

| Lector | SROIE | CORD | ms por página (mediana) |
|---|---|---|---|
| **detector propio + many-ocr-16** | **88,9** | 84,9 | 312 |
| detector propio + many-ocr-11 | **88,9** | 85,2 | 310 |
| detector propio + many-ocr-10 | 88,8 | 84,9 | 417 |
| detector propio + many-ocr-09 | 88,2 | 82,6 | 208 |
| detector propio + many-ocr-12 | 88,2 | 82,7 | **150** |
| detector propio + many-ocr-18 (modo rápido del paquete) | 92,7 | 84,7 | 163 (la 12, ese mismo día: 177) |
| detector propio + many-ocr-17 | 88,5 | 83,3 | 193 (la 12, ese mismo día: 173) |
| detector propio + many-ocr-15 | 88,8 | 85,3 | 323 |
| detector propio + many-ocr-14 | 88,2 | 83,2 | 158 |
| detector propio + many-ocr-13 | 88,5 | 83,5 | 156 |
| detector propio + many-ocr-08 | 87,3 | 80,9 | 201 |
| PP-OCRv6 small | 88,1 | 84,6 | 3.235 |
| PP-OCRv6 tiny | 79,0 | 78,6 | 618 |
| Tesseract 5 | 74,2 | 45,7 | 232 |

Nuestro detector y nuestros lectores entrenaron con otros recibos de SROIE; la comparación limpia es CORD. Ahí many-ocr-11 empata con PP-OCRv6 small (+0,6 ± 1,0) y tarda unas diez veces menos. PP-OCR va con sus ajustes de fábrica; nuestro corte de duda se eligió con recibos de validación de CORD. Falta comparar con otros lectores de páginas completos, como LiteParse con OCRia.

**OCRia lee mejor las fotos.** En validación de CORD, con los renglones de nuestro detector, many-ocr-11 consigue 86,6 y OCRia 84,8, pero ganamos por callar lo dudoso. Si OCRia imprime solo los renglones que many-ocr-09 imprime, sube a 90,1.

No es por resolución: OCRia pierde 0,3 puntos si le damos la línea a 32 píxeles, como a nosotros. La tabla completa está en [results/pages.csv](results/pages.csv).

**many-ocr-16** es la 11 con otra segunda pareja: cuando los dos primeros lectores no coinciden, opinan dos que estudiaron fotos movidas y borrosas. En los recibos del examen, estropeados a propósito, gana a la 11 por 0,5 y pierde contra PP-OCRv6 small por 2,6 ± 0,5 (corregido el 29-12; antes decíamos que empataba). En los recibos limpios no mejora: −0,04 ± 0,06 en SROIE y −0,30 ± 0,24 en CORD.

**many-ocr-11** son los lectores de la 10 en enteros de 8 bits, con un voto letra a letra donde las lecturas discrepan. Sin entrenar nada, tarda una cuarta parte menos y no pierde acierto. A los rivales no les hemos aplicado los 8 bits.

**many-ocr-10** mira cada renglón con dos recortes. Si las lecturas discrepan, pide dos más, se queda con el texto que menos dista de todos y calla lo muy discutido. Es solo para páginas: en líneas sueltas no mejora con claridad. El mismo jurado sin difusión da lo mismo.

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

El detalle de cada paso está en [docs/REGISTRO.md](docs/REGISTRO.md) y lo que viene en [docs/ROADMAP.md](docs/ROADMAP.md). Los números completos, en [results/lines.csv](results/lines.csv).

## Coste de entrenamiento

Todo se entrena en una RTX 2060 de 6 GB. many-ocr-04 necesitó 631 segundos y many-ocr-03, 598. many-ocr-05 no añade entrenamiento. many-ocr-06 suma un lector mayor: 977 segundos más. many-ocr-07 usa ese mismo lector mayor y un pequeño de 935 segundos: 1.912 en total. many-ocr-08 añade 129 segundos de corrector: 2.041, sin contar los recibos inventados que se generan antes. many-ocr-09 parte de esos dos lectores y les da una pasada más, 232 y 348 segundos, además de su propio corrector. El detector de renglones son otros 14 minutos. many-ocr-10 suma tres lectores pequeños, uno grande y otro corrector: unos 20 minutos más.

## Reproducirlo

Probado en Windows 11 con Python 3.14. Las fuentes de las líneas sintéticas salen de `C:/Windows/Fonts`, y la fijación a un núcleo usa la API de Windows.

```
pip install torch numpy pillow onnx onnxruntime onnxscript rapidfuzz pyarrow
python data.py                                        # líneas sintéticas
get_real.cmd                                          # descarga SROIE y CORD
python real.py                                        # recorta las líneas reales
#   SROIE completo: esa copia corta los textos en la primera coma. antes de las páginas y del examen: sroie_txt.py ../sroie-full/txt, sroie_full.py build y whole.py texts
python train2.py base --epochs 4                      # lector inicial
python real32.py base                                 # corrige las mayúsculas de SROIE (*)
python train2.py v3_real --epochs 8 --prune 0.5 --real 3
mkdir onnx
python receipts.py 90000                              # líneas sintéticas de recibo
python train3.py v4_nophoto --rcpt                    # many-ocr-04
python bench_real.py test v3_real v4_nophoto          # acierto y latencia en un núcleo
python bench_real.py test v4_nophoto@look             # many-ocr-05: segunda mirada si duda
python train3.py v6_big --arch big --rcpt             # lector de 1,63 M
python bench_real.py test v4_nophoto@v6_big           # many-ocr-06: la segunda mirada la hace el grande
python train3.py v8_long --rcpt --epochs 10           # lector pequeño, 10 pasadas
python bench_real.py test v8_long@v6_big~vote         # many-ocr-07: cada desacuerdo se decide letra a letra
python receipt_docs.py 11000                          # recibos inventados completos
python slots.py synth && python slots.py sroie && python slots.py val
python docnet.py train rd_diffline_s0 diffusion --scope line --steps 3000
python bench_real.py test v8_long@v6_big~rd_diffline_s0:1   # many-ocr-08: corrige las letras dudosas

# many-ocr-09. Antes: detector (detect.py), coru.py, thermal.py y pboxes.py build
python nearby.py near pb_10 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox --seed 10
python nearby.py near pb_b --arch big --init v6_big.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox --seed 10
#   con SLOT_SMALL=pb_10, SLOT_BIG=pb_b y SLOT_TAG=_pb: slots.py val, sroie y synth; mixdoc.py data
python mixdoc.py train pb_diff_s0 diffusion --units line --seed 0
python bench_real.py test pb_10@pb_b~pb_diff_s0:1     # líneas
python page_exam.py ours det2,pb_10,pb_b,pb_diff_s0,-0.08,-0.2 det2,v8_long,v6_big,rd_diffline_s0,-0.08,-0.2   # páginas

# many-ocr-10: lo mismo con el recorte que deja el pie del renglón (PBOX_NAME=foot, PBOX_M=-0.12:0 en pboxes.py build)
#   pf_10, pf_11 y pf_b como pb_*, con --also comma,foot; pb_11 y pf_11 llevan --seed 11; pf_diff_s0 sobre pf_10 y pf_b
python team.py big results_team_big.json team plain solo     # validación, con su control
python team.py show results_team_big.json team-solo team-plain
python team.py test results_team_exam.json team solo         # examen de páginas

# many-ocr-11: los mismos lectores en INT8 y voto letra a letra; con OCR_QUANT=q8 en el entorno para leer
python int8.py make pb_10 pb_11 pf_10 pf_11 pb_b:big pf_b:big
python team.py test results_team11_exam.json team+
python team.py ms team+

# many-ocr-12: la 09 con esos lectores en INT8. Líneas y tiempos; las páginas, con OCR_QUANT=q8
python q8_exam.py
python team.py test results_q8_exam.json solo

# many-ocr-13: líneas y tiempos por turnos con la 12; las páginas, con OCR_QUANT=q8
python exam13.py
python team.py test results_13_exam.json wsolo

# many-ocr-14 y 15: el ojo aprende con recibos sintéticos; páginas con OCR_QUANT=q8
python sign_eye.py train 6000 && python sign_eye.py fit && python eye.py export
python exam14.py
python team.py test results_14_exam.json solo esolo lsolo esoloplain team+ eteam+$

# many-ocr-16: segunda pareja del jurado con fotos movidas y borrosas; páginas con OCR_QUANT=q8
python shake.py hz_11 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox --seed 11
python shake.py hy_11 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,foot --seed 11
python int8.py make hz_11 hy_11
python exam16.py clean && python team.py test results_16_exam.json team+ shk+
python exam16.py worn && python exam16.py rivals && python exam16.py show

# many-ocr-17: lector con atención y lector grande con más letras; confirmación y examen
python nearby.py near fr_10 --arch far2 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox,gface,wild --seed 10
python confirm17.py read results_c17.json && python confirm17.py show results_c17.json
python exam17.py && python team.py test results_17_exam.json solo far17

# deshacer el movimiento de la foto (en validación)
python move2.py data && python move2.py train && python move2.py tune
python move2.py read results_move2.json && python move2.py show results_move2.json
# lo mismo en fotos reales (WildReceipt, que hay que bajar aparte)
python realshake.py read results_realshake.json && python realshake.py rivals results_realshake_ref.json
python realshake.py show results_realshake.json results_realshake_ref.json
```

Otros experimentos, medidos solo en validación:

```
python train3.py v4_base --rcpt --photo               # con ruido de foto
python train3.py v4_diffusion --rcpt --photo --aux diffusion
python train3.py v4_plain --rcpt --photo --aux plain  # control sin difusión
python train3.py v5_sym --rcpt --sym                  # símbolos compuestos
python morph.py 90000                                 # recibos con tipografías inventadas
python train3.py v6_morph --rcpt --rcptfile rcpt_morph
python train3.py v4_nophoto_s1 --rcpt --seed 1        # segunda semilla
python train3.py v8_kd --rcpt --teacher v6_big        # el grande enseña al pequeño
python cascade.py v4_nophoto,v4_nophoto_s1 v6_big     # el grande solo si el pequeño duda
python vote.py v4_nophoto,v4_nophoto_s1 v8_long,v8_long_s1 v6_big,v6_big_s1
python memo.py train mm_diff_s0 diffusion --epochs 2  # segunda mirada con memoria (none | feat | diffusion)
python textpre.py textpre --minutes 4                 # difusión que aprende solo con texto
python twolook.py train tl_diffusion diffusion        # difusión entre dos miradas
python twolook.py train tl_plain plain                # su control
python twolook.py eval tl_diffusion tl_plain
python reread_seq.py v4_nophoto v4_nophoto_s1         # elige la segunda mirada
python paired.py v4_nophoto v5_sym                    # comparación línea a línea
python docnet.py train rd_diffusion_s0 diffusion --steps 3000    # con el recibo entero; controles: plain, ar
python mixdoc.py data && python mixdoc.py train mx_diff_s0 diffusion --units mix
python joint_eval.py v3_real v4_base v4_diffusion v4_plain v4_nophoto v5_sym
```

(*) Nosotros usamos aquí un lector de 9 pasadas del entrenador antiguo, así que el resultado puede variar un poco.

## Datos y licencias

El código es [MIT](LICENSE). Los pesos de `many_ocr/models` son nuestros y también MIT. Este repositorio no redistribuye datos de entrenamiento ni modelos de terceros:

- [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) (ICDAR 2019, Huang et al.), CC BY 4.0.
- [CORD v2](https://github.com/clovaai/cord) (Clova AI), CC BY 4.0.
- [CORU / ReceiptSense](https://huggingface.co/datasets/abdoelsayed/CORU) ([Abdallah et al.](https://arxiv.org/abs/2406.04493)), CC BY 4.0: líneas de fotos de recibos, se usan desde many-ocr-09. Las fotos enteras solo están en experimentos.
- Facturas y recibos portugueses de Cruz y Castelli ([1](https://zenodo.org/records/7213544), [2](https://zenodo.org/records/6371710)), CC BY 4.0: solo en experimentos. No se redistribuyen.
- [Turkish Receipt Dataset](https://github.com/SCU-CENG/Receipt-Dataset), MIT según su página: recortes de tickets turcos. Solo en experimentos (`turk.py`); ninguna versión publicada los ha visto.
- Textos de [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA, para generar líneas. Los usan todas las versiones, de la 01 a la 17.
- Textos de [Proyecto Gutenberg](https://www.gutenberg.org), [BOE](https://www.boe.es) y [Federal Register](https://www.federalregister.gov) para las mismas líneas sin Wikipedia (`pd_texts.py`): solo en experimentos. El lector pequeño acierta lo mismo en WildReceipt: +0,20 ± 0,16, en validación.
- [OCRia-nano-1.5](https://huggingface.co/llamaindex/OCRia-nano-1) tiene licencia propia, que permite evaluarlo y publicar los resultados.
- [Fotos de tickets de Auad et al.](https://zenodo.org/records/13688441), CC BY 4.0: solo para la prueba de campo. No se redistribuyen.
- `docs/ejemplo-ticket.jpg` y `docs/ejemplo-lineas.jpg`: foto de Stéphane M. Grueso, CC BY-SA 2.0, vía Wikimedia Commons; la segunda lleva añadidos los recuadros.
