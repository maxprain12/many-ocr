# Resultados

Todo se mide en un solo núcleo de CPU y con los mismos recibos para todos. Los números completos están en [results/lines.csv](../results/lines.csv) y [results/pages.csv](../results/pages.csv); la historia de cada versión, en el [registro](REGISTRO.md).

Hoy el modo rápido es many-ocr-19. Las notas de versiones anteriores que recomiendan la 12 son de antes.

Frente a un modelo de visión y lenguaje abierto: [modelo-grande.md](modelo-grande.md). Frente al rival más parecido, SumoOCR tiny: [sumoocr.md](sumoocr.md).

## Líneas sueltas (30-12-2026)

![Acierto frente a latencia](pareto.svg)

Líneas leídas sin ningún error, un núcleo de un i7-12700, línea a línea:

| Sistema | SROIE (recibos escaneados) | CORD (fotos de recibos) | Sintéticas | ms por línea, recibos |
|---|---|---|---|---|
| **many-ocr-12, la 09 en enteros de 8 bits** (3,35 M) | 87,0 % | 77,2 % | 85,2 % | 2,1 |
| **many-ocr-19, la 18 que ha estudiado la coma** (3,76 M; modo rápido del paquete) | 91,3 % | 84,0 % | **89,8 %** | 2,2 (el de la 18, misma red) |
| many-ocr-18, la 17 entrenada más horas (3,76 M) | **91,6 %** | 83,5 % | 89,6 % | 2,2 |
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

**Corrección del 29-12-2026.** Hasta ese día las notas de SROIE usaban unas etiquetas cortadas en la primera coma, que perjudicaban a los rivales. La columna de SROIE de las dos tablas y las gráficas ya están corregidas: many-ocr-12 empata con PP-OCRv6 small en páginas (+0,1 ± 0,3; antes decíamos +4,2). Las diferencias en SROIE que citan los textos de abajo son las antiguas. Nuestros lectores publicados aprendieron con esas etiquetas y a veces se paran en la coma. El detalle está en [docs/REGISTRO.md](REGISTRO.md).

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

## Páginas enteras

**Páginas enteras, en el examen.** many-ocr encuentra los renglones él mismo, con un detector propio de 0,28 M de parámetros. Palabras exactas (F1), un núcleo, rivales con sus ajustes de fábrica:

![Páginas enteras: acierto frente a tiempo](paginas.svg)

| Lector | SROIE | CORD | ms por página (mediana) |
|---|---|---|---|
| detector propio + many-ocr-16 | 88,9 | 84,9 | 312 |
| detector propio + many-ocr-11 | 88,9 | 85,2 | 310 |
| detector propio + many-ocr-10 | 88,8 | 84,9 | 417 |
| detector propio + many-ocr-09 | 88,2 | 82,6 | 208 |
| detector propio + many-ocr-12 | 88,2 | 82,7 | **150** |
| **detector propio + many-ocr-19** (modo rápido del paquete) | **92,8** | 84,8 | 163 (el de la 18, misma red) |
| detector propio + many-ocr-18 | 92,7 | 84,7 | 163 (la 12, ese mismo día: 177) |
| detector propio + many-ocr-17 | 88,5 | 83,3 | 193 (la 12, ese mismo día: 173) |
| detector propio + many-ocr-15 | 88,8 | 85,3 | 323 |
| detector propio + many-ocr-14 | 88,2 | 83,2 | 158 |
| detector propio + many-ocr-13 | 88,5 | 83,5 | 156 |
| detector propio + many-ocr-08 | 87,3 | 80,9 | 201 |
| PP-OCRv6 small | 88,1 | 84,6 | 3.235 |
| PP-OCRv6 tiny | 79,0 | 78,6 | 618 |
| Tesseract 5 | 74,2 | 45,7 | 232 |

Nuestro detector y nuestros lectores entrenaron con otros recibos de SROIE; la comparación limpia es CORD. Ahí many-ocr-11 empata con PP-OCRv6 small (+0,6 ± 1,0) y tarda unas diez veces menos. PP-OCR va con sus ajustes de fábrica; nuestro corte de duda se eligió con recibos de validación de CORD. Falta comparar con otros lectores de páginas completos, como LiteParse con OCRia.

**many-ocr-19** es la 18 con el lector pequeño entrenado además con importes con coma. En estas páginas no se distingue con claridad de la 18 (+0,13 ± 0,08 en SROIE y +0,30 ± 0,50 en CORD, leídas las dos con el paquete). Donde cambia es en los tickets con coma decimal:

| Tickets de supermercado, leídos una vez | many-ocr-19 | many-ocr-18 | PP-OCRv6 small | Tesseract 5 |
|---|---|---|---|---|
| España, 87: importes, F1 | **97,7** | 93,9 | 97,2 | 63,1 |
| España, 87: palabras, F1 | 93,2 | 92,3 | **96,1** | 70,5 |
| España: comas leídas como punto, de 800 | 4 | 38 | 8 | 1 |
| Otros países, 119: importes, F1 | 73,1 | 68,9 | **82,8** | 42,8 |
| Otros países, 119: palabras, F1 | 76,4 | 75,0 | **85,3** | 48,9 |
| Otros países: puntos leídos como coma | 56 | 27 | 34 | 68 |

En España empata con PP-OCRv6 small en importes (+0,52 ± 0,79) y pierde en palabras por 2,97 ± 0,77. En los demás países small va muy por delante. Los números, en [results/tickets_es.csv](../results/tickets_es.csv).

**OCRia lee mejor las fotos.** En validación de CORD, con los renglones de nuestro detector, many-ocr-11 consigue 86,6 y OCRia 84,8, pero ganamos por callar lo dudoso. Si OCRia imprime solo los renglones que many-ocr-09 imprime, sube a 90,1.

No es por resolución: OCRia pierde 0,3 puntos si le damos la línea a 32 píxeles, como a nosotros. La tabla completa está en [results/pages.csv](../results/pages.csv).

**many-ocr-16** es la 11 con otra segunda pareja: cuando los dos primeros lectores no coinciden, opinan dos que estudiaron fotos movidas y borrosas. En los recibos del examen, estropeados a propósito, gana a la 11 por 0,5 y pierde contra PP-OCRv6 small por 2,6 ± 0,5 (corregido el 29-12; antes decíamos que empataba). En los recibos limpios no mejora: −0,04 ± 0,06 en SROIE y −0,30 ± 0,24 en CORD.

**many-ocr-11** son los lectores de la 10 en enteros de 8 bits, con un voto letra a letra donde las lecturas discrepan. Sin entrenar nada, tarda una cuarta parte menos y no pierde acierto. A los rivales no les hemos aplicado los 8 bits.

**many-ocr-10** mira cada renglón con dos recortes. Si las lecturas discrepan, pide dos más, se queda con el texto que menos dista de todos y calla lo muy discutido. Es solo para páginas: en líneas sueltas no mejora con claridad. El mismo jurado sin difusión da lo mismo.
