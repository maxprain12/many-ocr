# Registro de mejoras

Cada entrada dice qué cambió, qué midió y qué falló. Lo más reciente, arriba.

## 2-1-2027 · Sin el corrector, entrenar más el lector grande sí ayuda

Hace unas horas cerramos el lector grande de entrenamiento largo porque no llegaba a lo pedido, y avisamos de que el corrector viejo podía estar perjudicándolo. Medido sin corrector detrás, y con una tercera semilla nueva de 16 millones de líneas, **sí pasa** (`alone.py`). El criterio y el candidato se escribieron antes de entrenar y de leer nada.

**El lector grande largo contra el de hoy, los dos sin corrector.** Validación, modo rápido entero, media de seis conjuntos y dos lectores pequeños, en puntos:

| Lector grande | Media | WildReceipt | CORD | SROIE | srd | Estropeados | Fotos nuevas |
|---|---|---|---|---|---|---|---|
| 16 millones, segunda semilla | +0,48 ± 0,06 | +0,66 | +0,21 | +0,30 | +0,18 | +0,99 | +0,54 |
| 16 millones, semilla nueva | +0,48 ± 0,06 | +0,75 | +0,22 | +0,29 | +0,22 | +0,81 | +0,58 |
| Las dos, contra el control de 2 millones | +0,31 ± 0,05 | +0,57 | −0,02 | +0,19 | +0,06 | +0,69 | +0,38 |

- **Cuenta el tiempo, no solo los datos.** El control estudió las mismas fuentes durante 2 millones de líneas y se queda 0,31 por detrás.
- **El candidato queda fijado: los lectores de hoy con el grande de entrenamiento largo, sin corrector.** Era el elegido de antemano, no el mejor de los tres.

**Ese candidato contra many-ocr-19, lo que hoy se instala:**

| | many-ocr-19 | Candidato | Diferencia |
|---|---|---|---|
| WildReceipt | 84,41 | 85,34 | +0,93 ± 0,17 |
| CORD, 800 recibos | 87,86 | 88,59 | +0,74 ± 0,15 |
| SROIE | 94,56 | 95,06 | +0,50 ± 0,16 |
| srd | 89,65 | 90,14 | +0,49 ± 0,15 |
| Estropeados | 73,88 | 75,45 | +1,57 ± 0,27 |
| Fotos nuevas de WildReceipt | 82,63 | 83,88 | +1,25 ± 0,24 |
| **Media** | | | **+0,91 ± 0,08** |

- **Importes:** CORD +2,55; SROIE, igual; srd +0,21; estropeados −0,21. Quitar solo el corrector costaba 0,38 en SROIE y 0,77 en los estropeados: el lector grande recupera casi todo.
- **En los 68 tickets de España** lee como punto 2 comas de 785, y la 19, 25. Los importes suben 2,36 ± 0,96 puntos y las palabras 1,09 ± 0,38. No es prueba limpia: esos tickets ya se habían mirado.
- **Tarda un 6 % menos en un núcleo:** 148 ms de mediana frente a 159, en 24 fotos.

Límites: esto reabre una pregunta cerrada, por el motivo que se escribió entonces. Las tres semillas del grande salen del mismo entrenamiento inicial, los cinco conjuntos de siempre se han mirado muchas veces y las fotos nuevas también son de WildReceipt. Aquí no hay ningún rival: no dice nada de PP-OCRv6 small.

**No hay versión nueva.** Falta el sí del autor y pasar el examen una vez. Con este candidato, el modo rápido no lleva ninguna pieza entrenada con difusión.

**En marcha:** que el lector grande practique su trabajo de verdad (`second.py`). En many-ocr solo ve las líneas que hacen dudar al pequeño, y las ve un 25 % más anchas y con el contraste estirado; hasta ahora ha estudiado todas por igual y a su anchura normal. Se prueban las dos cosas por separado y juntas, con su control y dos semillas.

## 2-1-2027 · En el modo rápido el corrector sobra; en el preciso, no

La prueba anterior dio un resultado que no esperábamos: sin su corrector, la pieza entrenada con difusión, el modo rápido leía mejor. Lo hemos repetido con lo que aquella prueba no usó (`nofix.py`): 422 fotos de WildReceipt en las que nunca se había comparado, otras dos parejas de lectores y tres semillas nuevas por brazo. El criterio se escribió antes.

**Quitar el corrector publicado, contra dejarlo.** Validación, modo rápido entero, en puntos:

| Pareja de lectores | Fotos nuevas | Media de los cinco conjuntos de siempre |
|---|---|---|
| La de many-ocr-19 | +0,65 ± 0,16 | ya medida: +0,36 |
| Su gemela de otra semilla | +0,67 ± 0,15 | ya medida: +0,59 |
| La de many-ocr-18 | no decide | +0,51 ± 0,07 |
| La 19 con el lector grande de entrenamiento largo | no decide | +0,69 ± 0,07 |

- **El corrector publicado sobra en el modo rápido.** Se cumplen todas las condiciones. Sin él, además, cada foto tarda un 7 % menos en un núcleo: 140 ms de mediana en lugar de 149, en 33 fotos.
- **No es gratis en importes.** SROIE baja 0,39 puntos y los recibos estropeados otros 0,39; CORD sube 1,03 y los 68 tickets de España, 0,78. El límite era perder 0,5.
- **Un corrector nuevo tampoco compensa.** Contra no tener ninguno, en seis conjuntos: +0,01 ± 0,05 con difusión y −0,03 ± 0,05 sin ella. Si solo habla cuando está muy seguro, +0,02 y +0,08. Pedíamos 0,3.
- **La difusión empata otra vez con su control.** Gana 0,04 ± 0,01 en una forma y pierde 0,06 ± 0,02 en la otra.

**En el modo preciso la respuesta es distinta** (`alone.py`, sin entrenar nada). Quitar los dos correctores, media de seis conjuntos:

| Modo preciso | Sin correctores |
|---|---|
| El publicado, many-ocr-16 | −0,45 ± 0,08 |
| El jurado con los lectores de la 18, sin publicar | +0,13 ± 0,06 |
| El mismo, con las otras semillas delante | +0,10 ± 0,06 |

- **En el publicado ayuda y se queda.** Sus lectores son de la misma época que el corrector.
- **En el jurado nuevo casi da igual.** No llega a los 0,3 puntos pedidos y CORD baja 0,40, más de lo permitido. Los importes de España suben 2,7 puntos, pero eso no estaba en el criterio.

Juntando las dos cosas, el corrector ayuda a los lectores con los que creció y estorba o sobra con los de hoy, que se entrenaron mucho más. Es la explicación que mejor encaja, no una demostración.

Límites: las fotos nuevas son también de WildReceipt, así que son fotos nuevas y no un tipo nuevo de foto. Los lectores pequeños salen del mismo entrenamiento inicial. El error no incluye la suerte de cada entrenamiento.

**No hay versión nueva.** Sin el corrector, el modo rápido no tendría ninguna pieza entrenada con difusión, y el proyecto nació para probarla. Lo decide el autor, y antes habría que pasar el examen una vez.

**En marcha:** volver a medir el lector grande de entrenamiento largo sin el corrector viejo detrás, con una tercera semilla de 16 millones de líneas. Con el corrector no pasó, y entonces ya avisamos de que este podía perjudicarlo (`alone.py`).

## 2-1-2027 · Sin su corrector, many-ocr lee algo mejor

Donde los lectores dudan de una letra, una red pequeña entrenada con difusión decide. La del paquete es del 23 de diciembre: aprendió con lectores que ya no usamos y con textos de SROIE cortados en la primera coma. La hemos vuelto a entrenar sobre los lectores de hoy, con dos parejas de lectores y dos semillas por brazo (`fixread.py`). También medimos qué pasa sin corrector, cuando manda el voto de los dos lectores.

| Validación, modo rápido entero, contra many-ocr-19 | Media de los cinco | Pareja 1 | Pareja 2 | Importes de España |
|---|---|---|---|---|
| Sin corrector | +0,47 ± 0,05 | +0,36 | +0,59 | +0,78 |
| Solo textos de SROIE enteros, lectores viejos | −0,07 ± 0,04 | −0,15 | +0,01 | +0,09 |
| Lectores de hoy, con difusión | +0,36 ± 0,05 | +0,31 | +0,41 | −0,89 |
| Lectores de hoy, sin difusión (control) | +0,33 ± 0,05 | +0,31 | +0,36 | −0,66 |
| Lectores de hoy, con difusión y tres fuentes más | +0,51 ± 0,06 | +0,44 | +0,58 | +1,68 |

- **El corrector publicado resta.** Quitarlo mejora las palabras en los cinco conjuntos, entre 0,30 y 0,84 puntos. En importes no es gratis: SROIE baja unos 0,4 puntos y los recibos estropeados unos 0,35. No esperábamos este resultado y no formaba parte del criterio, así que todavía no cambia nada.
- **El candidato previsto no pasa.** Con las fuentes de siempre gana 0,36 de media, pero pierde 0,89 en los importes de España, y el límite era 0,5: no había estudiado las comas de los importes.
- **El que sí pasa es uno de los cuatro probados, no el elegido de antemano.** Estudió además comas en importes reales, más tipografías y fotos. Con esa condición, el criterio pide repetirlo con semillas nuevas. Y gana a many-ocr-19 casi lo mismo que no tener corrector: 0,51 frente a 0,47.
- **La difusión vuelve a empatar con su control:** +0,03 ± 0,02.

Por qué puede pasar: los lectores han mejorado mucho desde el 23 de diciembre y el corrector no. Es una explicación posible, no comprobada.

Límites: las dos parejas comparten el lector grande y el entrenamiento inicial, el error no incluye la suerte de cada entrenamiento y estos conjuntos se han mirado muchas veces.

**En marcha:** la misma pregunta con pruebas que esta cola no usó (`nofix.py`). Son 422 fotos de WildReceipt en las que nunca se ha comparado el corrector, otras dos parejas de lectores, tres semillas nuevas con su control sin difusión y un corrector que solo habla cuando está muy seguro. Si tampoco así compensa, el modo rápido quedaría sin ninguna pieza de difusión, y eso lo decide el autor.

## 2-1-2027 · El lector grande, entrenado tanto como el pequeño, no entra

Cuando el lector pequeño duda de una línea, la lee también uno más grande. El grande hizo una sola pasada el 24 de diciembre. Ahora ha estudiado 16 millones de líneas, como el pequeño, con dos semillas. El control son solo 2 millones más sobre el grande de hoy, con los mismos datos (`bigread.py`). Pedíamos, antes de entrenar, 0,3 puntos de media con cada semilla y ningún conjunto por debajo de −0,3.

| Validación, modo rápido entero, contra many-ocr-19 | Media de los cinco | WildReceipt | CORD | SROIE | srd | Estropeados |
|---|---|---|---|---|---|---|
| 16 millones, primera semilla | +0,16 ± 0,07 | +0,28 | −0,45 | −0,04 | +0,18 | +0,83 |
| 16 millones, segunda semilla | +0,30 ± 0,07 | +0,44 | −0,16 | +0,21 | +0,25 | +0,76 |
| Control, 2 millones | +0,08 ± 0,05 | +0,18 | +0,10 | +0,07 | +0,06 | 0,00 |

- **No pasa y se cierra.** Una semilla se queda en la mitad de lo pedido, y CORD baja 0,31 de media, justo por debajo del límite. El límite no se ha movido.
- **Lo que sí mejora son los recibos estropeados:** +0,80 ± 0,22 de media, y parecido con las dos semillas. Probablemente porque ahí el pequeño duda más y el grande lee más líneas; no lo hemos contado. No lo pedía el criterio, así que es una pista y no un resultado.
- **Entrenar más fue lo que más ayudó al lector pequeño; al grande, poco.** Es lo esperable: el grande solo interviene en las líneas dudosas.

Límites: las dos semillas salen del mismo entrenamiento inicial, y el corrector, que mira lo que ven los dos lectores, no se volvió a entrenar. Eso puede perjudicar a los nuevos.

Un fallo nuestro, arreglado antes de leer ninguna foto: la cola comprimía el lector grande con la receta del pequeño. La comprobación del tamaño la paró. Con la receta buena, el grande de hoy sale idéntico byte a byte al publicado.

**En marcha:** el corrector, que es la pieza entrenada con difusión. El del paquete es del 23 de diciembre: aprendió con lectores que ya no usamos y con textos de SROIE cortados en la primera coma. Se vuelve a entrenar sobre los de hoy, con su control sin difusión y otro que solo corrige los textos (`fixread.py`).

## 1-1-2027 · La £ se aprende con una pieza aparte, sin tocar el lector

El alfabeto de many-ocr es el del español y el inglés. Le faltan la £, el ² de m² y los acentos del catalán, portugués, francés, italiano y alemán: 41 signos. Cuando se encuentra uno escribe otra cosa, como «€», «@» o «8» en lugar de «£». Lo hemos intentado dos veces, con el mismo criterio escrito antes: leer al menos la mitad de las £, no imprimir más de 10 donde no hay y no dañar lo demás.

| Validación, modo rápido entero | £ leídas, de 356 | £ falsas en 423 fotos | WildReceipt | Recibos estropeados |
|---|---|---|---|---|
| many-ocr-19 | 0 | 0 | 84,41 | 73,88 |
| 1.º Enseñar a todo el lector (`letters.py`) | 320 y 316 | 11 y 4 | +0,16 ± 0,27 | −0,71 ± 0,30 |
| 2.º Una pieza aparte, lector congelado (`side.py`) | 316 y 315 | 6 y 6 | +0,60 ± 0,22 | −0,22 ± 0,05 |

Las dos cifras de las £ son de dos entrenamientos. Las diferencias de la derecha son del primero contra many-ocr-19.

- **El primer intento no pasa por una sola £ de más**, y además perdía en recibos estropeados. El límite no se ha movido.
- **El segundo cumple todo.** Una red de 57.000 pesos mira lo mismo que ya calcula el lector y solo opina sobre los signos nuevos. Si no ve ninguno, la línea sale como hoy. CORD, SROIE, srd y los 68 tickets de España cambian menos de 0,1 puntos.
- **Por qué fallaba.** Varias de las £ falsas del primero eran dólares, así que la pieza estudió además 40.000 líneas dibujadas con «$» en el lugar de la «£».
- **Lo que hacía falta ya estaba en lo que el lector ve:** la pieza sola lee tantas £ como el lector entero vuelto a entrenar.

Límites: los dólares se añadieron después de mirar los fallos, y las fotos son las mismas que en el primer intento, así que este sí vale menos que uno a la primera. Las 356 £ salen de 53 fotos de pocas tiendas. Los acentos solo se han medido en líneas dibujadas, no en fotos. De las palabras con acento español o ñ se leen bien 33 donde antes 34, justo en el límite. Falta medir el tiempo y pasar el examen. No está en el paquete ni en la web, y no viene de la difusión.

**En marcha:** el lector grande, el que da la segunda opinión cuando el pequeño duda, hizo una sola pasada el 24 de diciembre y no se ha vuelto a entrenar. Ahora estudia 16 millones de líneas, como el pequeño, con un control corto (`bigread.py`).

## 1-1-2027 · Promediar seis lectores lee peor que usar uno

Tenemos seis lectores pequeños con la misma forma y el mismo entrenamiento inicial, de 16 millones de líneas cada uno. Antes de enseñar a uno solo lo que dicen los seis juntos, hemos medido si juntos leen mejor (`crowd.py`). El criterio estaba escrito antes: un punto de mejora o no se entrena.

| 210 fotos de WildReceipt, modo rápido entero | Etiquetas encontradas | Contra el lector de many-ocr-19 y su gemelo |
|---|---|---|
| Media de las respuestas de los seis | 83,10 | −1,52 ± 0,36 |
| Lo mismo con ocho | 83,13 | −1,48 ± 0,32 |
| Una sola red con la media de los pesos de los seis | 83,19 | −1,43 ± 0,31 |
| Lo mismo con ocho | 83,39 | −1,23 ± 0,29 |

- **Se cierra sin entrenar.** Cada uno de los seis, solo, encuentra entre 84,3 y 85,1: juntarlos así estropea lo que ya sabían.
- **Una causa probable, mirada después:** aunque lean el mismo texto, los seis no colocan cada letra en el mismo sitio de la línea. Coinciden en el 82 % de las franjas con letra. Además, al promediar baja la seguridad y se imprimen menos renglones (22,2 por foto en vez de 22,8).
- **No dice que juntar lecturas no sirva.** El modo preciso las junta letra a letra, no franja a franja, y ahí sí gana.

Límites: un solo entrenamiento inicial y 210 fotos que ya habíamos mirado una vez.

**En marcha:** letras que many-ocr no sabe escribir (`letters.py`). Su alfabeto es el del español y el inglés: le faltan £, el ² de m² y acentos del catalán, portugués, francés, italiano y alemán. En las 423 fotos de WildReceipt, el 1,17 % de las palabras lleva algún signo que no conoce, casi siempre £.

## 1-1-2027 · Dos lectores según la altura del renglón: no hacen daño, pero ayudan menos de lo que pedíamos

El paquete sabe cuántos píxeles mide cada renglón antes de leerlo. Hemos dado los de 12 píxeles o menos al lector de pocos píxeles y los demás al de many-ocr-19 (`route.py`). Por renglón trabaja un solo lector pequeño, como ahora. El límite de 12 salió de 210 fotos aparte y el criterio estaba escrito antes de entrenar: 2 puntos de media en fotos pequeñas.

| Validación, modo rápido entero | Dos lectores menos uno, semilla 11 | Semilla 12 | Media |
|---|---|---|---|
| WildReceipt encogido a 0,5× y 0,71×, 423 fotos (decide) | +1,68 ± 0,17 | +1,43 ± 0,16 | +1,55 |
| WildReceipt a su tamaño | −0,11 | +0,07 | −0,02 ± 0,09 |
| CORD, 800 páginas | +0,02 | −0,03 | 0,00 ± 0,02 |
| SROIE, 60 páginas | +0,02 | +0,01 | +0,02 ± 0,02 |
| srd, 193 fotos | −0,10 | +0,07 | −0,01 ± 0,04 |
| Estropeados, 64 recibos | +0,59 | +0,50 | +0,55 ± 0,13 |
| Importes de 68 tickets de España | 0,00 | 0,00 | 0,00 |

- **No entra.** La mejora es real en las dos semillas, pero se queda en 1,55 puntos y pedíamos 2. El límite no se mueve después de mirar.
- **Repartir los renglones quita el daño.** El lector de pocos píxeles, leyéndolo todo, pierde en WildReceipt y CORD; con el reparto esa pérdida desaparece.
- **Costaría 1,4 MB más de modelo.** No hemos medido los milisegundos porque no entra.

Con dos intentos, los renglones de pocos píxeles se cierran. Límites: son fotos grandes encogidas por nosotros, un solo entrenamiento inicial y dos semillas. No hay versión nueva y el examen sigue cerrado.

## 1-1-2027 · Estudiar renglones de pocos píxeles ayuda en fotos pequeñas y cuesta en las demás

En fotos pequeñas falla el lector, no el detector. Hemos entrenado uno que ve el 40 % de sus líneas encogidas a entre 7 y 16 píxeles de alto (`tiny.py`). Son dos entrenamientos de 16 millones de líneas; el control son los dos «a ciegas» de la prueba anterior. El criterio estaba escrito antes de entrenar.

| Validación, modo rápido entero | Con pocos píxeles menos control, semilla 11 | Semilla 12 | Media |
|---|---|---|---|
| WildReceipt encogido a 0,5× y 0,71×, 423 fotos (decide) | +2,53 ± 0,28 | +2,09 ± 0,31 | +2,31 |
| WildReceipt a su tamaño | −0,99 | −1,10 | −1,05 ± 0,16 |
| CORD, 800 páginas | −0,95 | −1,38 | −1,16 ± 0,21 |
| SROIE, 60 páginas | −0,51 | −0,39 | −0,45 ± 0,19 |
| srd, 193 fotos | −0,95 | −0,42 | −0,69 ± 0,12 |
| Estropeados, 64 recibos | +1,63 | +0,99 | +1,31 ± 0,40 |

- **No entra.** Cumple en fotos pequeñas, pero pedíamos no perder más de 0,3 puntos en ningún juego a su tamaño y pierde en cuatro de cinco.
- **Cuanto más pequeña la foto, más ayuda:** unos 3,7 puntos a 0,5× y 1,0 a 0,71×.
- **En recibos estropeados también mejora.** No lo buscábamos y solo son 64 recibos.

Límites: las fotos pequeñas son fotos grandes encogidas por nosotros, con un daño de la misma familia que el del entrenamiento. Los lectores nacen todos del mismo entrenamiento inicial y son dos semillas. No hay versión nueva y el examen sigue cerrado.

## 1-1-2027 · many-ocr-19 y paquete 0.4.0: la coma de los importes

En los tickets de España many-ocr leía muchas veces 1.90 donde pone 1,90. La causa estaba en el entrenamiento: entre los renglones reales que estudió la 18 había 92 con decimal con coma y unos 48.900 con punto.

**Primero, sin entrenar.** Sumar la evidencia de todos los importes del ticket para decidir un solo signo no arregla nada: 137 comas leídas como punto en 68 tickets, frente a 134 (`comma.py`).

**Después, entrenando.** El lector pequeño de la 18 estudió 2 millones de líneas más (16 minutos). Entre ellas, 25.112 importes reales a los que dibujamos el rabito de la coma y las líneas con coma de unas facturas y recibos portugueses. El control estudió las mismas líneas con su punto. Comas como punto en los 68 tickets: 25 y 12 con dos semillas; en sus controles, 143 y 97 (`comma_make.py`, `comma_train.py`).

**El examen, una sola vez.** El criterio se escribió antes: la mitad de comas mal leídas o menos, importes mejores por 2 errores típicos y sin empeorar en lo demás (`exam19.py`). **Pasa.**

| 87 tickets de España | many-ocr-18 | many-ocr-19 | PP-OCRv6 small |
|---|---|---|---|
| Comas leídas como punto, de 800 | 38 | **4** | 8 |
| Importes, F1 | 93,9 | **97,7** | 97,2 |
| Palabras, F1 | 92,3 | 93,2 | **96,1** |

| Lo demás, F1 | many-ocr-18 | many-ocr-19 | Diferencia |
|---|---|---|---|
| Páginas de SROIE, palabras | 92,7 | 92,8 | +0,13 ± 0,08 |
| Páginas de CORD, palabras | 84,5 | 84,8 | +0,30 ± 0,50 |
| CORD, importes con miles | 82,8 | 85,6 | +2,75 ± 0,90 |
| Recibos estropeados, palabras | 72,3 | 72,3 | 0,00 ± 0,12 |
| Recibos estropeados, importes | 82,1 | 81,8 | −0,30 ± 0,24 |

- **Contra PP-OCRv6 small en España:** empate en importes (+0,52 ± 0,79). En palabras sigue por delante, 2,97 ± 0,77 puntos.
- **Lo que empeora.** En 119 tickets de otros países los importes suben 4,21 ± 1,94 puntos, pero lee más puntos como coma: 56, antes 27. Casi todos son tickets que mezclan los dos signos.
- **En líneas sueltas no se distingue de la 18:** SROIE −0,27 ± 0,27, CORD +0,46 ± 0,57.
- **La fila de CORD:** la 18 da aquí 84,5 y no los 84,7 de su examen porque las dos se leyeron con el paquete instalable, no con el código de investigación.
- **Tiempo:** la red tiene la misma forma. En las 193 fotos de campo, 125 ms por foto; la 18, 126.

**El paquete 0.4.0** lleva la 19 en el modo rápido. Solo cambia una red, `read_e.onnx`; el modo preciso es el mismo. La [web](https://maxprain12.github.io/many-ocr/) también lee ya con ella.

**Límites.** Los tickets de España son sobre todo de supermercado. Las comas dibujadas son nuestras. No hemos repetido con la 19 las pruebas de PP-OCRv6 ni las comparaciones con SumoOCR y PaddleOCR-VL. Es la primera versión del paquete con licencia PolyForm Noncommercial; la 0.3.0 sigue siendo MIT.
## 31-12-2026 · SumoOCR tiny, el rival más parecido: lee peor y no es más lento

[SumoOCR tiny](https://github.com/docsumo/sumoOCR-tiny) (1,04 M de parámetros, Apache 2.0) contra many-ocr-18 y PP-OCRv6 small, con sus ajustes de fábrica. El criterio se escribió antes de que leyera nada (`sumo.py`).

- **Palabras:** −5,38 ± 0,29 puntos contra la 18 en la media de cinco juegos de validación, y por detrás en los cinco.
- **Importes:** −3,87 ± 0,49. En CORD y SROIE la diferencia no es clara.
- **Tiempo en 1 núcleo:** mediana de 126 ms frente a 129, empate. En la media gana SumoOCR, 114 frente a 147.
- **Los dos siguen en la frontera.** No somos más rápidos que él.
- **De paso:** en esa media PP-OCRv6 small va por delante de nosotros, 0,63 ± 0,25 puntos en palabras y 1,17 ± 0,33 en importes. Tarda unas 13 veces más.

**Corrección:** la columna de error de `results/vlm.csv` decía dos errores típicos y siempre fue uno, como dicen las tablas. Las cifras no cambian.

Todas las tablas y los límites, en [sumoocr.md](sumoocr.md). No hay versión nueva y el examen sigue cerrado.

## 31-12-2026 · La web, con 30 facturas de diseños distintos

Hemos inventado 30 facturas españolas con 30 diseños: varios tipos de IVA, retención de IRPF, descuentos, una y dos páginas. Con 15 se escribieron las reglas nuevas de base, IVA y retención. Las otras 15 se contaron una sola vez.

| Las 15 contadas una vez | Reglas de antes | Reglas nuevas |
|---|---|---|
| Base | 10 / 15 | 15 / 15 |
| IVA | 11 / 15 | 15 / 15 |
| Total | 15 / 15 | 15 / 15 |
| Número | 14 / 15 | 14 / 15 |
| NIF, dos por factura | 23 / 30 | 23 / 30 |
| Cliente | 9 / 15 | 9 / 15 |
| Emisor | 7 / 15 | 7 / 15 |
| Líneas completas | 126 / 140 | 131 / 140 |
| Facturas con todo bien | 3 / 15 | 7 / 15 |

- **Los nombres no mejoran.** Falla si el cliente va sin rótulo, si el nombre y el NIF comparten renglón o si el nombre ocupa dos.
- **Dos facturas salen mal sin aviso;** con las reglas de antes era una.
- **En los tickets no cambia nada.**

Límite: son PDF limpios e inventados por nosotros. Con facturas reales puede ir peor.

## 31-12-2026 · Elegir las líneas difíciles no gana a quitar la mitad a ciegas

Habíamos visto que el entrenador tardaba en empezar a elegir las líneas difíciles, y que ese retraso dependía del azar. Lo hemos arreglado y hemos medido si importa (`choose.py`). Son cuatro entrenamientos con la receta de la 18, de 16 millones de líneas cada uno: dos eligen las difíciles desde la segunda pasada y dos quitan siempre la mitad a ciegas. El criterio estaba escrito antes de entrenar.

| Validación, modo rápido entero | Elegir menos a ciegas, semilla 11 | Semilla 12 | Media |
|---|---|---|---|
| WildReceipt, 423 fotos (decide) | −0,01 ± 0,18 | +0,53 ± 0,18 | +0,26 ± 0,14 |
| CORD, 800 páginas | +0,14 ± 0,21 | −0,19 ± 0,19 | −0,02 ± 0,15 |
| SROIE, 60 páginas | −0,36 ± 0,24 | +0,25 ± 0,22 | −0,05 ± 0,19 |
| srd, 193 fotos | +0,13 ± 0,16 | +0,06 ± 0,15 | +0,09 ± 0,11 |
| Estropeados, 64 recibos | +0,25 ± 0,38 | +0,06 ± 0,27 | +0,15 ± 0,27 |

- **No cumple.** Pedíamos 3 errores típicos en WildReceipt con cada semilla; una da cero y la otra se queda en 2,9.
- **Arreglar aquel fallo apenas cuenta.** Con la regla arreglada o sin regla se llega a lo mismo, dentro de lo que esta prueba distingue.
- **La regla arreglada se queda en `long.py`** como opción (`--choose seen`), porque hace lo que dice. La idea se cierra.

Límites: los cuatro lectores nacen del mismo entrenamiento inicial, son dos semillas, y el error no incluye la suerte de cada entrenamiento. No hay versión nueva y el examen sigue cerrado.

**Lo siguiente (ya medido, ver arriba):** un lector que estudia renglones de pocos píxeles (`tiny.py`). El 40 % de las líneas baja a entre 7 y 16 píxeles de alto y vuelve a 32. Son dos entrenamientos de 16 millones de líneas; el control son los dos «a ciegas» de esta prueba.

## 31-12-2026 · En fotos pequeñas falla el lector, no el detector

Al encoger las fotos a 0,35×, nuestro detector encontraba 13,4 ± 1,6 puntos menos de texto que el de PP-OCRv6 small. Hemos probado dos arreglos, cada uno con su criterio escrito antes de mirar.

**Entrenar el detector con más tamaños** (`sizes.py`). Dos entrenamientos con renglones de 0,35× a 2,83× contra dos con la receta de siempre, 14 minutos cada uno y con las mismas fuentes.

- **No llega.** A 0,35× encuentra 3,7 ± 0,7 puntos más (4,5 y 2,8). Pedíamos 5 con las dos semillas.
- **El «no» es por un pelo.** El margen llega a 4,99 y el criterio descarta por debajo de 5. En ningún caso habría sido un sí.
- **La página entera no cambia:** +0,1 ± 0,1 de media en cinco juegos. En CORD parecía ganar 1,0 ± 0,3; sin los recibos girados por error queda en +0,1 ± 0,1.

**Ampliar más la foto antes de buscar** (`enlarge.py`), sin entrenar nada. Hoy se amplía como mucho al doble; aquí, hasta cuatro veces.

| Texto encontrado | 0,35× | 0,50× | 0,71× |
|---|---|---|---|
| Hoy, hasta 2 veces | 44,0 | 61,3 | 67,7 |
| Hasta 4 veces | 62,6 | 67,9 | 69,0 |
| PP-OCRv6 small | 57,4 | 70,1 | 72,0 |

Cumple el criterio (+18,6 ± 2,1), pero **el criterio medía recuadros y no texto leído**. Al leer con esos recuadros casi nada cambia, y en fotos a su tamaño se pierde un poco: −0,4 ± 0,2 en WildReceipt y −0,2 ± 0,1 en las fotos de campo.

| Textos bien leídos, 141 fotos | 0,35× | 0,50× | 0,71× | 1× |
|---|---|---|---|---|
| Hoy | 29,1 | 49,0 | 72,0 | 82,3 |
| Hasta 4 veces | 29,2 | 49,2 | 73,0 | 81,9 |
| PP-OCRv6 small | 37,3 | 59,4 | 80,2 | 86,0 |

**Lo que limita en fotos pequeñas es el lector** (`enlarge_text.py`, mirado después). A 0,35× encontramos más renglones que small y aun así leemos 8 puntos menos. El siguiente intento debería ir al lector, con renglones de pocos píxeles.

Límites: son fotos grandes encogidas por nosotros, de un juego que también usamos para elegir lectores, y el error no incluye la suerte de cada entrenamiento. El paquete no cambia, no hay versión nueva y el examen sigue cerrado.

## 31-12-2026 · Portal de facturas en el navegador

[Portal](https://maxprain12.github.io/many-ocr/portal.html): se suelta un `.zip` y cada factura pasa a ser una ficha con cada dato unido a su sitio en la página. Las fichas alimentan un panel con totales por mes y por emisor. Todo se guarda en el navegador (IndexedDB).

- **Medido solo con facturas inventadas.** En 12 que las reglas no habían visto, a la primera: total 12 de 12, IVA 7, emisor 8, líneas 31 de 42, y 2 con un dato mal sin avisar. Tras arreglar dos fallos: IVA 11 y ninguna mal sin avisar.
- **Falla** el diseño con emisor y cliente en una columna lateral estrecha: los mezcla y manda la factura a revisar.
- Los modelos no cambian. Tablas y límites, en [web/](../web/README.md).

## 31-12-2026 · Licencia nueva: el uso comercial necesita permiso

El código y los pesos pasan de MIT a [PolyForm Noncommercial 1.0.0](../LICENSE). Cualquier uso no comercial sigue siendo gratis; para el comercial hay que [pedir permiso](../COMMERCIAL.md). Lo publicado hasta hoy, incluida la versión 0.3.0, salió con MIT y la conserva. Los modelos no cambian.

## 31-12-2026 · Un modelo de visión y lenguaje, con los mismos recibos

PaddleOCR-VL-1.6 (unos mil millones de parámetros, Apache 2.0) contra many-ocr-18 y PP-OCRv6 small. Criterio escrito antes de que leyera nada (`vlm.py`). Todas las tablas y los límites, en [modelo-grande.md](modelo-grande.md).

- **Queda por detrás:** −3,25 ± 1,09 puntos de media en SROIE, CORD y las fotos de campo.
- **Se atasca en 23 de 1.153 páginas.** En 800 páginas de CORD eso lo hunde a 59,2; sin esas páginas empata con many-ocr-18.
- **En 1 núcleo tarda 66 s por página** (9 páginas), frente a 0,13 s.
- **Perdemos en importes de CORD** contra PP-OCRv6 small, por 2,65 ± 0,74.

No hay versión nueva ni se ha abierto el examen.

## 31-12-2026 · La web entiende las facturas por los títulos de sus columnas

Una factura de prueba salía con el IVA, el descuento y la base dentro del nombre del artículo, y sin emisor ni cliente. Las letras estaban bien leídas: fallaban las reglas que les dan sentido.

- **Ahora cada cifra va a su columna** si la tabla tiene cuatro títulos conocidos o más, y se separan emisor, cliente, número, base, impuesto y forma de pago (`web/twin.js`).
- **Dos comprobaciones nuevas:** que cada línea dé su importe y que base más impuesto dé el total.
- **En los tickets no cambia nada:** total 69 de 78, fecha 29 de 30, emisor 27 de 30 y artículos 105 de 125, como antes.

Límite: las reglas de facturas se escribieron mirando una sola. No sabemos aún cuánto aciertan en otras.

## 31-12-2026 · Un jurado con lectores como el de la 18 gana en las cinco pruebas

El jurado de many-ocr-16 ya leía peor que la 18 sola. Lo hemos rehecho con cuatro lectores entrenados como el de la 18: 16 millones de líneas y etiquetas completas de SROIE. Dos leen el recorte ajustado y dos el que conserva el pie. El criterio estaba escrito antes de entrenar (`jury18.py`).

| Validación | La 16 | La 18 | Jurado nuevo | Nuevo menos 18 |
|---|---|---|---|---|
| WildReceipt, 423 fotos | 80,38 | 83,92 | 84,95 | +1,03 ± 0,17 |
| CORD, 800 páginas | 86,14 | 87,39 | 89,87 | +2,48 ± 0,17 |
| SROIE, 60 páginas | 90,46 | 94,11 | 95,42 | +1,31 ± 0,20 |
| srd, 193 fotos | 88,44 | 89,58 | 90,88 | +1,30 ± 0,17 |
| Estropeados, 64 recibos | 70,40 | 73,92 | 76,22 | +2,31 ± 0,24 |
| Media | 83,16 | 85,78 | 87,47 | **+1,68 ± 0,09** |

- **Contra la 16 gana 4,30 ± 0,15 puntos de media.** Con las otras semillas delante, la ventaja sobre su modo rápido es +1,69 ± 0,08.
- **Tarda 201 ms por foto en 1 núcleo**, frente a 127 de la 18 y 215 de la 16. En recibos estropeados, 242 frente a 120: los lectores discrepan más y leen los cuatro.
- **Cambiar solo dos piezas no bastaba.** La 16 con el lector y el lector grande de la 18 mejora 1,56 ± 0,09, pero queda 1,06 ± 0,12 por debajo de la 18 sola. Los lectores antiguos empeoran el voto.
- **La ganancia son muchos aciertos pequeños**, no unas pocas páginas (`jury18_why.py`). En srd empeora el 17 % de las fotos.

Límites: los cuatro lectores nacen del mismo entrenamiento inicial; el error no incluye la suerte de cada entrenamiento; la 18 se eligió con estos mismos juegos; y los correctores siguen siendo los antiguos. **No hay versión nueva:** falta la decisión del autor y pasar el examen una vez.

## 31-12-2026 · El entrenador no elegía las líneas difíciles cuando creíamos

`long.py` debe saltarse la mitad de las líneas que el lector ya domina y repasar siempre las difíciles. **No lo hacía desde la segunda pasada, sino desde una que dependía del azar.** Lo vimos porque el error de entrenamiento sube de golpe en una pasada distinta según la semilla.

La causa: cada pasada reparte tandas completas y deja fuera unas pocas líneas. Esas líneas conservan un error inicial ficticio de mil millones. Con una sola, la media sube tanto que todas las demás parecen fáciles, y se salta la mitad a ciegas.

El reparto depende solo de la semilla, así que la pasada se puede calcular sin entrenar (`prunejump.py`). **Coincide en los 14 entrenamientos comprobados.**

| Lector | Pasada en que empieza a elegir | Pasadas en total |
|---|---|---|
| El de many-ocr-18 | 25 | 44 |
| Su gemelo con Wikipedia | 7 | 42 |
| Los dos sin Wikipedia | 4 y 4 | 42 |

- **No invalida los lectores.** Las líneas fáciles que quedan cuentan doble, así que en promedio se aprende de lo mismo de las dos formas.
- **Sí mete ruido al comparar semillas.** En la prueba sin Wikipedia los dos lados no empezaron a elegir a la vez. No sabemos cuánto pesa eso en el acierto.
- **La misma cuenta está en `train2.py` y `train3.py`**, sin comprobar allí. Por eso queda en duda la frase del 22-12 de que saltar líneas fáciles pierde acierto: quizá se saltaban al azar.

El entrenador no se ha tocado, porque hay un entrenamiento en marcha. Falta probar con dos semillas si elegir bien desde la segunda pasada mejora algo.

## 31-12-2026 · Una regla de giro que no pone recibos boca abajo

Ayer vimos que el programa gira 180 grados algunos recibos que ya estaban derechos. Hemos probado 13 reglas nuevas (`turnrule.py`), con el criterio escrito antes, unas páginas para elegir y otras para comprobar. **La elegida cumple el criterio.** Aún no está en el paquete.

La regla: si la página se lee mal, cada línea se compara **consigo misma boca abajo** y vota. Solo se le da la vuelta si votan al menos 3 líneas y lo pide el 60 %. Para un cuarto de vuelta, la página de lado tiene que dar el doble de texto. La de hoy compara la mediana de 8 líneas y se deja engañar por dos o tres malas.

| 1.822 páginas derechas | La 18, hoy | La 18, nueva | Sin Wikipedia, hoy | Sin Wikipedia, nueva |
|---|---|---|---|---|
| Derechas que acaban giradas | 9 | 0 | 24 y 38 | 0 y 0 |
| Giradas a mano que no se enderezan | 1,66 % | 0,53 % | 3,37 y 4,74 % | 0,42 y 0,53 % |

- **En las páginas de comprobar**, con los cuatro modelos juntos: derechas giradas, de 1,24 a 0,25 %; giradas sin enderezar, de 2,67 a 0,75 %. Lo que quedaba en ese 0,25 % son tres fotos de WildReceipt que están tumbadas de verdad: las etiquetas no bastaban para saberlo y lo vimos mirándolas después. La tabla ya las quita.
- **En palabras, a la 18 le cambia poco**: +0,03 ± 0,03 en CORD y +0,37 ± 0,26 en recibos estropeados. A las dos versiones sin Wikipedia les devuelve 1,20 y 1,56 puntos en CORD, y su diferencia con la 18 y su gemela baja de −1,69 a −0,37.
- **En WildReceipt no mejora nada que se pueda distinguir**: la regla de hoy ya acertaba allí.

**Límites.** CORD, srd y las fotos estropeadas ya nos habían enseñado el fallo; solo WildReceipt era nuevo para esto. Los giros son de cuartos de vuelta exactos, hechos por nosotros. Cuesta 12,8 lecturas de línea por página en vez de 10,1, y menos búsquedas de renglones (1,18 y 1,27); los milisegundos están sin medir, porque hay un entrenamiento en marcha.

## 30-12-2026 · El modo rápido entero sin Wikipedia: empata, menos en CORD

Hemos rehecho desde cero el detector, los lectores, el corrector y las etiquetas de las fotos de CORU con los textos de dominio público (`stack.py`). Dos entrenamientos independientes por lado. **Cumple el criterio escrito antes de entrenar, pero salta la alarma en CORD.** No hay versión nueva y el examen no se ha abierto.

| Validación | Con (la 18) | Con, 2.º | Sin, 1.º | Sin, 2.º | Diferencia |
|---|---|---|---|---|---|
| **WildReceipt, 423 fotos** | 83,92 | 84,11 | 83,86 | 84,43 | +0,13 ± 0,36 |
| **Recibos estropeados** | 73,92 | 73,52 | 73,95 | 73,79 | +0,15 ± 0,35 |
| Fotos de tickets (srd) | 89,58 | 89,59 | 89,53 | 89,21 | −0,22 ± 0,21 |
| CORD, 800 páginas | 87,39 | 87,59 | 85,72 | 85,88 | −1,69 ± 0,34 |
| SROIE, 60 páginas | 94,11 | 94,81 | 94,74 | 94,76 | +0,29 ± 0,38 |

Deciden las dos primeras. El error suma el azar de las fotos y el de los entrenamientos.

- **Casi todo lo de CORD son recibos leídos boca abajo** (`turned.py`, mirado después del resultado). El programa gira por error 20 y 26 recibos derechos de 800 con las piezas nuevas; con las antiguas, 2 y 2. Sin girar nunca, la diferencia baja a −0,38 ± 0,16 (solo azar de las fotos).
- **La 18 publicada tiene el mismo fallo**, en 2 recibos de CORD y en 2 de las 256 fotos estropeadas. Quitar el giro no vale: hace falta para las fotos tumbadas, y eso está sin medir.
- **Un corrector de otro entrenamiento cuesta entre 0,7 y 1,6 puntos** en las cinco pruebas, en un solo caso. Cada lector debe ir con el suyo.

**Límites.** Dos entrenamientos por lado son pocos. La receta se ajustó con el que dio la 18, y eso favorece a Wikipedia. Los detectores nuevos dieron 5.456 y 6.383 pasos frente a 6.606 y 6.655; el que casi los iguala falla igual en CORD. Queda un rastro indirecto: las mayúsculas de las etiquetas de SROIE y el recorte de algunos renglones salieron de modelos antiguos.

## 30-12-2026 · Las pruebas de PP-OCRv6, con nuestros recibos

Repetimos las cuatro pruebas de acierto de su informe (`ppbench.py`). En 423 fotos variadas PP-OCRv6 small encuentra mejor el texto (Hmean 74,1 y 72,0) y lee mejor los trozos recortados (84,6 y 80,5). En líneas escaneadas de SROIE leemos mejor nosotros: 94,6 y 91,8. En CORD la diferencia no concluye. Ninguno de los dos cambia palabras raras por palabras conocidas.

**Lo nuevo es el tamaño.** Si la foto se reduce a 0,35×, nuestro detector baja de 70,5 a 44,0 y el de small, de 73,1 a 57,4. El detector no se había medido así. Tablas y límites en [validacion.md](validacion.md). No hay versión nueva.

También cambia el repositorio: los programas están en carpetas y cada versión se empaqueta sola al etiquetarla ([publicar.md](publicar.md)).

## 30-12-2026 · El paquete 0.3.0 lleva many-ocr-18 en el modo rápido

Lo que instala la gente lee ahora con many-ocr-18 en el modo rápido; antes era la 12. Cambian dos redes, el lector pequeño y el grande (`read_e.onnx` y `big_c.onnx`). El detector y el corrector son los mismos. La condición, escrita antes de medir: pasar las pruebas del paquete y no bajar más de 0,3 puntos en las 193 fotos de tickets (`pack18.py`). **Pasa.**

| 193 fotos de tickets | Palabras, F1 | Importes, F1 | Mediana por foto |
|---|---|---|---|
| many-ocr-18, rápido nuevo | 89,6 | 95,6 | 0,15 s |
| many-ocr-12, rápido de antes | 87,3 | 95,1 | 0,15 s |
| many-ocr-16, modo preciso | 88,4 | 95,4 | 0,25 s |
| PP-OCRv6 small | 90,1 | 95,9 | 1,58 s, otro día |

- **Contra la 12:** +2,28 ± 0,28 en palabras y +0,53 ± 0,27 en importes, en el mismo tiempo (146 y 150 ms, por turnos en un núcleo).
- **Contra PP-OCRv6 small:** −0,47 ± 0,35 en palabras. La diferencia era de 2,75.
- **El modo preciso no ha cambiado** (193 de 193 fotos, texto idéntico) **y ya no es el más preciso:** en estas fotos la 18 le gana por 1,14 ± 0,28, en recibos estropeados del examen por 4,36 ± 0,25, y en páginas de CORD quedan 84,7 y 84,9. Cuesta más tiempo y hoy no vemos una razón medida para usarlo.
- **Pruebas:** 9 de 9 de uso, y el mismo texto que el código de investigación en 160 de 160 recibos, en los dos modos.

**Límites.** Ningún lector se entrenó con estas 193 fotos, pero las hemos mirado muchas veces en validación: no son un examen nuevo. No hemos repetido con la 18 los tickets españoles ni la tabla completa de fotos estropeadas de [PRUEBAS.md](PRUEBAS.md). En fotos variadas de recibos hay que seguir contando con que PP-OCRv6 small lee mejor. Los textos dibujados con los que aprendió la 18 salen de Wikipedia (CC BY-SA), igual que los de la 12 y la 16.

## 30-12-2026 · Estudiar primero fotos sin etiqueta (JEPA) no ayuda

La idea, de Yann LeCun: antes de aprender a leer, la red estudia fotos sin saber qué pone y predice lo que falta de una línea tapada, en su propia representación y no en píxeles (`jepa.py`). Le dimos 25 minutos de eso y 6 millones de líneas con etiqueta. El control gastó el mismo tiempo de tarjeta solo en líneas con etiqueta: 9,15 millones. Dos nacimientos por brazo. Pedíamos ganar por 3 errores típicos en WildReceipt y en los dos nacimientos. **No pasa.** Todo es validación.

| Validación, media de dos | Control | Con JEPA | Diferencia |
|---|---|---|---|
| WildReceipt, textos encontrados (decide) | 83,22 | 82,71 | −0,51 ± 0,16 |
| CORD, 800 páginas, F1 | 86,17 | 86,36 | +0,20 ± 0,15 |
| SROIE, 60 páginas, F1 | 94,19 | 94,20 | +0,01 ± 0,19 |
| Fotos de tickets (srd), F1 | 88,77 | 88,79 | +0,02 ± 0,14 |
| Recibos estropeados, F1 | 71,92 | 71,58 | −0,34 ± 0,24 |

Por nacimientos, en WildReceipt: −0,14 ± 0,22 y −0,89 ± 0,22. A igual proporción de líneas impresas da lo mismo, −0,50 ± 0,16 (`samekeep.py`).

**Qué dice y qué no.** Con 25 minutos, este tamaño de lector y nuestros datos etiquetados, ese tiempo rinde más leyendo líneas con etiqueta. El lector con JEPA casi empata habiendo visto un tercio menos de líneas etiquetadas, así que algo aprende. No contesta qué pasaría con muchas más fotos sin etiqueta o con muy pocas etiquetas. Los errores cuentan la suerte de las fotos, no la de los nacimientos, y son solo dos.

## 30-12-2026 · Exigir la misma lectura en dos copias de la línea no ayuda

En cada paso, el lector veía la misma línea dos veces, con distinto desgaste y distintas franjas tapadas, y las dos lecturas tenían que coincidir ([CR-CTC](https://arxiv.org/abs/2410.05101), `long.py --twin 0.2`). El control es el lector de la 18: mismas pasadas de línea, mismos pasos y casi el mismo reloj (7.613 s y 7.571 s). Pedíamos ganar por 3 errores típicos en WildReceipt. **No pasa.** Todo es validación, una semilla.

| Validación | Control | Dos copias | Diferencia |
|---|---|---|---|
| WildReceipt, textos encontrados (decide) | 83,25 | 77,96 | −5,29 ± 0,29 |
| CORD, 800 páginas, F1 | 87,39 | 85,13 | −2,26 ± 0,39 |
| SROIE, 60 páginas, F1 | 94,11 | 93,12 | −1,00 ± 0,34 |
| Fotos de tickets (srd), F1 | 89,58 | 88,73 | −0,85 ± 0,22 |
| Recibos estropeados, F1 | 73,92 | 71,71 | −2,20 ± 0,41 |

**Casi toda la caída de WildReceipt es de confianza, no de lectura.** many-ocr no imprime las líneas que lee con poca seguridad, y ese corte se ajustó con lectores anteriores. El lector nuevo duda más: deja bajo el corte 2.619 líneas, y el control 1.830. Si los dos se quedan con la misma proporción de líneas, la diferencia baja a −0,64 ± 0,23; sin corte, a −0,20 ± 0,22 (`samekeep.py`). Sigue sin ganar. Además deja en blanco el 24 % de los recortes de una o dos letras que el control sí lee (`twin_why.py`); no sabemos cuántos eran texto de verdad.

**Límites.** El reparto por confianza se miró después de ver el resultado. No hemos repetido ese ajuste en CORD, SROIE ni recibos estropeados. A igual número de pasos, este lector ve la mitad de líneas distintas; pero con 16 millones de pasadas tampoco supera al control con 8 millones (82,6 y 83,0 a igual proporción). No probamos otros pesos ni las franjas por separado. La idea se deja aquí.

**Qué cambia en la forma de medir.** Desde ahora, los lectores se comparan también a igual proporción de líneas impresas, para no confundir leer peor con dudar más. El criterio que decide sigue siendo el escrito antes de cada prueba.

## 30-12-2026 · many-ocr-18: el mismo lector, con más horas

**El mejor resultado hasta ahora viene de entrenar más, no de cambiar el modelo.** many-ocr-18 es la 17 con su lector pequeño entrenado con 16 millones de líneas en lugar de una pasada, y con las etiquetas completas de SROIE. El detector, el corrector y el lector grande no cambian. Se eligió en validación y se examinó una vez (`exam18.py`). Tenía que ganar a la 12 en páginas de CORD por 2 errores típicos y no perder más de 0,3 en SROIE. **Pasa.**

| Examen | many-ocr-12 | many-ocr-18 | Diferencia | PP-OCRv6 small |
|---|---|---|---|---|
| Páginas de SROIE, F1 | 88,2 | 92,7 | +4,5 | 88,1 |
| Páginas de CORD, F1 | 82,7 | 84,7 | +2,0 ± 0,7 | 84,6 |
| Líneas de SROIE sin errores | 87,0 % | 91,6 % | +4,6 ± 0,5 | 84,7 % |
| Líneas de CORD sin errores | 77,2 % | 83,5 % | +6,3 ± 0,9 | 66,4 % |
| Líneas sintéticas sin errores | 85,2 % | 89,6 % | +4,3 ± 0,4 | 87,4 % |
| ms por página, mediana | 177 | 163 | por turnos | 3.235, otro día |

- **Contra PP-OCRv6 small:** gana en páginas de SROIE (+4,6 ± 0,3) y queda igual en CORD.
- **En recibos estropeados por nosotros ya no perdemos** (`worn18.py`, 200 recibos del examen, movidos, borrosos o encogidos): 72,4 de F1 frente a 70,6, +1,8 ± 0,4. La 16 perdía por 2,6. La ventaja está en los de SROIE (+2,3 ± 0,5); en los de CORD empatan (−0,5 ± 0,8).
- **OCRia-nano-1.5 sigue por delante en líneas de CORD:** 85,8 % frente a 83,5 %, con la salvedad de siempre sobre sus datos.

**Límites.** Hemos entrenado con otros recibos de SROIE, y eso ayuda en SROIE. No quedan fotos variadas sin usar para confirmarla: en WildReceipt solo hay validación. Es un entrenamiento, aunque otros dos largos (`lo_10` y `lb_10`) mejoran también en validación. Aprendió con textos de Wikipedia, como todas. La difusión no explica nada de la mejora. **Los modelos descargables no han cambiado:** siguen siendo la 12 y la 16.

## 30-12-2026 · Más fotos no ayudan, y las etiquetas completas no son gratis

Tres lectores de 16 millones de líneas con la misma semilla (`whole.py`), en validación.

| Validación | Datos de antes, etiquetas completas | Con más fotos, completas | Con más fotos, cortadas |
|---|---|---|---|
| WildReceipt, textos encontrados (decide) | 83,25 | 83,02 | 83,45 |
| CORD, 800 páginas, F1 | 87,39 | 86,31 | 87,15 |
| SROIE, 60 páginas, F1 | 94,11 | 93,69 | 91,26 |
| Fotos de tickets (srd), F1 | 89,58 | 88,99 | 89,52 |
| Recibos estropeados, F1 | 73,92 | 72,85 | 74,53 |

- **Más fotos: se cierra.** −0,22 ± 0,25 en WildReceipt, después de +0,61 ± 0,27 con la primera semilla. Dos intentos y ninguno llega a 3 errores típicos. Eran 6.024 fotos más, tickets portugueses y 400.000 líneas dibujadas.
- **Etiquetas completas: se quedan, pero no son una mejora general.** −0,42 ± 0,22 en WildReceipt; solo se descartaban si bajaban más de 2 errores típicos. Ganan 2,4 ± 0,4 en SROIE y pierden 0,8 ± 0,3 en CORD y 1,7 ± 0,4 en recibos estropeados. No sabemos por qué; con una semilla puede ser el azar del entrenamiento.

**En marcha, dos ideas nuevas.** Leer cada línea dos veces con distinto desgaste y exigir la misma respuesta ([CR-CTC](https://arxiv.org/abs/2410.05101), `long.py --twin`), a igual tiempo de tarjeta. Y estudiar primero fotos sin etiqueta, prediciendo lo tapado (JEPA, `jepa.py`), con dos nacimientos y su control.

## 29-12-2026 · Un lector sin textos de Wikipedia acierta lo mismo

**Pasa el criterio escrito antes de mirar.** Las líneas dibujadas usaban textos de Wikipedia (CC BY-SA). Las hemos vuelto a dibujar con 140 libros antiguos de Gutenberg, 146 leyes del BOE y 80 documentos del Federal Register, con el mismo código, las mismas letras y el mismo número de líneas (`pd_texts.py`, `pd.py`). Cuatro lectores contra cuatro, con la receta de many-ocr-17. Decidía WildReceipt (423 fotos de validación): **+0,20 ± 0,16**, de 77,68 % a 77,88 %. Se aceptaba si la diferencia menos 2 errores típicos quedaba por encima de −1,0; queda en −0,12.

| Validación | Con Wikipedia | Sin Wikipedia | Diferencia |
|---|---|---|---|
| WildReceipt, textos encontrados (decide) | 77,68 | 77,88 | +0,20 ± 0,16 |
| CORD, 800 páginas, F1 | 84,81 | 84,67 | −0,14 ± 0,13 |
| SROIE, 60 páginas, F1 | 90,21 | 90,23 | +0,02 ± 0,19 |
| Fotos de tickets (srd), F1 | 87,63 | 87,37 | −0,26 ± 0,13 |
| Recibos estropeados por nosotros, F1 | 68,63 | 67,95 | −0,67 ± 0,18 |
| Líneas dibujadas con Wikipedia | 87,43 | 85,92 | −1,52 ± 0,21 |
| Líneas dibujadas con los textos nuevos | 86,79 | 87,84 | +1,05 ± 0,20 |

- **Aceptado no quiere decir mejor.** En fotos reales no se distinguen.
- **En recibos estropeados baja 0,67, y no sabemos si es por los textos.** Cada lado sale de dos entrenamientos desde cero. Con Wikipedia uno da 69,5 y el otro 67,7; sin ella, 68,3 y 67,6. El error de la tabla solo cuenta el azar de las fotos, no el del entrenamiento.
- **Cada lado gana en sus propias líneas dibujadas,** como se esperaba.
- **Comprobado en las líneas nuevas:** entre el 0,04 y el 0,2 % de las que tienen tres palabras seguidas coinciden con trozos que están en Wikipedia y no en los textos nuevos. En las antiguas eran entre el 45 y el 94 %.

**Qué versiones usaron Wikipedia: todas, de many-ocr-01 a many-ocr-17.** También las tres cuyos pesos se han podido descargar: la 11, la 12 y la 16.

**Límites.** Solo se ha rehecho el lector pequeño. Las páginas de CORD, SROIE, srd y recibos estropeados se leyeron con la ayuda del mismo lector grande en los dos lados, y ese sí estudió Wikipedia; WildReceipt y las líneas miden el lector solo. También la usaron el detector, el corrector y los lectores que etiquetaron las fotos de CORU. No hay versión nueva, y nada de esto viene de la difusión.

## 29-12-2026 · Corrección: SROIE nos llegaba cortado en la primera coma

**La ventaja de casi 5 puntos en recibos escaneados era sobre todo un error de las etiquetas.** Usamos una [copia de SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) que corta cada transcripción en su primera coma. En la foto pone «No.2, Jalan Temenggung 19/9,» y la etiqueta dice «NO.2». En 53.012 líneas no hay ni una coma; en las transcripciones completas, 2.652 líneas la llevan y falta el 5 % de las palabras. [Otro proyecto](https://github.com/levantolabs/extract-bench/blob/main/datasets/sroie/CARD.md) ya había visto lo mismo en la parte de examen.

Nos afectó dos veces: el examen contaba como fallo leer la línea entera, y nuestros lectores habían aprendido de esas etiquetas a pararse en la coma. Los rivales, que no, salían perjudicados.

Hemos recuperado las transcripciones completas y corregido otra vez **las mismas lecturas guardadas**, sin leer nada de nuevo (`sroie_full.py`, `sroie_rescore.py`, `whole_tables.py`). Páginas enteras del examen, F1:

| Lector | SROIE, etiquetas cortadas | SROIE, etiquetas completas | Diferencia con PP-OCRv6 small, corregida |
|---|---|---|---|
| many-ocr-11 | 88,6 | 88,9 | +0,8 ± 0,3 |
| many-ocr-16 | 88,6 | 88,9 | +0,8 ± 0,3 |
| many-ocr-17 | 88,5 | 88,5 | +0,4 ± 0,3 |
| many-ocr-12 | 87,9 | 88,2 | +0,1 ± 0,3 |
| PP-OCRv6 small | 83,7 | 88,1 | |
| PP-OCRv6 tiny | 75,4 | 79,0 | −9,0 ± 0,3 |
| Tesseract 5 | 70,1 | 74,2 | −13,9 ± 0,7 |

- **many-ocr-12 empata con PP-OCRv6 small en SROIE; antes decíamos que ganaba por 4,2 puntos.** La 11 y la 16 ganan por 0,8, no por 4,9.
- **Los tiempos no cambian:** la 12 tarda 150 ms por página y PP-OCRv6 small, 3.235.
- **En recibos estropeados del examen ya no hay empate:** many-ocr-16 pierde contra PP-OCRv6 small por 2,6 ± 0,5 (68,0 frente a 70,6). `results/worn_exam.csv` conserva las notas antiguas.
- **En líneas sueltas** la 12 acierta el 87,0 %, PP-OCRv5 latin el 85,0 % y OCRia el 84,1 %. De las 155 líneas que estaban cortadas, la 12 lee entera el 24 %, PP-OCRv6 small el 69 % y OCRia el 70 %.
- **CORD, WildReceipt y las demás fotos no cambian:** no usan esas etiquetas al medir.
- many-ocr-16 no guardó sus lecturas de líneas, así que ahí no tiene nota corregida.

Las entradas anteriores conservan sus números de SROIE, medidos con las etiquetas cortadas. Las tablas del README y las gráficas llevan los corregidos.

**Qué sigue.** Dos lectores iguales, uno con etiquetas cortadas y otro con las completas, para saber cuánto costó el error al aprender (`whole.py`).

## 29-12-2026 · Más fotos: mejora pequeña que no llega al listón

**No pasa.** Dos lectores estudian 28 millones de líneas cada uno: `lo_10` con los datos de siempre y `lb_10` con más (6.024 fotos de recibos, tickets portugueses y 400.000 líneas dibujadas). Decidía WildReceipt (423 fotos) a 3 errores típicos: **+0,61 ± 0,27**, de 82,4 % a 83,0 %. Son 2,3.

| Millones de líneas | Datos de siempre | Con más datos |
|---|---|---|
| 4 | 81,47 % | 82,85 % |
| 8 | 82,09 % | 83,42 % |
| 12 | 82,63 % | 83,67 % |
| 16 | 82,92 % | 83,55 % |
| 20 | 82,97 % | 83,05 % |
| 24 | 82,60 % | 82,98 % |
| 28 (el que decide) | 82,37 % | 82,98 % |

- **Con más datos va por delante en toda la curva, pero las dos dejan de subir hacia la mitad.** La variedad nueva no evita el tope. Las copias intermedias vienen del mismo entrenamiento: no son pruebas independientes.
- **En CORD (800 páginas)** el lector con más datos saca 87,3 y el otro 86,3; no decidía.
- **En SROIE parecía perder 1,9 puntos.** Al buscar el motivo apareció el corte en la coma. Con las etiquetas completas la diferencia es +0,28 ± 0,32.

**Límites.** Una semilla por lector. Las líneas dibujadas nuevas también usan textos de Wikipedia. No hay versión nueva, y la mejora no viene de la difusión.

## 29-12-2026 · Más horas ayudan, pero el tope llega pronto

**Pasa el listón fijado antes de mirar, con una sola semilla** (`long.py`, `v53_prep.py`). El mismo lector estudia 28 millones de líneas en lugar de unos 3,5 millones, con los datos de siempre. Decidía WildReceipt (423 fotos de validación) a 3 errores típicos: **+1,41 ± 0,25**, de 81,0 % a 82,4 % de textos encontrados.

Copias guardadas durante el mismo entrenamiento, comparadas con el lector de 3,5 millones:

| Líneas estudiadas | Textos encontrados | Diferencia | Validación interna |
|---|---|---|---|
| 4 millones | 81,47 % | +0,51 ± 0,22 | 0,908 |
| 8 millones | 82,09 % | +1,13 ± 0,22 | 0,921 |
| 12 millones | 82,63 % | +1,67 ± 0,23 | 0,931 |
| 16 millones | 82,92 % | +1,96 ± 0,23 | 0,937 |
| 20 millones | 82,97 % | +2,01 ± 0,24 | 0,938 |
| 24 millones | 82,60 % | +1,64 ± 0,26 | 0,943 |
| 28 millones (el que decide) | 82,37 % | +1,41 ± 0,25 | 0,946 |

- **Desde los 12 millones ya no sube con claridad en fotos.** La validación interna, en cambio, sigue subiendo hasta el final.
- **Quizá al final empeora.** El lector final queda 0,59 ± 0,18 por debajo de la copia de 20 millones, pero esa copia se señala después de ver la tabla: es una pista, no una prueba. Podría estar aprendiéndose de memoria sus datos; no lo hemos comprobado.
- **No elegimos la copia de 20 millones.** La regla era juzgar la última.

**Límites.** Una semilla. Faltan las otras pruebas de validación (CORD, SROIE, recibos estropeados) y el tiempo por página. No hay versión nueva. La mejora no viene de la difusión.

## 29-12-2026 · Al lector le faltaba entrenamiento

**Pasa el listón fijado antes de mirar, con una sola semilla** (`v52_prep.py`). El mismo lector, con las mismas líneas, estudia las líneas nuevas ocho veces en lugar de una y con pasos el doble de grandes. Decidía WildReceipt (423 fotos) a 3 errores típicos. Diferencias contra el lector de una pasada:

| Prueba (validación) | Ocho pasadas | Ocho pasadas y guía letra a letra |
|---|---|---|
| WildReceipt, textos encontrados | **+3,27 ± 0,26** (de 77,7 % a 81,0 %) | +3,71 ± 0,28 |
| CORD, 800 páginas | +0,89 ± 0,20 | +0,88 ± 0,23 |
| SROIE, 60 páginas | +1,21 ± 0,26 | +0,95 ± 0,21 |
| 193 fotos de otros recibos | +0,77 ± 0,17 | +0,63 ± 0,17 |
| Recibos estropeados | +2,53 ± 0,28 | +3,05 ± 0,28 |

- **Sube en todas las pruebas, sin perder en ninguna.** No cuesta nada al leer: el lector es igual de grande. El tiempo por página no se ha vuelto a medir.
- **La guía no llega al listón.** Es un segundo lector, letra a letra, que solo existe al entrenar. Suma 0,44 ± 0,21 en WildReceipt; hacían falta 3 errores típicos.
- **También memoriza mejor lo difícil.** De las fotos de CORU ya estudiadas lee sin errores el 74,7 %; antes, el 62 %.
- **Ideas en duda.** Varias ideas anteriores se cerraron tras una sola pasada. Si la mejora se repite, habrá que volver a probarlas.

**Límites.** Una semilla, y dos cambios a la vez: más pasadas y pasos más grandes. No hay versión nueva. La mejora no viene de la difusión.

**Las etiquetas de las fotos nuevas tienen dos defectos** (`label_look.py`), anotados antes de ver qué lector gana:

- En los tickets portugueses se pierden acentos: 6 líneas dicen «Incluído» y 167 «Incluido». En la muestra que hemos mirado, la foto sí lleva el acento.
- En esos mismos tickets, 3.322 líneas tienen punto antes de dos cifras finales y 3.955 tienen coma. Algunos puntos son de verdad; en la muestra, al menos uno era una coma mal leída.

Si los datos nuevos no ayudan, esta es una explicación posible y habrá que probarla limpiando las etiquetas.

## 29-12-2026 · Segunda semana: más entrenamiento y más datos

El experimento sigue una semana más, hasta el 6 de enero. Se prueban dos cosas por separado: entrenar más tiempo y entrenar con más fotos.

**Por qué.** `fit.py` lee, sin estropearlas, líneas que el lector ya ha estudiado. Falla el 5,5 % de las de SROIE y el 38 % de las de CORU, y el lector grande falla lo mismo. No parece cuestión de tamaño.

**Qué entrena** (`long.py`, criterio escrito antes de mirar). Dos lectores iguales, con el mismo punto de partida y 28 millones de líneas leídas cada uno, ocho veces más que la prueba larga anterior:

- El primero usa las líneas de siempre: 618.248 distintas. Contra la prueba de 3,5 millones dice si ayuda el **tiempo**.
- El segundo añade datos nuevos. Contra el primero dice si ayudan los **datos**.

**Datos nuevos** (`big.py`):

- 6.024 fotos de recibos de CORU / ReceiptSense (CC BY 4.0) que no se habían usado. Su página anuncia 12.600; el archivo trae 6.024.
- Facturas y tickets portugueses de Cruz y Castelli (CC BY 4.0), con coma decimal, como los españoles.
- 400.000 líneas dibujadas nuevas, con 76.285 trozos más de Wikipedia, la mitad en español.

Las fotos las recorta nuestro detector y las lee nuestro jurado. Una línea entra solo si PP-OCRv6 small, por su cuenta, lee casi lo mismo (menos del 15 % de las letras distintas). La regla es la del [artículo de OCRia](https://arxiv.org/abs/2611.38018).

**Fuera a propósito:** las colecciones IDL y PDFA de Pixparse, con millones de páginas. Sus fichas no indican una licencia que permita entrenar y publicar.

**Límites.** Una sola semilla de cada uno. Si algo gana, se repite con otra antes de publicar versión.

## 29-12-2026 · Se puede aprender un país en un solo núcleo, en doce minutos y medio

La receta lenta de la entrada anterior, repetida con cuatro sorteos nuevos de unos 50 tickets turcos (`quick.py`).

| Lector | 3.000 recortes turcos, contra el de partida | WildReceipt, contra el de partida |
|---|---|---|
| La receta, en tarjeta gráfica | +10,94 ± 0,76 | −0,52 ± 0,19 |
| **La misma, en un núcleo** | +10,77 ± 0,78 | −0,78 ± 0,19 |
| Parche pequeño (36.117 números) | +10,27 ± 0,71 | −1,39 ± 0,21 |
| Solo la última capa | +9,43 ± 0,66 | −1,37 ± 0,20 |

- **Un núcleo vale.** Contra la tarjeta gráfica pierde 0,17 ± 0,18, dentro de lo permitido. Los 400 pasos tardan 752 segundos.
- **El parche no pasa.** Gana a mover solo la última capa por 0,85 ± 0,28, justo por encima de 3 errores típicos, pero olvida bastante más que la receta completa.
- **El olvido sale peor que la primera vez.** Con los sorteos nuevos la receta baja 0,52 ± 0,19 en WildReceipt; con los anteriores bajaba 0,22 ± 0,21. La cifra buena era en parte suerte.

## 29-12-2026 · Aprender más despacio evita casi todo el olvido

**Pasa todo lo que se había fijado antes de mirar** (`quick.py`, los mismos cuatro sorteos de unos 50 tickets turcos). Dos remedios contra el olvido, por separado: aprender tres veces más despacio, o pedir al lector que en las líneas antiguas siga diciendo lo que decía antes. Decidía WildReceipt (423 fotos), cada remedio contra el ajuste rápido de la entrada anterior, a 3 errores típicos.

| Lector | WildReceipt, contra el ajuste rápido | WildReceipt, contra el de partida | 3.000 recortes turcos, contra el de partida | CORD, 800 páginas |
|---|---|---|---|---|
| Ajuste rápido | | −0,68 ± 0,20 | +11,30 ± 0,85 | −0,23 ± 0,16 |
| **Tres veces más despacio** | +0,46 ± 0,11 | −0,22 ± 0,21 | +10,75 ± 0,77 | +0,41 ± 0,17 |
| Conservar lo que decía | +0,21 ± 0,10 | −0,47 ± 0,18 | +11,47 ± 0,82 | +0,07 ± 0,15 |

- Aprender más despacio cumple las tres condiciones: recupera WildReceipt, no baja en CORD y conserva casi toda la mejora en tickets turcos. Sigue costando menos de un minuto de tarjeta gráfica (RTX 2060).
- Conservar lo que decía no llega al listón.
- **No es gratis del todo.** Más despacio baja 0,56 ± 0,19 en recibos estropeados y 0,28 ± 0,10 en 193 fotos de otros recibos. No eran condiciones, pero están ahí. En WildReceipt, los tríos de letras seguidas también bajan un poco (−0,22 ± 0,09).
- PP-OCRv6 small sigue por delante en esos recortes turcos: 75,6 % contra 72,9 %, sin haberlos estudiado.

**Límites.** Es el mejor de dos remedios, medido en sorteos y fotos ya usados, así que hay que repetirlo. Un solo país y líneas ya cortadas. No hay versión nueva.

**En marcha:** la misma receta con cuatro sorteos nuevos, y dos preguntas. ¿Basta con mover 36.117 números de 1.132.717, como un parche pequeño por país? Su control mueve solo la última capa. ¿Y se puede aprender sin tarjeta gráfica, en un solo núcleo de procesador, y en cuántos minutos?

## 29-12-2026 · Aprender un país en menos de un minuto funciona, pero el lector olvida

**Pasa lo que decidía y falla la segunda condición** (`quick.py`, cuatro sorteos de unos 50 tickets turcos). El lector ya terminado estudia 400 pasos más en la tarjeta gráfica (RTX 2060): menos de un minuto, en vez de seis. El control hace los mismos pasos con el mismo número de líneas de SROIE. Decidía «50 tickets con repaso contra el control», a 3 errores típicos: sale +12,20 ± 0,83.

| Lector | 3.000 recortes turcos | Contra el de partida | WildReceipt | CORD, 800 páginas |
|---|---|---|---|---|
| De partida | 62,1 % | | | |
| Control: SROIE con repaso | 61,2 % | −0,90 ± 0,35 | −0,70 ± 0,17 | no medido |
| **50 tickets con repaso (decide)** | 73,4 % | +11,30 ± 0,85 | −0,68 ± 0,20 | −0,23 ± 0,16 |
| 50 tickets y nada más | 75,1 % | +12,93 ± 0,95 | −12,24 ± 0,47 | −1,68 ± 0,26 |
| Media de pesos entre el de partida y el anterior | 71,8 % | +9,64 ± 0,69 | −0,53 ± 0,23 | +0,72 ± 0,18 (dos sorteos) |
| El entrenamiento largo con 50 tickets | 72,3 % | +10,15 ± 0,86 | no comparado | no comparado |
| PP-OCRv6 small | 75,6 % | +13,48 ± 1,34 | | |

- Con los 50 tickets y nada más, el lector se queda a medio punto de PP-OCRv6 small en tickets turcos. Él sí los ha estudiado y PP-OCRv6 small no.
- Ese mismo lector se estropea para lo demás: pierde 12 puntos en WildReceipt. Sirve para quien solo lea tickets de un país, no como lector general.
- Repasar líneas antiguas evita casi todo el olvido, pero no todo: 0,68 puntos en WildReceipt, más de los 2 errores típicos permitidos. El control pierde lo mismo, así que olvida por el entrenamiento corto, no por los tickets turcos. También baja 1,16 ± 0,21 en recibos estropeados.
- No es solo memoria: sin los recortes cuyo texto ya estaba en los 50 tickets, gana 9,86 ± 0,87 con repaso.

**Límites.** Son los mismos 3.000 recortes de la entrada anterior, líneas ya cortadas y un solo país. Los tiempos son de tarjeta gráfica: en procesador no está medido. No hay versión nueva.

**En marcha:** dos remedios contra el olvido, con los mismos sorteos: aprender tres veces más despacio, o pedir al lector que en las líneas antiguas siga diciendo lo que decía antes.

## 29-12-2026 · Con unos 50 tickets basta para aprender un país

**Pasa el listón** (`few.py`, dos semillas, cada una con tickets distintos). El mismo lector estudió unos 10, 50 o 200 tickets turcos, repetidos hasta el mismo número de líneas. El control repitió líneas reales de SROIE. Se mide en 3.000 recortes de otros tickets turcos. Decidía «50 tickets contra el control», a 3 errores típicos.

| Lector | Líneas exactas | Contra el control | Importes con coma (767) |
|---|---|---|---|
| Control, sin tickets turcos | 62,2 % | | 44,4 % |
| Con unos 10 tickets | 69,8 % | +7,58 ± 0,70 | 61,2 % |
| **Con unos 50 (decide)** | 72,3 % | **+10,10 ± 0,89** | 65,1 % |
| Con unos 200 | 72,6 % | +10,40 ± 0,84 | 64,0 % |
| PP-OCRv6 small | 75,6 % | +13,43 ± 1,34 | 73,1 % |
| PP-OCRv6 tiny | 60,9 % | −1,27 ± 1,32 | 57,9 % |
| Tesseract 5 (español e inglés, sin turco) | 43,4 % | −18,73 ± 1,61 | 35,2 % |

- De 50 a 200 tickets no se nota diferencia (0,30 ± 0,35). De 10 a 50, sí (2,52 ± 0,43).
- No es solo memoria: quitando los recortes cuyo texto ya estaba en los 50 tickets, sigue ganando 9,12 ± 0,92 al lector sin tickets turcos (`quick.py leak`). Las tiendas sí pueden repetirse.
- Fuera de casa no cambia casi nada con 50 tickets: WildReceipt +0,05 ± 0,15, CORD +0,14 ± 0,13. En las 60 páginas de SROIE baja 0,35 ± 0,14.
- PP-OCRv6 small sigue 3,33 ± 1,22 puntos por delante, sin haber estudiado estos tickets.

**Límites.** Los datos no dicen dónde acaba cada ticket: «un ticket» es aquí un bloque de 14 recortes seguidos, así que la cuenta es aproximada. Son líneas ya recortadas, de un solo país y sin las que llevan letras que no tenemos. Los porcentajes no se comparan con los de los otros 3.000 recortes de la entrada anterior. No hay versión nueva: esto dice que pedir 50 tickets españoles tiene sentido, no cuánto se ganaría con ellos.

**En marcha** (`quick.py`): aprender un país sin repetir el entrenamiento largo. El lector ya terminado estudia solo los 50 tickets durante 400 pasos, con o sin repaso de líneas antiguas. El control hace los mismos pasos con SROIE. Cuatro sorteos de tickets. También mide cuánto olvida.

## 29-12-2026 · Los tickets turcos enseñan a leer tickets turcos, no los demás

**No pasa el listón** (`turk.py`, dos semillas). El lector estudió 12.260 recortes de tickets turcos, cuatro veces cada uno. El control repitió el mismo número de líneas reales de SROIE. Decidían 423 fotos de WildReceipt, a 2,5 errores típicos.

| | Contra el control | Contra el lector sin estos datos |
|---|---|---|
| Textos encontrados, WildReceipt (decide) | +0,26 ± 0,16 | +0,48 ± 0,15 |
| Líneas de 3.000 recortes turcos nuevos | +12,35 ± 0,82 | +11,8 (sin error calculado) |
| Importes con miles, 743 recibos de CORD | +1,48 ± 0,29 | no comparado |
| Recibos estropeados, modo rápido | +0,1 (sin error calculado) | +0,02 ± 0,18 |

- La diferencia que decidía se queda en 1,6 errores típicos. No hay versión nueva.
- En casa sube mucho: de 75,6 % a 87,9 % de líneas sin ningún error. Las tiendas pueden repetirse entre entrenamiento y prueba, así que parte de esa subida puede ser memoria.
- Los importes con miles de CORD suben 5 errores típicos, pero esa tabla no era la que decidía. Es una pista, no una mejora demostrada.

**Las versiones publicadas ante un país nuevo.** Para many-ocr-12 y para los otros OCR esos 3.000 recortes son nuevos, y nadie ha elegido nada con ellos. Son líneas ya recortadas, de un solo país, sin las que llevan letras que no tenemos (una de cada cuatro).

| Lector | Líneas exactas | Importes con coma (1.237) |
|---|---|---|
| PP-OCRv6 small | 87,9 % | 91,4 % |
| PP-OCRv5 latin mobile | 85,8 % | 86,2 % |
| PP-OCRv6 tiny | 76,6 % | 79,1 % |
| El lector de many-ocr-17, media de dos semillas | 76,1 % | 72,2 % |
| many-ocr-12 | 76,0 % | 73,5 % |
| Tesseract 5 (español e inglés, sin turco) | 46,2 % | 47,1 % |

- PP-OCRv6 small nos saca 12,0 ± 1,0 puntos. Con PP-OCRv6 tiny empatamos en líneas y perdemos en importes con coma (5,7 ± 1,9).
- De los 721 fallos de many-ocr-12, 342 son solo de signos: lee `*12.50` donde pone `*12,50`. Es el mismo problema que vimos en el ticket español.

**En marcha** (`few.py`): ¿cuántos tickets reales hacen falta para aprender un país? El mismo lector estudia unos 10, 50 o 200 tickets turcos, repetidos hasta el mismo número de líneas, contra el mismo control. Se mide en otros 3.000 recortes que esos lectores no han visto. Así sabremos si pedir 50 tickets españoles tiene sentido.

## 29-12-2026 · Mirar la línea entera solo donde hay duda no llega al listón

**Negativo** (`v46_prep.py`, dos semillas). La línea entera solo opinaba en las franjas donde el lector duda. El control repartía la misma cantidad de mirada por toda la línea, sin saber dónde está la duda. Decidían los importes con miles de 800 recibos de CORD, a 2,5 errores típicos.

| | Contra el control | Contra el lector sin puerta |
|---|---|---|
| Importes con miles, CORD (decide) | +0,39 ± 0,22 | +0,50 ± 0,24 |
| Importes con dos decimales, CORD (79 recibos) | −2,26 ± 1,27 | +1,83 ± 1,37 |
| Textos encontrados, 423 fotos de WildReceipt | +0,65 ± 0,14 | +0,15 ± 0,12 |
| Recibos estropeados, modo rápido | no comparado | −0,45 ± 0,14 |

- La diferencia que decidía se queda en 1,8 errores típicos. Como estaba escrito antes de mirar, la vía se cierra.
- Saber dónde está la duda sí vale más que repartir la mirada a ciegas: se ve en WildReceipt. Pero contra no poner puerta no gana ahí, y en recibos estropeados pierde.
- Con esto son tres rondas sin mejora. Toca buscar datos nuevos, no más arquitectura.

**Fuente nueva: tickets turcos fotografiados con el móvil** ([Turkish Receipt Dataset](https://github.com/SCU-CENG/Receipt-Dataset)). Son 21.315 recortes de 1.068 tickets con su texto. Los importes llevan coma decimal, como en España: hay 4.928 recortes con coma entre cifras. Nuestro alfabeto puede escribir 15.320 recortes; el resto lleva sobre todo la İ, la Ş o la Ğ. La licencia es MIT según su página. El archivo de licencia que incluyen conserva el nombre de otra empresa, copiado de otro proyecto, y lo dejamos dicho. No publicamos ninguna de sus imágenes.

**En marcha** (`turk.py`), con dos semillas:

- El lector que ve la línea entera estudia también 12.260 de esos recortes, cuatro veces cada uno. El control repite el mismo número de líneas reales de SROIE. Decide WildReceipt: ¿los tickets turcos enseñan a leer **otros** tickets?
- Los 3.000 últimos recortes quedan aparte y nunca se entrena con ellos. Para las versiones publicadas y para los otros OCR son fotos nuevas, con las que nadie ha elegido nada. Ahí se comparan la 12, la 17, PP-OCR y Tesseract.

## 29-12-2026 · La difusión tampoco sirve como maestra

**Segundo y último intento, negativo** (`v45_prep.py`, dos semillas). Mientras el lector que ve la línea entera se entrena, una cabeza de difusión reconstruye letras tapadas; después se tira. El control es la misma cabeza con todo tapado, es decir, sin difusión.

| 423 fotos de WildReceipt | Textos encontrados | Contra el control |
|---|---|---|
| Cabeza con difusión | 78,10 % | −0,06 ± 0,11 |
| Cabeza sin difusión (control) | 78,16 % | |
| Sin cabeza | 77,76 % | −0,40 ± 0,14 |

- Pedíamos ganar al control por dos errores típicos, y empata. En el modo rápido completo pasa lo mismo: en CORD, −0,02 puntos entre una y otra.
- La cabeza en sí parece ayudar algo al lector suelto, con difusión o sin ella. Es una comparación secundaria, y en el modo rápido completo no se nota en CORD (−0,1 ± 0,1). No da para una versión.
- Con este son dos fallos: la vía se cierra.

**Leer varios renglones a la vez ahorra poco** (`batch_ms.py`, sin entrenar). Una página pide decenas de lecturas sueltas. En un núcleo, con renglones del mismo ancho, que es el caso más favorable:

| ms por renglón | De uno en uno | De ocho en ocho | Ahorro |
|---|---|---|---|
| Lector pequeño | 0,74 | 0,65 | 12 % |
| Lector pequeño que ve la línea entera | 1,04 | 0,88 | 15 % |
| Lector grande | 1,47 | 1,36 | 8 % |

En una página los renglones miden distinto y habría que rellenarlos, así que el ahorro real sería menor. No seguimos por ahí.

**En marcha: mirar la línea entera solo donde hay duda** (`v46_prep.py`). El lector que ve la línea entera gana palabras, pero pierde cifras frente al mismo lector sin esa mirada. Una cifra no se deduce del resto del renglón, así que ahora la línea solo opina en las franjas donde el lector duda. El control reparte la misma cantidad de mirada por toda la línea, sin saber dónde está la duda.

## 29-12-2026 · many-ocr-17: gana en todo lo anterior y el examen no lo confirma

**many-ocr-17** es el modo rápido con el lector que ve la línea entera y el lector grande reentrenado. El detector y el corrector no cambian. Llegó al examen por una regla escrita antes de mirar, y **no sustituye a la 12**.

**1. La confirmación, sí.** En 844 fotos de WildReceipt que no habían servido para elegir ningún lector (`confirm17.py`), modo rápido completo:

| | Textos encontrados | Tríos de letras (F1) |
|---|---|---|
| Modo rápido publicado (12) | 78,4 % | 82,2 |
| **Candidata (17)** | **79,1 %** (+0,72 ± 0,19) | 82,6 (+0,47 ± 0,10) |
| Otra semilla | 79,2 % (+0,77 ± 0,18) | 82,6 (+0,47 ± 0,10) |

Pedíamos tres errores típicos; hay 3,8.

**2. El examen, no.** Una sola vez (`exam17.py`). Para sustituir a la 12 tenía que ganar en páginas de CORD, con cuyos recibos nunca entrenamos, por dos errores típicos:

| | many-ocr-12 | many-ocr-17 | Diferencia |
|---|---|---|---|
| Páginas de CORD (100), F1 | 82,7 | 83,3 | +0,54 ± 0,59 |
| Páginas de SROIE (353), F1 | 87,9 | 88,5 | **+0,53 ± 0,10** |
| Líneas de CORD (1.292) | 77,2 % | 78,1 % | +0,9 ± 0,8 |
| Líneas de SROIE (3.000) | 86,4 % | 87,1 % | +0,7 ± 0,4 |
| Líneas sintéticas (4.000) | 85,2 % | 85,0 % | −0,3 ± 0,4 |
| ms por página, mediana, medidas por turnos | 173 | 193 | +12 % |

- Cien recibos de CORD son pocos: en 800 de validación la mejora era de +1,0 ± 0,2, y el examen no la contradice, pero tampoco la demuestra. El listón estaba escrito y no se mueve.
- La mejora clara, la de SROIE, es en recibos parecidos a los de entrenamiento.
- Ese día la 12 tardó 173 ms por página; en su propio examen, 150. Solo se pueden comparar los tiempos medidos por turnos.

**Los importes, explicados a medias** (`amounts_why.py`). La caída de 2,3 ± 1,7 contra la 12 se apoyaba en muy poco: en los 800 recibos solo hay 385 importes con dos decimales, en 79 recibos. La 17 acierta casi los mismos (274 y 261 según la semilla, frente a 268) e imprime más falsos. En los 5.016 precios con miles, lo normal en Indonesia, gana 0,9 ± 0,3. Esa segunda cuenta la elegimos después de mirar. Contra el mismo modo rápido sin atención sí pierde en los dos tipos: 6,3 ± 1,7 y 0,8 ± 0,2. La atención ayuda con palabras y cuesta algo en cifras.

**Los dos experimentos de datos sobre ese lector** (`textocr.py`, dos semillas), los dos negativos:

- **Letra fotografiada de TextOCR, 100.000 líneas: empeora.** −0,95 ± 0,18 en las 423 fotos contra repetir 100.000 líneas de las que ya tenía. Carteles y portadas no enseñan a leer recibos.
- **Estropear también las líneas nuevas: no llega.** +0,37 ± 0,17 en recibos estropeados, y pedíamos 2,5 errores típicos.

**En marcha: la difusión como maestra, segundo y último intento** (`train3.py --aux`, `v45_prep.py`). Una cabeza de difusión reconstruye letras tapadas mientras el lector se entrena, y después se tira: leer cuesta lo mismo. La primera vez el lector solo veía unas pocas letras alrededor de cada una y no podía aprovecharlo; este ve la línea entera. El control es la misma cabeza con todo tapado, es decir, sin difusión.

## 29-12-2026 · Un lector que ve la línea entera gana, pero hay que vigilar los importes

**La atención gana a su control** (`globalread.py`, dos semillas). El lector lleva dos bloques donde cada franja de la línea mira a todas las demás. El control lleva diez bloques de los de siempre y tarda lo mismo: 1,12 ms por línea en un núcleo, frente a 1,11. El lector anterior con los mismos datos tarda 0,77.

| Lector solo, 423 fotos de WildReceipt | Textos encontrados | Contra el control |
|---|---|---|
| Lector anterior, mismos datos | 76,7 % | −0,3 ± 0,1 |
| Control: diez bloques normales | 77,0 % | |
| **Dos bloques de atención** | **77,8 %** | **+0,7 ± 0,2** |
| Atención y un segundo lector, letra a letra, al entrenar | 77,7 % | +0,7 ± 0,2 |

- Habíamos pedido 0,4 puntos y 2,5 errores típicos antes de mirar. Se cumple.
- El segundo lector que solo existe al entrenar no añade nada. Se deja fuera.
- Parte de la ventaja viene de que la atención pierde menos al pasar a enteros de 8 bits. Sin ese paso la diferencia es de +0,5 ± 0,1.

**En el modo rápido** (`blend.py`, validación, con el lector grande reentrenado y el corrector de siempre), contra el modo rápido publicado:

| Fotos | Palabras (F1) | Solo importes (F1) |
|---|---|---|
| CORD (800) | **+1,0 ± 0,2** | −2,3 ± 1,7 |
| Fotos nuevas (193) | **+0,9 ± 0,2** | +0,1 ± 0,2 |
| Recibos estropeados a propósito (256) | +0,8 ± 0,3 | −0,9 ± 0,5 |
| SROIE (60) | +0,2 ± 0,3 | −0,2 ± 0,2 |

Ningún juego baja en palabras, tampoco los estropeados, que era lo que frenaba la versión anterior de esta mezcla. Los importes son otra cosa (`amounts.py`): en CORD el lector con atención queda 6,3 ± 1,7 puntos por debajo del mismo modo rápido sin atención. No sabemos por qué. No se publica todavía.

Regla nueva, escrita antes de ver la siguiente cola: una versión no sale si pierde importes por más de dos errores típicos contra la publicada en algún juego. Y antes del examen tiene que ganar en 844 fotos que no hemos usado para elegir.

**En marcha** (`textocr.py`), los dos sobre el lector con atención y con dos semillas:

- **100.000 líneas de TextOCR**, letra fotografiada en carteles, libros y envases. El control repite 100.000 líneas de las que ya tenía.
- **Los datos nuevos también estropeados**: el 40 % de esas líneas, movidas, borrosas o con pocos píxeles. El control son las mismas líneas intactas.

## 28-12-2026 · Estudiar lo que falla no gana; el lector grande sí mejora con datos nuevos

**Estudiar las líneas falladas** (`hard.py`, dos semillas). Un lector leyó 550.000 líneas nuevas y otro estudió 100.000 de ellas: 44.009 que el primero había fallado por una o dos letras y el resto al azar. El control estudió 100.000 al azar. En 423 fotos de WildReceipt la diferencia es de +0,11 ± 0,14, y habíamos pedido dos errores típicos. En 800 recibos de CORD sí se ve algo (+0,22 ± 0,08), pero no era la medida elegida. No entra.

**El lector grande con los textos, letras y fotos nuevas** (dos semillas): +0,98 ± 0,23 contra el grande publicado en las 423 fotos. Aun así, el pequeño con los mismos datos sigue encontrando más: 76,7 % frente a 75,5 %.

**Los dos juntos en el modo rápido** (`blend.py`, con el corrector de siempre, validación):

| Fotos | Contra el modo rápido publicado |
|---|---|
| CORD (800) | **+1,2 ± 0,3** |
| Fotos nuevas (193) | +0,4 ± 0,2 |
| SROIE (60) | +0,1 ± 0,3 |
| Recibos estropeados a propósito (256) | **−0,6 ± 0,3** |

Antes de mirar pedimos que ningún juego bajara más de 0,3, y los recibos estropeados bajan 0,6. No se publica. El siguiente intento con estos datos tendrá que estropear también las líneas nuevas.

**En marcha: un lector que ve la línea entera** (`globalread.py`). Hoy cada franja de la imagen solo ve unas pocas letras a su alrededor. El nuevo añade dos bloques de atención, donde cada franja mira a todas las demás. Hay dos versiones: una se entrena como hasta ahora y otra lleva además un segundo lector, letra a letra, que solo existe durante el entrenamiento. El control son diez bloques de los de siempre, que tardan lo mismo: unos 1,14 ms por línea en un núcleo, frente a 0,78 del lector actual.

**Fuente nueva: TextOCR**. Son fotos corrientes de Open Images con el texto de cada palabra anotado. Las anotaciones son CC BY 4.0 y las fotos figuran como CC BY 2.0. Trae letra fotografiada de carteles, envases y pantallas, no recibos. Todavía no se ha entrenado con ella.

## 24-12-2026 · Más letras y más textos: el lector pequeño mejora, pero sobre todo por los textos

**Tipografías** (`gfonts.py`, dos semillas). El lector pequeño estudió 100.000 líneas dibujadas con 1.889 archivos de letra abiertos de Google Fonts. El control estudió los mismos textos dibujados con las 105 de Windows. Lector solo, sin segunda mirada ni corrector, en 423 fotos de WildReceipt:

| El lector pequeño además estudia | Textos encontrados | Contra el publicado | Páginas de CORD (800, validación), contra el publicado |
|---|---|---|---|
| Nada más (publicado) | 75,5 % | | |
| Textos nuevos con las letras de siempre | 76,0 % | +0,5 ± 0,2 | +0,2, sin medir su error |
| Los mismos textos con 1.889 letras | 76,2 % | +0,7 ± 0,2 | +0,4 ± 0,1 |
| Eso y fotos de CORU sin etiquetar | **76,7 %** | **+1,1 ± 0,2** | **+0,7 ± 0,1** |

- **Las letras nuevas no pasan la prueba que fijamos antes de mirar.** Contra los mismos textos con las letras de siempre ganan +0,19 ± 0,16, y pedíamos dos errores típicos. En tríos de letras sí se ve algo (+0,37 ± 0,08), pero no era la medida elegida.
- Buena parte de la mejora viene de los textos: direcciones, teléfonos, webs, fechas y productos en mayúsculas.
- La mezcla de letras, textos y fotos sí pasa el listón para seguir con ella. Recupera algo más de 1 punto; la parte del lector en la distancia con PP-OCRv6 small era de 6,5.
- Las 423 fotos ya se han mirado muchas veces. Antes de publicar una versión hay que confirmarlo en otras 844 que no hemos usado para elegir.

**En marcha: estudiar lo que se falla** (`hard.py`). Un lector lee 550.000 líneas nuevas y se queda con las que falla por una o dos letras, y con ellas estudia otro. El control estudia el mismo número de líneas, elegidas al azar. También se entrena el lector grande con la mezcla que ha ganado.

## 24-12-2026 · Lo que nos saca PP-OCRv6 small es leer, no encontrar los renglones; y la difusión que redibuja letras falla

**¿Encontrar o leer?** (`gapwhy.py`). En WildReceipt, PP-OCRv6 small nos sacaba casi 7 puntos. Para saber por qué, cruzamos detectores y lectores en 423 fotos de su lista de entrenamiento, que no habíamos usado para comparar con rivales. Textos anotados que aparecen enteros:

| Renglones encontrados por | Leídos por nosotros (modo rápido) | Leídos por PP-OCRv6 small | Diferencia |
|---|---|---|---|
| Nuestro detector | 78,9 % | 85,3 % | 6,4 ± 0,5 |
| El de PP-OCRv6 small | 79,7 % | 86,4 % | 6,7 ± 0,5 |
| Las personas que anotaron las fotos | 77,3 % | 86,3 % | 9,0 ± 0,5 |

- **El lector explica 6,5 ± 0,5 puntos y el detector 1,0 ± 0,3.** Nuestro detector pierde poco: lo que hay que mejorar es el lector.
- De los 1.779 textos que PP-OCRv6 small acierta y nosotros no, 1.268 fallan en una sola letra: T por I, O por D, A por R, 7 por 1. La coma leída como punto sale 106 veces.
- El signo £ no está en nuestro alfabeto. Es al menos 45 de esas letras falladas.

**No es el tamaño de la red** (`wildread.py`). Cada lector solo, sin segunda mirada ni corrector, en las mismas fotos:

| Lector | Encontrados | Contra el pequeño publicado |
|---|---|---|
| Pequeño publicado (0,7 M de parámetros) | 75,5 % | |
| Grande publicado | 74,5 % | −1,1 ± 0,4 |
| Pequeño que además estudió fotos de CORU sin etiquetar | 76,4 % | +0,9 ± 0,2 |
| Pequeño que además estudió textos con 12 tipografías nuevas | 76,3 % | +0,7 ± 0,2 |

El grande no lee mejor que el pequeño, y dos fuentes de datos que habíamos descartado mirando solo CORD aquí sí ayudan. Son doce comparaciones a la vez con el pequeño publicado, así que lo tomamos como pista, no como resultado.

**La difusión que redibuja la letra pequeña no funciona** (`lens.py`). Una red pequeña vuelve a dibujar cada renglón de menos de 18 píxeles antes de leerlo. Dos semillas:

| Fotos | Sin tocar | Difusión, 3 pasos | Misma red sin difusión | Difusión − control |
|---|---|---|---|---|
| Recibos reducidos a un tercio (265) | 55,1 | 50,5 | 54,9 | **−4,4 ± 0,5** |
| WildReceipt que ya venían pequeñas (178) | 74,4 | 69,6 | 74,7 | **−5,2 ± 0,4** |

La difusión empeora la lectura y su control la deja igual (−0,1 ± 0,3 y +0,3 ± 0,3). Mirar otros renglones de la misma página tampoco le ayuda a la difusión (−0,2 ± 0,3). Con un solo paso no estropea, pero tampoco mejora. Se cierra.

**En marcha: tipografías** (`gfonts.py`). Todas nuestras líneas sintéticas se dibujaron con las 105 tipografías de un ordenador con Windows. Ahora el lector pequeño estudia 100.000 líneas dibujadas con 1.889 archivos de letra abiertos de Google Fonts. El control son los mismos textos con las 105 de siempre.

## 24-12-2026 · Fotos reales: deshacer el desenfoque ayuda, el movimiento no se ve, y seguimos lejos de PP-OCRv6 small

**Una red que mide movimiento y desenfoque a la vez** (`move3.py`) no pasa el listón escrito. En 265 recibos de validación estropeados por nosotros, modo rápido, F1 de palabras:

| | Sin tocar | Red conjunta | Diferencia | Límite |
|---|---|---|---|---|
| Desenfocados | 63,1 | 65,8 | +2,68 ± 0,46 | pasa |
| Movidos, contra la red que solo mide movimiento | 72,7 | 71,3 | −1,36 ± 0,45 | −1: no pasa |

En el desenfoque, medir con toda la página no gana a medir cada renglón (−0,24 ± 0,24). Con el movimiento sí ganaba. Medir y deshacer cuesta unos 86 ms más por página: de 118 a 204 en el modo rápido.

**Fotos que nadie estropeó a propósito** (`realshake.py`). WildReceipt tiene 1.739 fotos de recibos con su texto, y no la habíamos usado para nada. Primero decide la red de movimiento; si cree quieta la foto, se usa el desenfoque de la conjunta. Las etiquetas vienen sin espacios, así que contamos textos anotados que aparecen enteros en una fila de nuestra lectura:

| Fotos que la red cree… | Cuántas | Sin tocar | Deshecho | Diferencia |
|---|---|---|---|---|
| Movidas | 48 | 70,2 % | 71,1 % | +0,9 ± 1,0 |
| Desenfocadas | 43 | 73,5 % | 75,0 % | **+1,6 ± 0,6** |
| Todas | 1.739 | 78,18 % | 78,24 % | +0,06 ± 0,03 |

- Los 9,1 puntos que ganábamos en fotos movidas por nosotros **no se repiten en fotos reales**. La mejora no se distingue del ruido, y en las 9 con movimiento más largo sale peor (−3,4 ± 3,6).
- El desenfoque sí pasa el margen de 2 errores típicos. Son solo 43 fotos, y en el modo preciso la mejora es de +0,9 ± 0,7.
- Quedarse, renglón a renglón, con la lectura más segura de las dos da +2,1 ± 0,4 en las 91 fotos, pero no supera por 2 errores típicos a deshacer sin más (+0,9 ± 0,4, 1,98).
- **No entra todavía en el paquete**, aunque el criterio escrito lo permitía para el desenfoque: retrasa todas las fotos un 73 % para mejorar 1 de cada 40. Antes hay que medirlo más barato.

**Lo más importante de la prueba es otra cosa.** En las 472 fotos de la parte de test, modo rápido:

| | Textos encontrados | F1 de tríos de letras |
|---|---|---|
| many-ocr-12 | 79,2 % | 83,8 |
| PP-OCRv6 small | **86,0 %** | **90,3** |
| PP-OCRv6 tiny | 78,4 % | 87,7 |
| Tesseract 5 | 44,0 % | 66,7 |

- PP-OCRv6 small nos saca 6,9 ± 0,6 puntos. En CORD empatábamos y en las 193 fotos de la prueba de campo eran 1,6: en recibos más variados la distancia es mucho mayor.
- Contra PP-OCRv6 tiny empatamos en textos y perdemos en tríos de letras (−3,9 ± 0,3).
- No es cosa de letra pequeña: la distancia va de 6,0 a 7,6 puntos en todos los tamaños de renglón.
- La comparación no es perfecta. Juntamos los trozos de una misma fila y a los rivales los contamos como imprimen sus líneas. No sabemos si PP-OCR entrenó con estas fotos. Los autores no indican licencia, así que solo medimos: no entrenamos con ellas ni las publicamos.

**En marcha: letra con pocos píxeles** (`lens.py`). Una red de difusión pequeña vuelve a dibujar cada renglón de menos de 18 píxeles antes de leerlo, mirando también otros renglones de la misma página. Controles: la misma red sin difusión, y con los renglones de otra página. Se mide en recibos reducidos por nosotros y en fotos de WildReceipt que ya venían pequeñas.

## 24-12-2026 · many-ocr-16: los que saben de fotos movidas opinan solo si hay duda

La mezcla del 75 % se repitió con seis lectores de semillas nuevas y **no se confirma**. El listón pedía 3 errores típicos en fotos estropeadas y no bajar más de 0,3 en las limpias:

| Diferencia con los lectores publicados, F1 | Fotos estropeadas (64 recibos × 4) | Fotos nuevas (193) | CORD, validación (800) | SROIE, validación (60) | ¿Pasa? |
|---|---|---|---|---|---|
| Mezcla al 75 %, modo rápido | +0,76 ± 0,58 | −0,13 | −0,21 | −0,23 | No |
| Mezcla al 75 %, modo preciso | +1,19 ± 0,47 | −0,17 | −0,31 | −0,13 | No |
| Nuevos solo de segunda pareja, modo preciso | +0,51 ± 0,15 | +0,01 | −0,16 | +0,06 | Sí |

Sí se repite la otra idea: que los lectores que estudiaron fotos movidas opinen **solo cuando los dos primeros no se ponen de acuerdo**. Fue al examen, una vez, como many-ocr-16 (con las semillas de la primera ronda, como estaba escrito).

**Recibos del examen estropeados a propósito** (`exam16.py`, 100 de SROIE y 100 de CORD, cuatro daños cada uno), F1 de palabras:

| | many-ocr-16 | many-ocr-11 | 16 menos 11 | PP-OCRv6 small |
|---|---|---|---|---|
| Los cuatro daños | 68,5 | 68,0 | +0,46 ± 0,07 | 68,5 |
| Movidas | 40,4 | 38,6 | +1,81 ± 0,27 | 44,7 |
| Desenfocadas | 67,7 | 67,0 | +0,69 ± 0,16 | 71,3 |
| Mitad de tamaño | 82,8 | 82,9 | −0,12 ± 0,11 | 81,3 |
| Un tercio de tamaño | 75,1 | 75,0 | +0,10 ± 0,11 | 74,2 |

**Recibos del examen tal cual:** SROIE 88,56 (−0,04 ± 0,06) y CORD 84,90 (−0,30 ± 0,24; sin redondear, −0,296, con el límite escrito en −0,3). Tarda lo mismo que la 11: 312 ms por página.

- La 16 sustituye a la 11 en el modo preciso del paquete, que pasa a la versión 0.2.0. Es mejor con fotos malas y no con fotos buenas; en CORD limpio pasó el listón por muy poco.
- El empate con PP-OCRv6 small en el conjunto de estropeadas mezcla dos cosas: ganamos en SROIE, con cuyos recibos de entrenamiento aprendimos, y perdemos en CORD por 2,4 ± 0,8. En las movidas perdemos en los dos.
- Los daños son los mismos con los que elegimos a los lectores. El examen prueba recibos nuevos, no daños nuevos.
- En las 193 fotos de la prueba de campo la 16 queda como la 11: 88,4, a 1,6 ± 0,4 de PP-OCRv6 small.

## 24-12-2026 · Deshacer el movimiento de la foto antes de leerla

Si la mano se mueve, todos los renglones de la foto se emborronan igual. Por eso la página entera sirve de instrumento: una red pequeña mira trozos de texto de toda la foto, se promedian sus opiniones sobre dirección y largo del movimiento, y se deshace (filtro de Wiener) antes de leer. Los lectores no cambian.

**Primer intento** (`move.py`, 0,14 M de parámetros, 12 direcciones y 5 largos): +3,1 ± 1,4 puntos en 64 fotos movidas de forma realista (trayecto curvo, velocidad desigual, ruido y JPEG). No llega a los 3 errores típicos que pedíamos. El techo, con el movimiento exacto, era +6,1. Cuando la red acertaba dirección y largo se ganaban 5,5 puntos; con un solo paso de error, nada.

**Segundo intento** (`move2.py`, 0,35 M, 24 direcciones, 10 largos y la media alrededor del máximo). Se decide con 265 recibos de validación que nunca habíamos movido, en el modo rápido:

| F1 de palabras | Diferencia con no tocar la foto (63,3) |
|---|---|
| Movimiento medido en toda la página | **+9,1 ± 1,0** |
| Medido por cada renglón por su cuenta | +7,7 ± 0,9 |
| El del primer intento | +4,3 ± 1,1 |
| El de otra foto (control) | −24,3 ± 2,5 |
| El movimiento exacto (techo) | +10,3 ± 1,2 |

- Medir con la página gana a medir renglón a renglón: +1,40 ± 0,41.
- En las fotos sin mover no cambia nada: −0,03 ± 0,03 en las 193 de campo, −0,01 ± 0,06 en 800 de CORD y 0,00 en SROIE.
- **Lo que no sabemos:** el movimiento lo pusimos nosotros. La red cree movidas 42 fotos reales, y en ellas deshacerlo no mejora (en las 39 de CORD, −0,1 ± 1,1). Falta probarlo con fotos movidas de verdad.
- Todavía no está en ninguna versión: faltan el modo preciso, el tiempo y el examen.

**En marcha** (`move3.py`): la misma red mide también el desenfoque. Se comparan los dos modos con PP-OCRv6 small en las mismas fotos y se mide el tiempo.

## 24-12-2026 · Mezclar lectores viejos y nuevos, sin entrenar

Los lectores que estudiaron fotos movidas ganaban en ellas y perdían en las limpias. Había tres formas de quedarse con lo bueno de los dos (`blend.py`), con el mismo listón, escrito antes de mirar: ganar por 3 errores típicos en fotos estropeadas y no bajar más de 0,3 en ningún juego limpio.

| Diferencia con los lectores publicados, F1 | Fotos estropeadas (256) | Fotos nuevas (193) | CORD, validación (800) | SROIE, validación (60) | ¿Pasa? |
|---|---|---|---|---|---|
| Nuevos solo de segunda pareja, modo preciso | +0,65 ± 0,13 | −0,02 | −0,09 | −0,24 | Sí |
| Mezcla al 50 %, modo preciso | +1,11 ± 0,29 | −0,04 | −0,18 | −0,27 | Sí |
| Mezcla al 50 %, modo rápido | +0,76 ± 0,35 | −0,19 | −0,01 | −0,13 | No |
| Mezcla al 75 %, modo preciso | +1,63 ± 0,27 | −0,14 | −0,25 | −0,21 | Por confirmar |
| Mezcla al 75 %, modo rápido | +1,47 ± 0,29 | −0,19 | −0,20 | −0,12 | Por confirmar |

La mezcla es una línea recta entre los pesos viejos y los nuevos. No es el simple hecho de promediar: dos semillas de la receta vieja promediadas dan −0,10 ± 0,12 en las fotos estropeadas.

La del 75 % es la mejor, pero habíamos dicho que decidía la del 50 % y que las otras solo enseñaban la pendiente. Elegirla ahora sería elegir por el resultado. Por eso se repite con seis lectores nuevos, de otras semillas, y hasta entonces **no hay versión nueva** ni se gasta el examen. Límite de esa prueba: cambian las semillas, no las fotos de validación.

**Estudiar la línea estropeada con el lector publicado de guía.** Que la guía vea la línea limpia no aporta nada frente a que vea la estropeada: 0,00 ± 0,14 de media entre CORD y fotos estropeadas, con dos semillas. Se cierra.

**Un lector que se ajusta a cada recibo antes de leerlo** (`norm_page.py`), sin entrenar. Las estadísticas internas del lector pequeño se acercan un 20 % a las de la página que tiene delante. Usar las del propio recibo es mucho mejor que usar las de otro (+2,35 ± 0,24), pero sobre todo porque las de otro estropean la lectura. Frente a no tocar nada empata: −0,03 ± 0,18 de media entre CORD y fotos estropeadas. Ayuda en las movidas (+2,9 ± 0,8) y resta en las fotos nuevas (−0,7 ± 0,2), en SROIE (−0,6 ± 0,2) y en las borrosas o pequeñas. No entra.

Corrección en la forma de medir: las 256 fotos estropeadas son 64 recibos con cuatro daños cada uno. Desde ahora el error cuenta recibos, no fotos. Los márgenes ya publicados apenas cambian (0,01 a 0,06 en el conjunto).

## 24-12-2026 · Fotos movidas: se gana ahí y se pierde en las limpias

La prueba de campo dijo dónde perdemos más contra PP-OCRv6 small: fotos movidas, borrosas y con pocos píxeles. Los seis lectores repasaron una vez con el 40 % de las líneas estropeadas así (`shake.py`). El control son los lectores publicados, con los mismos datos y las mismas semillas.

| Modo preciso, F1 de palabras | Antes | Después | Diferencia |
|---|---|---|---|
| Fotos movidas (64) | 59,4 | 66,3 | +6,8 ± 0,9 |
| Desenfocadas (64) | 80,4 | 81,3 | +0,9 ± 0,5 |
| Mitad de tamaño (64) | 78,3 | 78,3 | 0,0 ± 0,4 |
| Un tercio de tamaño (64) | 57,8 | 59,3 | +1,5 ± 0,4 |
| Las cuatro juntas | 69,8 | 71,9 | +2,1 ± 0,3 |
| Fotos nuevas tal cual (193) | 88,5 | 88,3 | −0,1 ± 0,1 |
| CORD, validación (800) | 86,2 | 85,7 | −0,5 ± 0,2 |
| SROIE, validación (60) | 91,2 | 90,8 | −0,4 ± 0,2 |

Antes de mirar fijamos que ningún juego limpio podía bajar más de 0,3. CORD y SROIE bajan más, así que **no hay versión nueva**. Además, el daño de la prueba es de la misma familia que el del entrenamiento: en fotos movidas de verdad la mejora puede ser menor. Y PP-OCRv6 small sigue por delante en las movidas, con 74,5.

**Impresora térmica simulada** (`printer.py`, dos semillas del lector pequeño). −0,21 ± 0,14 en CORD contra los mismos textos con letra normal, y −0,32 ± 0,07 en los tickets españoles generados. En el único ticket real acierta algún importe más, pero un ticket no decide. Primer fallo de esta idea; no entra. El control, con letra normal, queda incluso por encima en los dos juegos.

**En marcha: quedarse con lo bueno de los dos** (`blend.py`)

- Promediar los pesos de los lectores viejos y nuevos, sin entrenar nada. El control promedia dos semillas de la receta vieja, para saber si lo que ayuda es promediar.
- Entrenar con la foto estropeada mientras el lector publicado dice qué leería en la misma línea limpia. En el control, ese lector ve la misma línea estropeada.
- Usar los lectores nuevos solo como segunda pareja del jurado, la que se consulta cuando la primera no se pone de acuerdo.

## 24-12-2026 · Paquete instalable y primera prueba de campo

many-ocr deja de ser solo código de investigación: `pip install` y un comando leen una foto (`many_ocr/`). Lleva dentro los pesos de las versiones 11 y 12 y lee exactamente lo mismo que los scripts en 160 recibos de validación.

Primera prueba con fotos que ninguna versión había visto: 193 tickets de restaurante de EE. UU. transcritos a mano ([Auad et al.](https://zenodo.org/records/13688441)).

| 193 fotos nunca vistas | Palabras, F1 | Importes, F1 | Segundos por foto |
|---|---|---|---|
| many-ocr-11 | 88,5 | 95,2 | 0,21 |
| many-ocr-12 | 87,3 | 95,1 | 0,13 |
| PP-OCRv6 small | 90,1 | 95,9 | 1,58 |
| PP-OCRv6 tiny | 84,6 | 95,3 | 0,27 |
| Tesseract 5 | 66,2 | 62,8 | 0,10 |

**Corrección:** en el examen de CORD la 11 empataba con PP-OCRv6 small. En estas fotos pierde. El empate no se generaliza y dejamos de contarlo como resultado general.

La prueba sacó cuatro fallos del paquete, ya arreglados: fotos tumbadas 90°, fotos muy oscuras, imágenes de 16 bits y comas de céntimos leídas como punto. Los informes completos, con tickets en español y fotos estropeadas, están en [docs/PRUEBAS.md](PRUEBAS.md).

**Ideas de esta ronda**

- **PP-OCRv6 small corrige las etiquetas de nuestro jurado** (`outside.py`): +0,08 ± 0,07 en 800 recibos de CORD. No llega al margen que fijamos y se cierra.
- **Elegir en cada recibo el ancho al que se leen las letras** (`adapt.py`), sin entrenar: −2,2 ± 0,3 en CORD y −0,2 ± 0,4 en la mitad reservada de las fotos nuevas. La certeza del lector no sabe elegir el ancho. Se cierra.
- **Lectores que estudian fotos movidas, borrosas y con pocos píxeles** (`shake.py`): en marcha. Es donde más perdemos contra PP-OCRv6 small.
- **Una impresora térmica simulada punto a punto** (`printer.py`): en marcha. Dibuja cada letra en una celda de 12 × 24 puntos, también a doble altura, que es como se estrecha la M y casi desaparece la coma. El control usa los mismos textos con letra normal.

## 24-12-2026 · Comas de fotos reales: mejor vista, peor página

La red que vuelve a mirar las comas solo había estudiado comas impresas por nosotros. `eye_real.py` le añade signos de 2.354 fotos de recibos de CORU, nunca de CORD: 444 comas y 26.016 puntos en los que coinciden nuestro jurado y PP-OCRv6 small. Un cuarto de cada tanda es real. El control usa las etiquetas de nuestro propio lector.

| 800 recibos de CORD, validación, 3 semillas | F1 de páginas |
|---|---|
| Con comas reales contra la red anterior | −0,12 ± 0,04 |
| Con comas reales contra su control | +0,03 ± 0,03 |
| El propio recibo pone la etiqueta, contra la red anterior | −0,17 ± 0,04 |

Hay una sorpresa: la red separa mejor las comas de los puntos (área bajo la curva de 97,9 a 98,5) y aun así las páginas empeoran. Ahora deja escapar más comas, y en CORD las comas abundan. Mover el corte lo arreglaría, pero sería ajustarse a CORD, así que no se hace. Con el examen de la versión 14 son dos intentos sin confirmar: la idea se cierra.

**En marcha:** usar PP-OCRv6 small como segundo profesor (`outside.py`). Corrige 3.331 de las 58.338 etiquetas que puso nuestro jurado y rescata 7.335 renglones dudosos. Solo ayuda a entrenar; al leer no interviene.

## 24-12-2026 · many-ocr-14 y 15: mirar otra vez cada coma, y un examen que no lo confirma

**many-ocr-12 y many-ocr-11 siguen siendo las recomendadas.** El fallo más repetido en CORD es una coma de miles leída como punto. Una red de 89.921 números (`eye.py`) vuelve a mirar cada coma o punto que cae entre dos cifras y suma su opinión a la de los lectores. La 14 es la 12 con ese ojo. La 15 es el jurado de la 11 con el ojo y la regla de las sumas. El ojo solo aprende con recibos sintéticos.

**Validación, páginas (F1).** Las dos pasaron el criterio escrito antes de medir el lector completo: 3 errores típicos en CORD y SROIE sin bajar más de 0,3.

| | CORD, 800 recibos | SROIE, 60 |
|---|---|---|
| 14 contra 12 | +0,91 ± 0,13 | 0,00 |
| 15 contra 11 | +0,33 ± 0,11 | 0,00 |
| Control de la 14: sin red, una ventaja fija a la coma | +0,91 ± 0,15 | −0,20 ± 0,08 |
| 14 contra ese control | +0,01 ± 0,13 | +0,20 ± 0,08 |
| 14: corrector con difusión contra el mismo sin ella | +0,15 ± 0,11 | +0,12 ± 0,17 |

**Examen, una sola vez** (`exam14.py`, por turnos con la 12 y la 11):

| | Antes | Con el ojo | Diferencia |
|---|---|---|---|
| Páginas CORD, F1, 14 contra 12 | 82,74 | 83,23 | +0,50 ± 0,29 |
| Páginas SROIE, F1, 14 contra 12 | 87,95 | 87,91 | −0,04 ± 0,01 |
| Páginas CORD, F1, 15 contra 11 | 85,19 | 85,34 | +0,15 ± 0,23 |
| Páginas SROIE, F1, 15 contra 11 | 88,60 | 88,56 | −0,04 ± 0,01 |
| Líneas CORD sin error, 14 contra 12 | 77,24 % | 77,09 % | −0,15 ± 0,27 |
| Líneas SROIE sin error, 14 contra 12 | 86,43 % | 86,37 % | −0,07 ± 0,05 |
| ms por línea de recibo | 2,10 | 2,22 | |
| ms por página, mediana, 14 contra 12 | 156 | 158 | |
| ms por página, mediana, 15 contra 11 | 315 | 323 | |

- **La mejora en páginas de CORD no llega a dos errores típicos**, y en líneas sueltas no aparece.
- **En CORD, el ojo gana lo mismo que inclinarse siempre por la coma.** Lo que aporta es estropear menos los recibos con punto: en el examen de SROIE, −0,04 contra −0,16 del control.
- **Sigue habiendo un canje.** En las páginas de CORD del examen, las comas leídas como punto bajan de 41 a 26, pero los puntos leídos como coma suben de 13 a 31.
- La mezcla de red y lectores se pensó después de ver un primer resultado en esos mismos 800 recibos.

## 24-12-2026 · La coma sí se ve a 32 píxeles

Quedaba una sospecha: que el rabito de la coma se perdiera al reducir la línea a 32 píxeles, o al recortarle el pie. `sign_eye.py` entrena la misma red con tres vistas del mismo signo, tres semillas cada una.

| Páginas de CORD, validación, F1 | Diferencia |
|---|---|
| Foto original contra línea a 32 px | −0,08 ± 0,03 |
| Línea con pie contra línea sin pie | 0,00 ± 0,03 |

Una segunda prueba, solo de diagnóstico, enseña a la red con signos de CORD y la mide en otros recibos: las tres vistas distinguen coma de punto igual de bien (99,3, 99,2 y 99,2 de área bajo la curva). **Leer más alto no arreglaría este fallo.** La información está en la imagen; falta haber visto comas como esas.

## 24-12-2026 · Castigar la errata no enseña a ver la coma

`train3.py --foil sep` obliga a que el texto correcto gane al mismo texto con un separador cambiado. Tres semillas, 800 recibos de CORD:

| | F1 |
|---|---|
| Separador cambiado contra cifra cambiada (control) | −0,05 ± 0,09 |
| Separador cambiado contra nada | −0,08 ± 0,08 |

Corrige unas 21 palabras de más de 500 y no mejora el total. Se cierra.

## 24-12-2026 · Las letras claras de un recibo como molde de las dudosas

Un recibo sale de una sola impresora. `glyph.py` guarda cómo se ven las letras que el lector da por seguras y compara con ellas las dudosas, sin entrenar nada. El control usa los moldes de otro recibo.

| 800 recibos de CORD, validación | F1 |
|---|---|
| Moldes propios contra moldes de otro recibo | +0,26 ± 0,11 |
| Moldes propios contra no usar moldes | +0,09 ± 0,13 |

El recibo sí dice algo de su propia letra, pero sumarlo con una fuerza fija no mejora la lectura, y en SROIE resta 0,30 ± 0,16.

**Aprender cuándo fiarse del molde tampoco ayuda** (`glyph_fit.py`). Una red de 241 números estudió la fuerza con 1.000 recibos sintéticos, tres semillas por bando. En CORD empata con su control (+0,02 ± 0,08) y con no usar moldes (−0,03 ± 0,08); en SROIE, −0,19 ± 0,16. Bajar la fuerza fija a 0,5 o 1 tampoco mejora. La idea se cierra.

## 24-12-2026 · many-ocr-13: fotos etiquetadas por nuestro jurado, y un examen que no confirma la mejora

**El examen no confirma la mejora: many-ocr-12 sigue siendo la recomendada.** La 13 es la misma red, con los lectores entrenados también con recibos doblados y con 58.338 líneas de fotos reales que transcribió nuestro propio jurado (`wild.py`). Pasó por poco el criterio escrito antes de mirar y se examinó una sola vez (`exam13.py`), leyendo por turnos con la 12.

| Examen | many-ocr-12 | many-ocr-13 | Diferencia |
|---|---|---|---|
| Líneas SROIE sin error | 86,43 % | 86,23 % | −0,20 ± 0,35 |
| Líneas CORD sin error | 77,24 % | 77,63 % | +0,39 ± 0,81 |
| Líneas sintéticas sin error | 85,25 % | 84,70 % | −0,55 ± 0,39 |
| Páginas SROIE, F1 | 87,95 | 87,73 | −0,21 ± 0,11 |
| Páginas CORD, F1 | 82,74 | 83,53 | +0,80 ± 0,64 |
| ms por línea de recibo | 2,12 | 2,09 | |
| ms por página (mediana de 58) | 151 | 156 | |

Ninguna diferencia llega a dos errores típicos. CORD apunta a favor y SROIE en contra.

**Lo que decía la validación** (F1 en 800 recibos de CORD):

| | Diferencia |
|---|---|
| Lector rápido completo, contra many-ocr-12 (decidía la versión; pedía 2,3 errores típicos) | +0,49 ± 0,21 |
| Jurado completo, contra many-ocr-11 (no llega a 2,3) | +0,27 ± 0,12 |
| Solo las fotos, lector pequeño, 3 semillas | +0,09 ± 0,07 |
| Etiquetas del jurado, contra las de un único lector, 3 semillas | −0,03 ± 0,05 |
| Lector rápido: corrector con difusión, contra el mismo sin ella | −0,14 ± 0,11 |

- **El jurado no enseña más que un lector solo.** Las etiquetas difieren en 1.660 líneas de 58.338.
- **El aviso estaba ahí:** la prueba con tres semillas no era clara, y la que decidía la versión tenía una sola. Además hemos comparado ya muchas cosas en los mismos 800 recibos, y alguna acaba pasando por azar.
- **Regla nueva:** una versión necesita desde ahora 3 errores típicos en esa validación, no 2,3.

## 24-12-2026 · La suma del recibo, también sobre many-ocr-11

La regla de las sumas (`balance.py`) gana +0,069 ± 0,020 sobre many-ocr-11 en los 800 recibos de CORD y no cambia nada en las 60 páginas de SROIE. Cumple su criterio, pero es muy poco para gastar un examen: entrará con la próxima versión del jurado.

**Lo siguiente (ya medido): que el lector distinga la errata de la etiqueta** (`train3.py --foil`). El fallo más repetido sigue siendo una coma leída como punto: 510 palabras de many-ocr-12 en 800 recibos de validación, y 491 con las fotos nuevas. El entrenamiento normal solo premia el texto correcto. Ahora, en cada importe, ese texto tiene que ganar además al mismo texto con un separador cambiado. El control usa las mismas líneas y el mismo castigo, pero con una cifra cambiada. Tres semillas por bando.

## 24-12-2026 · Qué son las palabras que nadie acierta

Hemos mirado las palabras de los 800 recibos de CORD que no salen en ninguna de las 72 lecturas guardadas, incluidas las que se habrían callado (`miss_look.py`): 1.350 de 19.755, el 6,8 %.

| Qué pasa con ellas | Palabras |
|---|---|
| Letras bien, signos o mayúsculas mal | 592 |
| Letras mal leídas | 363 |
| Letras bien, pegadas o partidas | 177 |
| Ninguna caja del detector encima | 113 |
| Un signo suelto | 49 |
| Cortadas por el borde de una caja | 40 |
| Una caja con más de un renglón | 16 |

- **El detector apenas tiene la culpa:** como mucho 169 de las 1.350.
- **El fallo más repetido del jurado es una coma leída como punto:** 357 palabras, en 136 recibos (`sign_look.py`). PP-OCRv6 small acierta 193 de ellas, así que en más de la mitad la foto sí lo dice; en otras 146 imprime lo mismo que nosotros.
- **Parte no son fallos de lectura.** En una muestra de 36 hay etiquetas que separan «ITEM: 3» donde el papel no deja hueco, o que callan un signo impreso. No sabemos cuántas son en total.

La primera versión de este recuento culpaba al detector de 599 palabras. Era un error nuestro: medía la caja contra el renglón entero, que a menudo son dos cajas correctas, y no contra la palabra.

**Lo siguiente (ya medido, ver arriba): fotos reales que nadie nos ha etiquetado** (`wild.py`). El jurado lee 2.412 fotos de recibos de CORU (CC BY 4.0) sin usar sus anotaciones, y las 58.338 líneas de las que está más seguro sirven para enseñar a un solo lector. Hay dos controles, con tres semillas cada uno: no añadir nada, y las mismas líneas con el texto de un único lector en vez del jurado. Un riesgo conocido: en esas fotos apenas hay comas de miles (unas 300 líneas), y podrían empeorar justo el fallo más repetido.

## 24-12-2026 · La suma del recibo decide cifras dudosas

**Funciona, pero hay poco que ganar** (`balance.py`, `sum_look.py`). Cuando las lecturas del jurado chocan en las cifras de un importe, se mira si alguna cuadra con el resto del recibo: una fila de precios que suma otro importe, a + b, a − b, o cantidad por precio. Si la elegida no cuadra con nada y otra sí, se imprime la otra. No hay red ni entrenamiento.

F1 en 800 recibos de validación de CORD, sobre lecturas ya guardadas:

| | Diferencia | Líneas cambiadas |
|---|---|---|
| Con las sumas del propio recibo | **+0,080 ± 0,023** | 23: 17 mejor, 2 peor, 4 igual |
| Control: con los importes de otro recibo | 0,000 ± 0,007 | 2 |
| Control: cambiar al azar otras tantas | −0,041 ± 0,017 | 21: 2 mejor, 10 peor |
| Techo: elegir siempre la lectura buena | +0,173 ± 0,031 | 35 |

La señal es real: el 47 % de los importes cuadra con su propio recibo y solo el 9 % con uno ajeno. Pero el jurado choca en cifras en 189 líneas de 800 recibos. Falta comprobarlo sobre many-ocr-11, que ya vota letra a letra, y en SROIE.

## 24-12-2026 · Recibos doblados en el jurado y en el lector rápido: no llegan a versión

**Resultado negativo: ninguno de los dos candidatos cumple el criterio escrito antes de mirar** (ganar por 2,3 errores típicos en CORD). Lectores y correctores nuevos, todos entrenados con recibos doblados, contra los de la versión actual. F1 en validación:

| | 800 recibos de CORD | 60 páginas de SROIE |
|---|---|---|
| Jurado completo, contra many-ocr-11 | +0,16 ± 0,15 | −0,05 ± 0,22 |
| Lector rápido, contra many-ocr-12 | +0,18 ± 0,21 | −0,07 ± 0,22 |
| Jurado: corrector con difusión, contra el mismo sin ella | +0,05 ± 0,10 | 0,00 ± 0,12 |
| Lector rápido: con difusión, contra el mismo sin ella | −0,10 ± 0,11 | −0,01 ± 0,16 |

El lector rápido pierde además 1,5 ± 0,8 puntos en líneas sueltas de CORD. La mejora de +0,44 vista en un lector suelto no se nota cuando hay corrector o jurado detrás.

**Los escaneos reales de SROIE por la misma cámara tampoco ayudan:** −0,15 ± 0,08 en CORD contra la perspectiva suave de siempre (dos semillas). Doblar papel queda cerrado como vía.

## 24-12-2026 · Recibos enteros doblados y fotografiados: enseñan a un lector, el jurado ya lo sabía

**Mejora un lector suelto; en el jurado todavía no se ve** (`fold.py`, `fold_look.py`). Se imprimen 2.600 recibos sintéticos, se pliegan como una hoja en el espacio, se fotografían y los recorta nuestro propio detector: 75.232 líneas. El control son las mismas palabras recortadas de la hoja plana. F1 en 800 recibos de validación de CORD:

| | Diferencia |
|---|---|
| Fotografiado contra plano, 3 semillas (es la que decide) | **+0,44 ± 0,09** |
| Fotografiado contra no añadir líneas, 3 semillas | **+0,56 ± 0,09** |
| Plano contra no añadir líneas, 3 semillas | +0,12 ± 0,08 |
| Además el lector grande, contra plano, 1 semilla | +0,05 ± 0,16 |
| Los dos lectores nuevos con el corrector viejo, contra many-ocr-09, 1 semilla | +0,50 ± 0,19 |

Las tres semillas ganan por separado, y lo que enseña es la foto, no tener más texto. Doblar cada línea por su cuenta no había servido (−0,02 ± 0,09); esta vez el pliegue, la sombra, los renglones vecinos y el recorte vienen de la misma hoja. No sabemos cuál de esas cosas ayuda.

**Lo que cuesta.** En líneas sueltas de validación pierde 0,67 ± 0,25 en SROIE y 0,69 ± 0,15 en las sintéticas contra el control plano. El lector grande, con una semilla, pierde 1,86 ± 0,81 en líneas de CORD.

**En el jurado casi desaparece.** Cambiar la mitad de los lectores de many-ocr-11 por los nuevos da +0,10 ± 0,11 en CORD y −0,28 ± 0,21 en SROIE (validación): un empate. El motivo (`overlap_look.py`): entre el 68 y el 74 % de las palabras que gana cada lector nuevo ya las acertaba el jurado. Con un simple cambio de semilla pasa lo mismo (74 %), así que no es un defecto de estos datos: el jurado ya corrige los fallos sueltos. Y el 9,0 % de las palabras no las acierta ninguna de las 13 lecturas sueltas ni el jurado, que falla el 15,2 % en total.

**Lo siguiente (ya medido, ver arriba):** el jurado completo y el lector rápido con recibos plegados, y los escaneos reales de SROIE por la misma cámara.

## 24-12-2026 · many-ocr-12: la 09 en enteros de 8 bits, la más rápida leyendo páginas

**Mismo acierto que many-ocr-09 y cerca de un 30 % menos de tiempo.** No se ha entrenado nada: son sus dos lectores con números de 8 bits (`int8.py`). Cumplió por muy poco el criterio escrito antes de mirar la validación, y se ha examinado una sola vez (`q8_exam.py`). La 09 leyó cada línea y cada página por turnos con ella, para que los tiempos se puedan comparar.

| Examen | many-ocr-09 | many-ocr-12 | Diferencia de acierto |
|---|---|---|---|
| Líneas SROIE sin error | 86,27 % | 86,43 % | +0,17 ± 0,18 |
| Líneas CORD sin error | 76,78 % | 77,24 % | +0,46 ± 0,48 |
| Líneas sintéticas sin error | 85,40 % | 85,25 % | −0,15 ± 0,24 |
| Páginas SROIE, F1 | 87,86 | 87,95 | +0,09 ± 0,05 |
| Páginas CORD, F1 | 82,61 | 82,74 | +0,13 ± 0,31 |
| ms por línea de recibo | 3,23 | **2,14** | |
| ms por página (mediana de 58) | 208 | **150** | |

Las diferencias de acierto son ruido: lo que cambia es el tiempo. many-ocr-11 sigue acertando más en páginas (+0,65 en SROIE y +2,45 en CORD), pero tarda el doble.

**Dónde queda.** Ningún rival de los que hemos medido es a la vez igual de preciso y más rápido, ni en líneas ni en páginas: many-ocr-12 es más rápida que todos ellos. No es la más precisa: en líneas, OCRia-nano-1.5 acierta más en CORD (85,8 %) y en las sintéticas (87,0 %), con 3,4 y 4,8 ms.

**Lo que esto no dice.** A los rivales no les hemos aplicado los 8 bits, y OCRia no tiene tiempo por página medido. La difusión no tiene mérito: el corrector acierta lo mismo entrenado sin ella.

## 24-12-2026 · Sombras, arrugas y dobleces dibujados línea a línea: no ayudan

**Resultado negativo** (`scene.py`, `scene_look.py`). La mitad de las líneas de entrenamiento llevaban bordes de sombra, manchas, arrugas, dobleces y letras más estrechas o anchas. F1 en 800 recibos de validación de CORD, contra el mismo entrenamiento sin esos efectos:

| | Diferencia |
|---|---|
| Todo, lector pequeño, 3 semillas (es la que decide) | −0,02 ± 0,09 |
| Solo la luz, 2 semillas | +0,18 ± 0,10 |
| Solo la forma, 2 semillas | −0,15 ± 0,09 |
| Además el lector grande, 1 semilla | −0,45 ± 0,12 |

En líneas sueltas pierde: −1,50 ± 0,29 en SROIE y −0,51 ± 0,45 en CORD (validación). La luz por separado no llega a dos errores típicos y era una comparación secundaria, así que no la contamos como mejora.

**Lo siguiente (ya medido, ver arriba):** recibos sintéticos enteros, doblados y fotografiados (`fold.py`).

## 24-12-2026 · Dónde nos gana OCRia, y una comparación que faltaba en páginas

OCRia-nano-1.5 lee mejor que nosotros las líneas de CORD. Hemos buscado por qué, siempre en validación.

**No es la resolución** (`res_look.py`). OCRia mira las líneas a 48 píxeles de alto y nosotros a 32. Le hemos dado las líneas reducidas antes a 32 píxeles, y a 24, y apenas lo nota:

| Líneas de CORD, validación | Líneas sin error |
|---|---|
| OCRia, imagen original | 89,1 % |
| OCRia, reducida antes a 32 px | 88,8 % |
| OCRia, reducida antes a 24 px | 88,4 % |
| many-ocr-09 | 78,0 % |

**Tampoco es la forma de reducir la imagen** (`prep_look.py`). Ocho alternativas quedan dentro del ruido o empeoran. Recortar un 8 % los bordes da +1,95 ± 1,03 en CORD y quita 1,20 ± 0,50 en SROIE.

**Es lo que hay en la foto** (`shape_look.py`). La distancia es de 3 a 10 puntos con letras de anchura normal, y crece a 16 con las más estrechas y a 22 con las más anchas. Al mirar 48 de esas líneas se repiten sombras que cruzan el renglón, manchas y arrugas entre el concepto y el importe, papel doblado que deja las dos columnas a distinta altura y trozos de los renglones vecinos.

**La comparación que faltaba** (`ocria_pages.py`, `ocria_kept.py`). OCRia lee los renglones que encuentra nuestro detector, en los recibos de validación de CORD. Su lector no da certeza, así que lo imprime todo; el nuestro calla lo dudoso.

| Con nuestro detector | Recuerdo | Precisión | F1 |
|---|---|---|---|
| OCRia, todos los renglones | 90,8 | 79,5 | 84,8 |
| many-ocr-09 | 84,7 | 84,3 | 84,5 |
| many-ocr-11 | 84,8 | 88,5 | **86,6** |

many-ocr-11 gana por 1,84 ± 0,59, pero **gana por callar, no por leer mejor**. Si OCRia imprime solo los renglones que many-ocr-09 se atreve a imprimir, sube a 90,1 y nos supera por 3,38 ± 0,46 (761 recibos). En los recibos escaneados de SROIE va delante many-ocr-11, 91,2 frente a 85,1, aunque nuestros modelos entrenaron con otros recibos de SROIE. No hemos medido el detector propio de OCRia ni su tiempo por página.

**Lo siguiente (ya medido, ver arriba): enseñar al lector lo que le pasa a un recibo fotografiado** (`scene.py`). En la mitad de las líneas de entrenamiento aparecen bordes de sombra, manchas, arrugas, dobleces y letras más estrechas o más anchas. El control es el mismo entrenamiento sin esos efectos, con las mismas tres semillas. Otras dos versiones separan la luz de la forma. Los efectos se eligieron mirando 100 recibos de validación; deciden otros 800.

## 24-12-2026 · many-ocr-09 en enteros de 8 bits: más rápido, todavía sin examen

Sin entrenar nada (`q8_lines.py`, `solo_ms.py`), en validación y contra los pesos originales:

| | Acierto con 8 bits | Tiempo |
|---|---|---|
| Líneas de SROIE | −0,25 ± 0,20 | 2,73 → 1,81 ms |
| Líneas de CORD | −0,25 ± 0,57 | 3,65 → 2,38 ms |
| Páginas, 800 recibos de CORD (F1) | 0,00 ± 0,10 | sin medir |
| Páginas, 60 de SROIE (F1) | +0,10 ± 0,14 | ver abajo |

En 40 páginas de validación, la mediana baja de 157 a 116 ms. Cumple por muy poco el criterio escrito de antemano para páginas. En otros 100 recibos de CORD, que no entraban en ese criterio, sale −0,42 ± 0,28. No gastamos el examen todavía: esperamos a ver si los lectores nuevos entran en la misma versión.

## 24-12-2026 · Estudiar lo que falla el compañero no mejora el jurado

**Resultado negativo** (`train3.py --boost`, `comp_look.py`). Cada línea de entrenamiento pesaba más cuanto más probable era que la fallara el primer lector del jurado. F1 en los 800 recibos de validación de CORD:

| Los dos miembros que se llaman si hay desacuerdo | Jurado | Cada lector solo |
|---|---|---|
| Entrenamiento de siempre (2 semillas) | 86,43 | 84,45 |
| Pesa más lo que falla el compañero (2 semillas) | 86,43 | 84,23 |
| Pesa más lo que falla él mismo (1 semilla) | 86,36 | 84,24 |

El jurado no cambia (−0,01 ± 0,06) y cada lector por separado empeora un poco (−0,22 ± 0,06). Los textos tampoco salen más distintos: discrepan del compañero en el 19,9 % de las líneas, frente al 19,3 %.

## 24-12-2026 · many-ocr-11: los mismos pesos en enteros de 8 bits, y un voto letra a letra

**Versión nueva para páginas enteras: una cuarta parte menos de tiempo, sin perder acierto.** No se ha entrenado nada. Son los lectores de many-ocr-10 con dos cambios, elegidos en validación y examinados una sola vez.

**Enteros de 8 bits** (`int8.py`). Los seis lectores guardan y multiplican sus números con 8 bits en vez de 32. Las escalas se calculan con 300 líneas de entrenamiento. El lector pequeño baja de 1,12 a 0,72 ms por línea y el grande, de 2,85 a 1,46. Juntos ocupan 7,7 MB en vez de 24,4.

No todo gana con 8 bits. El detector pasa de 37 a 65 ms por página, así que se queda como estaba. Los correctores tampoco cambian: no hemos medido aparte si ganarían.

**Voto letra a letra** (`team.py`, `team+`). Cuando las cuatro lecturas discrepan, ya no se elige una entera. Se alinean y cada letra en disputa se decide por separado, según lo segura que está cada lectura.

**En validación** (F1 de palabras exactas, contra many-ocr-10):

| | 800 recibos de CORD | 60 recibos de SROIE |
|---|---|---|
| Solo el voto letra a letra | +0,27 ± 0,06 | +0,06 ± 0,13 |
| Solo los 8 bits | +0,06 ± 0,10 | +0,04 ± 0,14 |
| Los dos: many-ocr-11 | **+0,29 ± 0,11** | +0,03 ± 0,16 |

**Examen de páginas.** Palabras exactas (F1), un núcleo, rivales con sus ajustes de fábrica:

| Lector | SROIE | CORD | ms por página (mediana) |
|---|---|---|---|
| **detector propio + many-ocr-11** | **88,6** | **85,2** | 310 |
| detector propio + many-ocr-10 | 88,5 | 84,9 | 417 |
| detector propio + many-ocr-09 | 87,9 | 82,6 | 208 |
| PP-OCRv6 small | 83,7 | 84,6 | 3.235 |
| PP-OCRv6 tiny | 75,4 | 78,6 | 618 |
| Tesseract 5 | 70,1 | 45,7 | 232 |

Contra many-ocr-10: +0,13 ± 0,06 en SROIE y +0,31 ± 0,25 en CORD. Lo que cambia de verdad es el tiempo: medidas seguidas, la 10 tarda 420 ms y la 11, 310. Contra PP-OCRv6 small en CORD sigue siendo un **empate** (+0,62 ± 0,95), con unas diez veces menos tiempo.

**Lo que esto no dice.** A los rivales no les hemos aplicado los 8 bits; también podrían acelerarse. La ganancia es de este procesador, que tiene instrucciones para enteros de 8 bits; en uno más antiguo puede ser menor. Y la difusión no tiene mérito en esta mejora.

**Lo siguiente (ya medido, ver arriba): lectores que estudian lo que falla su compañero** (`train3.py --boost`, `comp_look.py`). El jurado gana cuando sus miembros se equivocan en cosas distintas. Ahora solo se diferencian en la semilla y el recorte. Probamos a que cada línea de entrenamiento pese más cuanto más probable es que la falle el primer lector. Hay dos controles: el entrenamiento de siempre, con dos semillas, y otro donde pesa más lo que falla el propio lector.

## 24-12-2026 · Difusión con las cuatro lecturas delante: tampoco gana a su control

**Resultado negativo, tres semillas por bando** (`juror.py`). Una red de 0,52 millones de parámetros ve las cuatro lecturas alineadas y decide solo las letras donde chocan. La versión de difusión destapa primero lo más seguro, en cuatro pasadas; su control decide todo en una. F1 en validación, contra many-ocr-10:

| | 800 recibos de CORD | 60 recibos de SROIE |
|---|---|---|
| Red con difusión, cuatro pasadas | −0,26 ± 0,11 | +0,71 ± 0,19 |
| La misma red sin difusión | −0,18 ± 0,11 | +0,74 ± 0,17 |
| Voto letra a letra, sin red | **+0,27 ± 0,06** | +0,06 ± 0,13 |

La difusión no gana a su control en ningún juego: −0,07 ± 0,05 en CORD y −0,03 ± 0,07 en SROIE. Las dos redes mejoran en SROIE, de donde salen sus recibos de entrenamiento, y empeoran en CORD, que no han visto nunca. Parece que aprenden las costumbres de esos recibos, no a juzgar lecturas, aunque no lo hemos comprobado aparte. Un voto sin entrenar viaja mejor, y es el que entra en many-ocr-11.

## 24-12-2026 · Qué no mejora al jurado, y un voto letra a letra que sí

**Sin versión nueva.** Todo lo de esta entrada es validación: F1 de palabras exactas en 800 recibos de CORD.

**El recorte espejo empeora el jurado.** Probamos un miembro que ve la cabeza del renglón y pierde el pie, contra otro con el recorte de siempre y distinta semilla. La esperanza era que fallara en cosas distintas. Falla más, sin compensarlo (`jury_look.py`):

| | F1 |
|---|---|
| Espejo solo, contra el recorte que deja el pie | −3,76 ± 0,29 |
| Quinto miembro: espejo contra otra semilla | −0,40 ± 0,12 |
| Quinto miembro: otra semilla contra no añadir nada | +0,20 ± 0,10 |

El espejo usó el corrector entrenado para el otro recorte, así que parte de su mal resultado puede venir de ahí. La mejora de la otra semilla está justo en dos errores típicos, entre once comparaciones: no la damos por buena.

**Tres pasadas para el lector pequeño.** Ayudan al lector (CORD, líneas: +1,95 ± 0,77), pero el jurado casi no lo nota: +0,12 ± 0,09.

**Ahorrar trabajo cuesta acierto** (`light.py`). Aceptar la lectura de los dos pequeños cuando coinciden y están seguros, sin llamar a nadie más, ahorra un 13 % del tiempo de las redes y pierde 0,26 ± 0,07. Quitar un miembro ahorra un 7 % y pierde entre 0,16 y 0,24. El tiempo tampoco se va en el detector: son 38 ms de los 350 que tarda una página de validación (`where_ms.py`). Unas cuatro quintas partes del resto son los lectores y correctores, así que lo siguiente es hacer más rápidas las redes, no llamarlas menos.

**Votar letra a letra, gratis.** Hoy el jurado elige una de las cuatro lecturas entera. Si se alinean y cada letra en disputa se decide por separado, sin entrenar nada, gana +0,27 ± 0,06 en los 800 recibos. En los 60 de SROIE es +0,06 ± 0,13, dentro del ruido. Es poco para gastar un examen, pero es el listón que debe superar cualquier red.

**Lo siguiente (ya medido, ver arriba): difusión con las cuatro lecturas delante** (`juror.py`). Una red pequeña (0,52 M) ve las cuatro lecturas alineadas, con la seguridad de cada letra, y decide solo donde chocan. La versión de difusión destapa primero lo más seguro y se apoya en ello; su control decide todo de una vez. Mismos datos y pasos, tres semillas por bando. Hay sitio para mejorar: en los renglones de entrenamiento, el jurado acierta el 57 % de las letras en disputa y alguna de las cuatro lecturas trae la buena en el 87 %.

## 23-12-2026 · many-ocr-10: un jurado de lectores que sabe cuándo discrepa

**Versión nueva para páginas enteras, elegida en validación y examinada una sola vez.** Mira cada renglón con dos recortes distintos. Si las dos lecturas coinciden, esa es la respuesta. Si no, pide dos lecturas más y se queda con el texto que menos dista de todos. Cuánto discrepan sirve además de medida de duda: lo muy discutido no se escribe (`team.py`).

**De dónde sale.** El recorte que deja entero el pie de la coma, con el lector entrenado para él, no ganó al actual en 800 recibos de validación de CORD: +0,18 ± 0,21 de F1. Baja las comas leídas como punto de 499 a 331, pero pierde en otras cosas. Dar un recorte a cada lector de la pareja tampoco ayuda: −0,10 ± 0,14. Dos lectores que fallan en cosas distintas sí sirven para otra cosa: saber cuándo no fiarse.

**Qué aporta cada parte** (F1, 800 recibos de CORD, validación). El corte de duda se elige en una mitad de los recibos y se puntúa en la otra; aquí many-ocr-09 también lleva su mejor corte:

| | Contra many-ocr-09 |
|---|---|
| Cuatro lecturas, votando, sin usar la discrepancia | +0,77 ± 0,16 |
| Las mismas, con la discrepancia como duda | **+1,61 ± 0,19** |
| Control: cuatro lecturas con un solo recorte, con discrepancia | +1,07 ± 0,16 |
| Dos recortes contra un solo recorte, a cuatro lecturas | +0,54 ± 0,16 |

Llamar a las cuatro solo cuando las dos primeras discrepan, en el 30 % de los renglones, deja casi todo: F1 86,35 frente a 86,45.

**Ya montado, en validación**

| F1 de páginas | many-ocr-10 | many-ocr-09 | Diferencia |
|---|---|---|---|
| CORD, 800 recibos | 86,4 | 84,5 | **+1,88 ± 0,20** |
| CORD, los 100 de siempre | 87,9 | 86,5 | +1,38 ± 0,43 |
| SROIE, 60 recibos | 91,1 | 90,8 | +0,32 ± 0,20 |

**La difusión no pone nada aquí.** El mismo jurado con correctores sin difusión da lo mismo: −0,05 ± 0,11 en los 800 recibos.

**Examen de páginas.** Palabras exactas (F1), un núcleo, rivales con sus ajustes de fábrica:

| Lector | SROIE | CORD | ms por página (mediana) |
|---|---|---|---|
| **detector propio + many-ocr-10** | **88,5** | **84,9** | 417 |
| detector propio + many-ocr-09 | 87,9 | 82,6 | 208 |
| detector propio + many-ocr-08 | 87,3 | 80,9 | **201** |
| PP-OCRv6 small | 83,7 | 84,6 | 3.235 |
| PP-OCRv6 tiny | 75,4 | 78,6 | 618 |
| Tesseract 5 | 70,1 | 45,7 | 232 |

Contra many-ocr-09: +0,61 ± 0,09 en SROIE y +2,28 ± 0,53 en CORD. Contra PP-OCRv6 small: +4,76 ± 0,29 en SROIE y +0,31 ± 0,97 en CORD, que es un **empate**, con casi ocho veces menos tiempo. Ninguno de los rivales medidos en páginas acierta más y tarda menos a la vez.

**Lo que esto no dice.** Nuestro corte de duda se ajustó con recibos de CORD de validación; PP-OCR va con el suyo de fábrica. Faltan rivales de páginas, sobre todo OCRia, que en líneas sueltas de CORD sigue nueve puntos por delante de many-ocr-09. Usa cuatro lectores pequeños, dos grandes y dos correctores: 8,4 millones de parámetros en total, contando el detector. Es un solo entrenamiento de cada pieza.

**En líneas sueltas no hay versión nueva.** Sin página no hay dos recortes, y el jurado gana solo +0,40 ± 0,25 en SROIE y +0,76 ± 0,55 en CORD (validación): menos de dos errores típicos, así que no se examinó.

**Los recibos repetidos no nos favorecían.** Quitamos del examen de líneas los ocho recibos de SROIE que también están en entrenamiento y volvimos a puntuar las lecturas guardadas (`rescore.py`). many-ocr-09 pasa de 86,27 % a 86,40 %; los rivales suben parecido. Eran recibos difíciles para todos, y el orden no cambia.

## 23-12-2026 · many-ocr-09: una validación ocho veces mayor y el primer examen de páginas

**Versión nueva, elegida en validación y examinada una sola vez.** Es el lector entrenado con fotos reales de recibos (CORU), comas térmicas y los recortes que hace nuestro propio detector, con su corrector reentrenado.

**Primero no llegó al listón.** Habíamos escrito que tenía que ganar a many-ocr-08 en páginas de CORD por dos errores típicos. Con las 100 páginas de validación quedó en +1,05 ± 0,57: 1,8 errores típicos. No se hizo el examen.

**El problema era el tamaño de la validación.** Los 800 recibos del reparto de entrenamiento de CORD no los habíamos usado nunca, así que sirven de validación (`cordbig.py`). Con el candidato y el criterio escritos antes de leerlos:

| F1 de palabras exactas, 800 recibos de CORD | Diferencia |
|---|---|
| Candidato contra many-ocr-08 | **+1,69 ± 0,23** |
| Entrenar con nuestros recortes contra los de la etiqueta, mismos renglones, sin corrector | +0,59 ± 0,12 |
| Corrector con difusión contra su gemelo sin difusión | +0,13 ± 0,08 |
| Candidato contra PP-OCRv6 small | −2,47 ± 0,44 |

En las 100 páginas de antes, los recortes propios no se distinguían de su control (+0,30 ± 0,38). La ventaja de la difusión sigue siendo de décimas y no llega a dos errores típicos.

**Examen de líneas**

| | SROIE | CORD | Sintéticas | ms por línea, recibos |
|---|---|---|---|---|
| many-ocr-09 | 86,3 % | 76,8 % | 85,4 % | 3,2 |
| many-ocr-08 | 85,4 % | 72,1 % | 85,3 % | 3,2 |
| Diferencia | +0,87 ± 0,39 | **+4,72 ± 0,92** | +0,1 | |

OCRia-nano-1.5 sigue por delante en líneas de CORD: 85,8 %.

**Primer examen de páginas enteras** (`page_exam.py`). Palabras exactas (F1), un núcleo, rivales con sus ajustes de fábrica:

![Páginas enteras: acierto frente a tiempo](paginas.svg)

| Lector | SROIE | CORD | ms por página (mediana) |
|---|---|---|---|
| **detector propio + many-ocr-09** | **87,9** | 82,6 | 208 |
| detector propio + many-ocr-08 | 87,3 | 80,9 | **201** |
| PP-OCRv6 small | 83,7 | **84,6** | 3.235 |
| PP-OCRv6 tiny | 75,4 | 78,6 | 618 |
| Tesseract 5 | 70,1 | 45,7 | 232 |

many-ocr-09 gana a la 08 por +0,57 ± 0,12 en SROIE y +1,72 ± 0,72 en CORD. A PP-OCRv6 small le gana en SROIE por 4,15 ± 0,29 y pierde en CORD por 1,95 ± 1,05, unas quince veces más rápido. La lectura limpia es CORD: con otros recibos de SROIE sí hemos entrenado. Los tiempos salen de una de cada ocho páginas, con el equipo libre.

**Lo que hay que saber de estos datos** (`dup_look.py`). Ocho recibos del examen de SROIE son la misma imagen que uno de entrenamiento. Lo vimos antes de examinar y no cuentan en la tabla de páginas: quedan 353 de SROIE y 100 de CORD. En las tablas de líneas de todas las versiones sí siguen dentro, porque los renglones se recortaron antes de descubrirlo. También dos de las 60 páginas de validación de SROIE se repiten en entrenamiento.

**Cortábamos el rabito de la coma.** Con 800 páginas se ve mejor el fallo de signos: 499 de 4.072 comas en cifras se leen como punto. Ceñimos la caja un 8 % por arriba y por abajo, y el rabito está justo abajo. Sin entrenar nada, solo cambiando el recorte (`edge_look.py`):

| Recorte arriba / abajo | Comas leídas como punto | F1 |
|---|---|---|
| 8 % / 8 % (el actual) | 499 | 84,5 |
| 8 % / 0 | 354 | 84,3 |
| 12 % / 0 | 313 | 84,3 |
| 16 % / 0 | 251 | 83,4 |
| 12 % / 12 % | 948 | 81,7 |

Las comas mejoran y el total no: el lector aprendió con recortes centrados y pierde en lo demás lo que gana ahí.

**En marcha:** entrenarlo con el recorte que deja el pie entero (12 % arriba, nada abajo), contra el mismo entrenamiento con el recorte actual.

## 23-12-2026 · La coma mejora, la página no

**No hay versión nueva; el examen no se ha tocado.** Todo en validación.

**Entrenar con comas de rabito corto funciona en líneas.** El control son las mismas 40.000 líneas, con el mismo desgaste y la coma normal de cada tipografía. Diferencia a favor de la coma térmica:

| Lector | Sintéticas | SROIE | CORD |
|---|---|---|---|
| Pequeño, dos semillas | +0,05 ± 0,15 | +0,12 ± 0,29 | **+1,35 ± 0,51** |
| Grande, una semilla | −0,11 ± 0,21 | +0,80 ± 0,41 | +1,10 ± 0,69 |

Las comas de miles leídas como punto bajan del 26 % (sin líneas añadidas) al 24 % con el control y al 19 % con la coma térmica, en el lector pequeño. Los puntos leídos como coma no aumentan: 2 de unos 165 en todos los casos. Es una mejora parcial: sigue fallando casi una de cada cinco. Además, la idea salió de mirar fallos de esta misma validación, así que la cifra puede ser optimista.

**En páginas no se distingue del ruido.** F1 de palabras exactas:

| Comparación | SROIE | CORD |
|---|---|---|
| Coma térmica contra su control, sin corrector | −0,10 ± 0,19 | +0,30 ± 0,41 |
| Con corrector de difusión, contra many-ocr-08 | −0,05 ± 0,26 | +0,41 ± 0,55 |
| Con corrector sin difusión, contra many-ocr-08 | +0,04 ± 0,25 | +0,39 ± 0,56 |
| Difusión contra su gemelo sin difusión | −0,08 ± 0,08 | +0,02 ± 0,16 |

Habíamos fijado de antemano que la versión nueva tenía que ganar a many-ocr-08 en páginas de CORD por dos errores típicos. No llega. Con el corrector encima, las líneas de CORD tampoco mejoran con claridad: +0,62 ± 0,67 con difusión y +0,14 ± 0,67 sin ella.

**En páginas de CORD no perdemos más palabras que PP-OCRv6 small: escribimos más de la cuenta** (`extra_look.py`). De 2.236 palabras etiquetadas, many-ocr-08 pierde 332 y PP-OCRv6 small también 332. Pero nosotros escribimos 327 que no están en la etiqueta, y ellos 227. La diferencia se reparte sobre todo en signos o mayúsculas mal puestos (100 contra 52), trozos de una o dos letras (57 contra 14) y signos sueltos (29 contra 9).

**Exigir más certeza a los trozos cortos no lo arregla** (`short_cut.py`). Con el corte elegido en la mitad de las páginas y medido en la otra mitad, no gana a un corte único: −0,01 ± 0,11 en CORD con many-ocr-08 y +0,08 ± 0,20 con el lector nuevo.

**Nuestras cajas no son como las de las etiquetas** (`box_gap.py`). Miden la altura del renglón y además, de mediana, un 11 % por arriba y un 10 % por abajo en CORD, un 14 % y un 19 % en SROIE, y entre un 11 % y un 20 % por cada lado. El lector se ha entrenado siempre con recortes ideales.

**En marcha:** entrenarlo con los recortes que recibe de verdad (`pboxes.py`). Nuestro detector pasa por 566 recibos de entrenamiento de SROIE, una vez tal cual y dos deformados como fotos. El control son los mismos renglones de las mismas páginas, recortados por la etiqueta.

## 23-12-2026 · Una coma con el rabito corto

**No hay versión nueva; el examen no se ha tocado.** Todo en validación.

**El corrector sobre los lectores nuevos mejora mucho las líneas y nada las páginas.** Tres semillas del corrector y una pareja de lectores, contra el corrector de many-ocr-08 sobre los lectores viejos:

| Prueba | Con difusión | Sin difusión |
|---|---|---|
| Líneas de CORD | **+7,09 ± 1,09** | **+7,15 ± 1,03** |
| Líneas de SROIE | +0,37 ± 0,36 | +0,53 ± 0,32 |
| Líneas generales | **+1,51 ± 0,24** | **+1,36 ± 0,24** |
| Páginas de CORD, F1 | −0,08 ± 0,54 | 0,00 ± 0,54 |
| Páginas de SROIE, F1 | +0,26 ± 0,26 | +0,45 ± 0,26 |

Habíamos decidido de antemano que la versión nueva tenía que ganar también en páginas, así que no gastamos el examen. La difusión vuelve a empatar con su gemelo sin difusión.

**Por qué no llega a las páginas** (`page_why.py`, una semilla). Con las cajas verdaderas el lector nuevo sí gana en CORD: F1 de 84,3 a 86,7. Con las de nuestro detector, recortadas un 8 % por lado, se queda igual: 85,2 y 85,3. La explicación más probable es que ese recorte ya quitaba los restos de los renglones vecinos, justo lo que el lector nuevo había aprendido a ignorar.

**El fallo de signos que más se repite es una coma.** En las líneas de CORD el lector pequeño lee como punto 91 de 344 comas de miles, el 26 %. Al revés solo pasa 2 veces en 165. La impresora térmica dibuja la coma como un punto con un rabito muy corto, y las tipografías con las que entrenamos lo tienen largo.

**Desconfiar del punto ayuda, sin entrenar nada** (`page_sep2.py`). Se suma una ventaja fija a la coma, ajustada en la mitad de las páginas y medida en la otra mitad. F1 en páginas de CORD:

| Lector | Tal cual | Ventaja a la coma, línea a línea | Lo mismo, sumando toda la página |
|---|---|---|---|
| many-ocr-08 | 85,25 | 86,15 (+0,90 ± 0,22) | 86,43 |
| Nuevo, semilla 0 | 85,31 | 86,36 (+1,05 ± 0,26) | 86,50 |
| Nuevo, semilla 1 | 85,11 | 86,25 (+1,14 ± 0,28) | 86,48 |
| Nuevo, semilla 2 | 85,31 | 86,26 (+0,96 ± 0,24) | 86,31 |

Que todo el recibo decida junto su separador suma entre 0,05 y 0,28 más, dentro del ruido. Dos cautelas: la ventaja elegida está en el borde de lo probado, y se ajusta con páginas de CORD, donde la coma es más frecuente; en otros recibos podría estorbar. Por eso no la publicamos como mejora. PP-OCRv6 small sigue por delante en CORD, con 87,2.

**El lector grande con pérdida ciega da lo mismo con otra semilla:** SROIE +0,75 ± 0,40 y CORD −0,51 ± 0,67 respecto a la primera.

**En marcha:** atacar la causa. `thermal.py` dibuja 40.000 líneas con comas de rabito corto; el control son las mismas líneas, con el mismo desgaste y la coma normal de cada tipografía. Dos semillas del lector pequeño, una del grande y el corrector reentrenado encima.

## 23-12-2026 · Fotos reales de recibos, y una pérdida que no mira los espacios

**No hay versión nueva; el examen no se ha tocado.** Todo en validación, una pasada de entrenamiento más sobre los lectores que ya había.

**Las fotos reales ayudan en CORD.** Hasta ahora lo único real que veía el lector eran escaneos de SROIE. Se añaden 9.951 líneas de fotos de recibos de CORU (`coru.py`). El control recibe el mismo número de líneas, pero repetidas de SROIE.

**Pero enseñaban a comerse los espacios.** Con esas fotos el lector escribía «CASH50,000» o «SubtotalRp 36.000»: los fallos que eran solo de espacios subían del 2,5 % al 6,3 % de las líneas de CORD. La etiqueta de CORU es una lista de palabras y signos, y no dice dónde hay espacio en el papel.

**Arreglo: pérdida ciega a los espacios** (`train3.py --blind`). Solo en las líneas de CORU, un espacio cuenta como «aquí no hay letra». Esas fotos enseñan letras; los espacios se aprenden de las demás líneas. Leer cuesta lo mismo.

Líneas de CORD leídas exactas (%):

| Lector | Control (SROIE repetido) | Con CORU | Con CORU, ciega a los espacios |
|---|---|---|---|
| Pequeño (dos semillas) | 64,7 | 68,0 | **70,7** |
| Grande (una semilla) | 66,5 | 69,0 | **72,4** |

Diferencia de la versión ciega, en puntos:

| Comparación | SROIE | CORD | Sintético |
|---|---|---|---|
| Pequeño, contra CORU normal | −0,38 ± 0,23 | **+2,75 ± 0,54** | −0,13 ± 0,11 |
| Pequeño, contra el control | −0,95 ± 0,34 | **+6,05 ± 0,81** | −0,71 ± 0,18 |
| Grande, contra CORU normal | +0,30 ± 0,32 | **+3,47 ± 0,74** | +0,25 ± 0,17 |
| Grande, contra el control | −0,80 ± 0,45 | **+5,92 ± 0,96** | −0,20 ± 0,23 |

El precio es perder algo menos de un punto en SROIE frente a un control que repite SROIE. Los fallos solo de espacios bajan al 3,6-3,9 %, todavía algo por encima del control. El error típico no incluye la variación entre semillas, y el grande solo tiene una.

**En páginas enteras** solo está medida la versión normal, sin corrector y con dos semillas del lector pequeño: F1 +1,40 ± 0,48 en CORD y +0,36 ± 0,19 en SROIE contra el control. Con un corrector que no se entrenó para estos lectores, la ventaja en CORD queda en +0,39 ± 0,53, dentro del ruido. Falta medir la versión ciega.

**Corrector reentrenado sobre los lectores que conocen a los vecinos** (tres semillas del corrector, una pareja de lectores). En líneas de CORD gana 3,47 ± 0,72 puntos al corrector anterior sobre los lectores viejos. En páginas empata con many-ocr-08: con difusión, −0,04 ± 0,23 en SROIE y +0,32 ± 0,46 en CORD. La difusión tampoco gana aquí a su control: −0,26 ± 0,10 en páginas de SROIE y +0,20 ± 0,18 en CORD.

**El lector grande también aprende a ignorar a los vecinos**: +2,33 ± 0,61 en CORD y +0,65 ± 0,32 en SROIE, dos semillas, líneas recortadas.

**En marcha:** corrector nuevo sobre los lectores ciegos a los espacios, con tres semillas y su gemelo sin difusión, y medirlo en páginas.

## 23-12-2026 · Páginas enteras: el detector se repite y el lector aprende a ignorar a los vecinos

**No hay versión nueva; el examen no se ha tocado.** Todo en validación (60 páginas de SROIE y 100 de CORD).

**El detector propio da casi lo mismo con tres entrenamientos.** Detector + many-ocr-08, palabras exactas (F1):

| Detector | SROIE | CORD |
|---|---|---|
| Semilla 0 (la publicada) | 90,1 | 85,2 |
| Semilla 1 | 89,8 | 84,3 |
| Semilla 2 | 90,1 | 84,5 |
| **Media** | **90,0** | **84,7** |
| PP-OCRv6 small | 84,7 | 87,2 |

La primera semilla era la mejor de las tres en CORD: la cifra honrada es 84,7, unos 2,5 puntos por debajo de PP-OCRv6 small.

**Enseñar trozos de los renglones vecinos ayuda en CORD** (`nearby.py`, lector pequeño, dos semillas). El control recibe los mismos recortes con papel vacío alrededor. Diferencia en puntos:

| Prueba | SROIE | CORD |
|---|---|---|
| Líneas ya recortadas, aciertos | −0,42 ± 0,31 | **+2,79 ± 0,60** |
| Página, recorte del detector tal cual, F1 | **+0,65 ± 0,21** | **+0,76 ± 0,29** |
| Página, recorte un 8 % más ceñido por lado, F1 | +0,09 ± 0,15 | +0,50 ± 0,27 |

Con el recorte ceñido, que es el que usamos, la ventaja en páginas ya no se distingue del ruido: ceñir el recorte quita casi los mismos restos sin entrenar nada. En líneas sintéticas el cambio es −0,24 ± 0,15.

**Volver a recortar desde la página no funciona** (`recrop.py`). Cuando el lector duda, la segunda mirada recortaba otra vez el renglón, más holgado, más ceñido o ajustado a la tinta, en vez de estirar la misma tira. Mismos renglones releídos, 2.426 de 4.984. Con el corrector de many-ocr-08, los cinco recortes quedan entre 0,5 y 1,9 puntos por debajo en CORD y entre 0,0 y 0,5 en SROIE. Sin el corrector también pierden en CORD. Una reserva: el recorte de partida se había elegido sobre estas mismas páginas.

**En marcha:** reentrenar el corrector sobre los lectores que conocen a los vecinos, con tres semillas y su gemelo sin difusión, y repetir el lector grande con otra semilla.

## 23-12-2026 · Las líneas generales se curan; el recibo entero queda descartado

**No hay versión nueva; el examen no se ha tocado.** Todo en validación, tres semillas por versión y una pasada.

**Entrenar también con 40.000 líneas que no son recibos arregla casi todo el daño de many-ocr-08** (`mixdoc.py`). Contra el mismo corrector entrenado solo con recibos (este, con dos semillas), en puntos:

| Corrector | Líneas generales | SROIE | CORD |
|---|---|---|---|
| Entrenado con difusión | **+2,27 ± 0,17** | −0,93 ± 0,17 | −0,16 ± 0,43 |
| Sin difusión | **+2,31 ± 0,17** | −0,36 ± 0,24 | +0,03 ± 0,34 |

En líneas generales queda a unas 0,4 de many-ocr-07, en vez de a 2,7. El precio es perder algo en SROIE.

**Subir el mando del recibo empeora CORD.** Mismos pesos, con el mando a 1 contra el mando a 0:

| Corrector | SROIE | CORD |
|---|---|---|
| Con difusión | +0,03 ± 0,15 | −0,96 ± 0,37 |
| Sin difusión | −0,18 ± 0,15 | −0,87 ± 0,43 |

Con el mando a la mitad tampoco mejora en recibos reales. Junto con la prueba anterior, son dos intentos fallidos: el corrector con el recibo entero se abandona.

**La difusión tampoco gana aquí a su control.** En SROIE pierde entre 0,4 y 0,5 puntos con una pasada; en CORD empata.

**En páginas enteras el corrector sí cuenta; cuál de ellos, apenas.** Palabras exactas (F1), mismo detector:

| Corrector | SROIE | CORD |
|---|---|---|
| Ninguno (many-ocr-07) | 88,6 | 83,5 |
| El de many-ocr-08 | 90,1 | 85,2 |
| Con líneas generales, difusión (dos semillas) | 89,9 y 89,9 | 85,2 y 84,6 |
| Con líneas generales, sin difusión (dos semillas) | 89,9 y 90,3 | 84,6 y 84,7 |

**En marcha: renglones pegados** (`nearby.py`, `page_multi.py`). Un recorte sacado de una página trae trozos del renglón de arriba y del de abajo, y algo de inclinación; los lectores solo habían visto líneas limpias. Se reentrenan una pasada con esos restos alrededor. El control recibe los mismos recortes e inclinaciones, pero con papel vacío alrededor. Además se repite el detector con otras dos semillas.

## 23-12-2026 · Leer páginas enteras (validación, un solo entrenamiento del detector)

many-ocr ya no necesita que otro programa le recorte los renglones: tiene un detector propio de 0,28 M de parámetros (`detect.py`).
Se entrena 14 minutos con recibos de SROIE y párrafos sintéticos deformados como fotos. CORD no se usa para entrenar.

Palabras exactas de la página, sin mirar el orden; un núcleo y ajustes de fábrica de cada rival:

| Lector | SROIE F1 | CORD F1 | ms por página (mediana) |
|---|---|---|---|
| detector propio + many-ocr-08 | 90,1 | 85,2 | 130 |
| PP-OCRv6 small | 84,7 | 87,2 | 2.540 |
| PP-OCRv6 tiny | 74,1 | 82,2 | 414 |
| Tesseract 5 | 75,6 | 50,5 | 175 |

- **Cuidado con SROIE:** nuestro detector y nuestro lector entrenaron con otros recibos de ese juego; los rivales, no. La comparación limpia es CORD.
- **CORD no etiqueta todo lo impreso**, así que la precisión castiga a todos por leer texto sin etiqueta.
- **Lo que falló primero:** la veta de la madera parecía texto (7.734 cajas para 4.270 renglones). Con maderas, telas y texto ilegible como contraejemplos bajó a 4.984, y descartar los renglones de los que el propio lector duda subió la precisión en CORD de 67,0 a 85,3.
- **Falta:** más semillas, un solo examen en test y el orden de lectura. Todavía no es una versión nueva.

## 23-12-2026 · many-ocr-08: un corrector de letras dudosas

**Qué cambia.** Después de los dos lectores de many-ocr-07, una red de 1 millón de parámetros corrige solo las letras dudosas (los lectores chocan, o la probabilidad baja de 0,9). Ve la línea entera, los rasgos de la imagen y las dos lecturas. Entrena en 129 segundos y añade unos 0,4 ms por línea en recibos.

**En el examen**, contra many-ocr-07, línea a línea:

| Examen | many-ocr-07 | many-ocr-08 | Diferencia |
|---|---|---|---|
| SROIE, recibos escaneados | 83,4 % | **85,4 %** | +2,0 ± 0,4 |
| CORD, fotos de recibos | 69,8 % | **72,1 %** | +2,2 ± 0,7 |
| Líneas sintéticas generales | **87,0 %** | 85,3 % | −1,7 |
| ms por línea, recibos | **2,8** | 3,2 | +0,4 |

- **Empeora las líneas que no son recibos.** El corrector solo ha visto recibos al entrenar. En validación el fallo es igual de claro: 90,3 % antes y 87,7 % después. Quien no lea recibos debe seguir con many-ocr-07.
- En CORD, OCRia-nano-1.5 sigue muy por delante: 85,8 %.

**La mejora no es de la difusión.** El corrector elegido se entrenó con difusión, pero lee en una sola pasada. Su gemelo sin difusión acierta lo mismo. Ocho pasadas tampoco se separan del ruido y cuestan 1,1 ms más. Validación, dos semillas, viendo una sola línea:

| Difusión contra su control | SROIE | CORD |
|---|---|---|
| 1 pasada | +0,17 ± 0,20 | +0,13 ± 0,29 |
| 8 pasadas | +0,12 ± 0,19 | +0,47 ± 0,31 |

**El recibo entero no ayuda, y en CORD puede estorbar** (`docnet.py`). Mismas condiciones, dos semillas:

| Líneas exactas en validación | SROIE | CORD |
|---|---|---|
| many-ocr-07, sin corrector | 86,7 % | 67,3 % |
| Difusión, una línea, 8 pasadas | 88,9 % | **70,5 %** |
| Sin difusión, una línea | 88,7 % | 70,1 % |
| Difusión, recibo entero, 8 pasadas | **89,1 %** | 69,5 % |
| Sin difusión, recibo entero | 89,0 % | 68,2 % |
| Letra a letra, recibo entero | 88,8 % | 67,4 % |

- Con el recibo entero, la difusión sí gana en CORD a la misma red sin difusión (+1,4 ± 0,5) y a la que escribe letra a letra (+2,1 ± 0,5). En SROIE empatan.
- Pero ninguna versión con el recibo entero supera en CORD a las que ven una sola línea. Sin difusión, pierde por 1,9 ± 0,7. La difusión aguanta mejor un contexto que confunde; todavía no saca provecho de él.
- Ordenar las líneas de CORD por su altura en la foto tampoco lo arregla: entre −0,25 y +0,1 puntos, dos semillas.
- El ± agrupa por recibo y no incluye la variación entre semillas.

**En marcha** (`mixdoc.py`), tres semillas por versión:

- *Curar las líneas generales:* 40.000 líneas que no son de recibo entran en el entrenamiento del corrector.
- *Contexto con mando:* una misma red aprende a leer la línea sola y dentro del recibo. Al leer se mezclan las dos respuestas con un mando, como la guía de los generadores de imágenes. Con el mando a cero ignora el recibo. Si subirlo no mejora, el recibo no aporta.

## 23-12-2026 · Difusión con el recibo entero: el techo, antes de entrenar

**No hay versión nueva; el examen no se ha tocado.** Todo en validación.

**La prueba corregida también empata.** Con la máscara bien puesta (13 % de letras tapadas en SROIE y 28 % en CORD), la difusión entre los dos lectores queda igual que la misma red sin difusión. Dos semillas, en puntos:

| Contra su control | Sintéticas | SROIE | CORD |
|---|---|---|---|
| Difusión que escribe | +0,06 ± 0,03 | 0,00 ± 0,05 | +0,04 ± 0,13 |
| Difusión como juez | +0,05 ± 0,03 | 0,00 ± 0,00 | −0,04 ± 0,07 |
| Escribe, preentrenada con texto | +0,21 ± 0,06 | −0,15 ± 0,09 | −0,04 ± 0,18 |

Es el segundo empate válido, así que dejamos la difusión línea a línea.

**La idea nueva** (`receipt_docs.py`, `slots.py`, `docnet.py`). many-ocr-07 lee todas las líneas y el recibo se convierte en una sola fila de letras. Una red corrige solo las dudosas (los dos lectores chocan, o la probabilidad baja de 0,9), viendo todas las líneas a la vez.

**Cuánto podría arreglar un corrector perfecto** (`ceiling.py`). Es un límite, no un resultado:

| Líneas falladas por many-ocr-07, en puntos | SROIE | CORD |
|---|---|---|
| Se arreglan cambiando solo letras dudosas | 6,3 | 24,0 |
| Fallo donde el lector está seguro: fuera de alcance | 7,0 | 8,7 |
| La palabra correcta ya está leída en otra línea del recibo (en cualquiera de los dos casos) | 0,8 | 3,0 |

En CORD hay mucho que corregir, pero copiar de otra línea explica poco. Si el recibo entero ayuda más, será por el formato común (coma o punto) o por las cuentas.

**En marcha.** La misma red, con los mismos datos y pasos, en cinco versiones y dos semillas: difusión, sin difusión, letra a letra, y las dos primeras viendo una sola línea. Aprende con recibos reales de SROIE y con 10.400 recibos inventados cuyas cuentas cuadran.

## 23-12-2026 · La máscara estaba mal: una prueba de difusión que no valía

**No hay versión nueva; el examen no se ha tocado.** Todo en validación, línea a línea, dos semillas.

**El error.** La prueba de difusión entre el lector pequeño y el grande debía tapar solo las letras en las que no coinciden. Comparaba las lecturas franja a franja, y dos lectores distintos no colocan cada letra en la misma franja. Resultado: casi toda la línea quedaba tapada y la difusión apenas veía letras vecinas, que son su única ventaja sobre el control. Ese empate no cuenta. El de las dos miradas del mismo lector sí: allí se tapaba el 14 % y el 27 %.

| Letras tapadas en las líneas con choque | SROIE | CORD |
|---|---|---|
| Antes, franja a franja | 84 % | 78 % |
| Ahora, alineando letra a letra (`clashfix.py`) | 13 % | 28 % |

Las dos filas no cuentan exactamente las mismas líneas: antes también se tapaban muchas en las que las dos lecturas eran idénticas; ahora esas no se tocan.

**Una segunda mirada con memoria no sustituye al lector grande** (`memo.py`). Una copia del pequeño, con tres bloques más, lee la línea ancha. Leyendo sola:

| Validación | Sintéticas | SROIE | CORD |
|---|---|---|---|
| Con los rasgos de la primera lectura, contra el grande | +2,7 ± 0,3 | +1,4 ± 0,5 | +1,7 ± 0,9 |
| Con esos rasgos, contra la misma red sin memoria | +0,8 ± 0,2 | +1,6 ± 0,4 | +0,3 ± 0,7 |
| Con difusión, contra la misma red sin memoria | +0,1 ± 0,2 | +0,5 ± 0,3 | +0,2 ± 0,5 |

- Dentro de many-ocr-07, votando con el pequeño, la mejora desaparece: con rasgos queda en −0,6 ± 0,3 en SROIE y −1,9 ± 0,7 en CORD frente a votar con el grande.
- Una explicación probable, sin comprobar: al partir de los mismos pesos que el pequeño, repite sus errores, y para votar conviene un lector que se equivoque en otras cosas.
- La difusión como memoria no gana a su control, ni con un paso ni con dos.

**En marcha: la prueba repetida, y la difusión como juez** (`clashfix.py`). Con la máscara corregida, el refinador se usa de dos formas: *escribir* lo que quiera en cada choque, o solo *juzgar* cuál de las dos lecturas es más probable, sin poder inventar. Bandos: difusión, difusión preentrenada con texto y la misma red sin difusión; se comparan también con many-ocr-07.

## 23-12-2026 · many-ocr-07: decidir letra a letra

**Cambio:** dos piezas. El lector pequeño entrena 10 pasadas en vez de 6, y cuando pequeño y grande no coinciden ya no se elige una línea entera: se alinean las dos lecturas y **cada choque se decide por separado** (`vote.py`, `relook.py`). Gana el lector más seguro en las franjas de ese choque, sumando la certeza de su línea completa. Votar no añade entrenamiento.

Validación, línea a línea, dos semillas del pequeño y dos del grande:

| Validación | Sintéticas | SROIE | CORD |
|---|---|---|---|
| Pequeño de 10 pasadas contra 6, a una mirada | +2,4 ± 0,2 | +2,0 ± 0,5 | +2,0 ± 0,7 |
| Cascada con el pequeño nuevo contra la anterior | +1,0 ± 0,2 | +0,5 ± 0,3 | +1,0 ± 0,4 |
| Votar cada choque contra elegir la línea entera | +0,4 ± 0,1 | +0,4 ± 0,2 | +0,7 ± 0,3 |

Examen, un núcleo:

| | SROIE | CORD | Sintéticas | ms, recibos |
|---|---|---|---|---|
| many-ocr-06 | 82,3 % | 68,3 % | 85,1 % | 3,1 |
| **many-ocr-07** | **83,4 %** | **69,8 %** | **87,0 %** | **2,8** |
| Diferencia, línea a línea | +1,1 ± 0,4 | +1,5 ± 0,8 | | |

- Es más rápida porque el pequeño duda menos: llama al grande en el 42 % de las líneas, no en el 51 %.
- En CORD la mejora del examen no llega a 2 errores típicos; en validación sí.
- Votar cuesta unos 0,07 ms por línea. Se probaron tres reglas de voto y se eligió la mejor en validación, así que su ventaja puede estar algo inflada. Con el pequeño anterior las tres reglas también suman.
- En SROIE gana a PP-OCRv5 por 1,7 ± 0,7 puntos y a OCRia-nano-1.5 por 2,9 ± 0,7, pero entrenó con recibos de ese mismo juego. **En CORD, que nunca ha visto, pierde contra OCRia por 16,0 ± 1,3.**
- **No lleva difusión.**

**Difusión entre los dos lectores: empate, pero la prueba no era válida** (`textpre.py`, `twolook.py --pre`). *Corrección posterior: aquí se publicó que la idea se abandonaba. La máscara tapaba cerca del 80 % de la línea, así que esta tabla no dice nada sobre la difusión; el detalle, en la entrada «La máscara estaba mal».* Un refinador corrige las franjas donde el pequeño y el grande no coinciden. Antes de ver una imagen aprende solo con texto. Dos semillas por bando:

| Validación, 1 paso | Sintéticas | SROIE | CORD |
|---|---|---|---|
| Difusión con texto contra el control sin difusión | +0,07 ± 0,06 | −0,10 ± 0,14 | −0,17 ± 0,21 |
| Difusión con texto contra difusión sin preentrenar | +0,11 ± 0,06 | −0,10 ± 0,14 | +0,04 ± 0,16 |

- Tampoco mejora con claridad a la cascada: +0,4 ± 0,4 en CORD y −0,2 ± 0,2 en SROIE. Votar, sin red ni entrenamiento, sí lo hace.

**En marcha: una segunda mirada que recuerda la primera** (`memo.py`). En vez de un lector grande que empieza de cero, una copia del pequeño ve la línea más ancha y recibe lo que dejó la primera lectura. Tres versiones de la misma red: sin memoria (control), con los rasgos ya calculados, y con **difusión**: las letras de la primera lectura, tapadas por orden de duda, son el estado que hay que limpiar mirando la imagen. Dos semillas por bando.

## 23-12-2026 · Maestro y puerta aprendida: dos ideas que no ganan a su control

**Todo en validación; el examen no se ha tocado y no hay versión nueva.**

**Que el grande enseñe al pequeño: gana al modelo de partida, no a entrenar más tiempo** (`train3.py --teacher`). El pequeño copia franja a franja las probabilidades del grande. El control es el mismo pequeño, sin maestro, con 10 pasadas en vez de 6.

| Validación, una mirada | Sintéticas | SROIE | CORD | Entrenamiento |
|---|---|---|---|---|
| Pequeño, 6 pasadas (2 semillas) | 86,3 % | 83,8 % | 59,8 % | 631 s |
| Pequeño con maestro, 6 pasadas (2 semillas) | 86,3 % | 84,8 % | 60,7 % | 895 s |
| Pequeño, 10 pasadas (1 semilla) | **88,6 %** | **85,1 %** | **61,3 %** | 935 s |
| **Con maestro contra 10 pasadas** | −2,3 ± 0,3 | −0,4 ± 0,5 | −0,6 ± 0,9 | |

- Con las mismas pasadas, el maestro suma 1,0 ± 0,4 en SROIE y nada claro en CORD (+0,9 ± 0,7). Con un tiempo de GPU parecido, pierde en sintéticas y no gana en ningún juego.
- No cuenta lo que costó entrenar al maestro: 977 segundos más.
- **Efecto secundario:** el pequeño con maestro sale menos seguro de sí mismo. Con el mismo umbral llamaría al grande en el 76 % de las líneas de CORD; el de 10 pasadas, en el 55 %.
- **Pista que sale del control:** la cascada con el pequeño de 10 pasadas da 89,8 % / 86,6 % / 67,1 % y llama menos al grande. Es una sola semilla: no se afirma nada hasta tener la segunda, que se está entrenando.

**Puerta aprendida: no ayuda en recibos** (`gate.py`). Una regresión logística sobre 13 números de la primera lectura predice si el grande arreglará la línea. Se compara con la certeza actual a igual número de llamadas, con validación cruzada en 5 partes, tres lectores pequeños y dos grandes.

| Aprendida contra certeza | Sintéticas | SROIE | CORD |
|---|---|---|---|
| 10 % de llamadas | +0,4 ± 0,1 | +0,3 ± 0,1 | +0,3 ± 0,3 |
| 20 % de llamadas | +0,8 ± 0,1 | +0,1 ± 0,1 | 0,0 ± 0,2 |
| 30 % de llamadas | +0,8 ± 0,1 | 0,0 ± 0,1 | −0,3 ± 0,2 |
| Las llamadas de hoy | +0,3 ± 0,1 | 0,0 ± 0,1 | −0,1 ± 0,2 |

- En recibos solo asoma una mejora en SROIE con un 10 % de llamadas, un punto en el que la cascada pierde demasiado acierto (CORD baja de 66,3 % a 63,5 %). Con más llamadas solo mejora en líneas sintéticas. La puerta se ajustó con líneas de los tres juegos, CORD incluido: jugaba con ventaja y aun así no gana en recibos.
- El grande arregla entre el 4,7 % y el 5,8 % de las líneas y rompe cerca del 2 %. La certeza media ya recoge casi todo lo que se puede saber por adelantado con esos números.

**En marcha: una difusión que aprende a escribir antes de ver** (`textpre.py`, `twolook.py --pre`). El refinador se preentrena solo con texto y después corrige las zonas donde el pequeño y el grande no coinciden. Controles: la misma difusión sin preentrenar y la misma red sin difusión. Dos semillas por bando. Si vuelve a empatar, la difusión entre lecturas se abandona.

## 23-12-2026 · many-ocr-06: el grande solo cuando hay duda

**Cambio:** many-ocr-05 lee la línea y, si duda, la segunda mirada (un 25 % más ancha, con el contraste estirado) ya no la hace él mismo, sino un lector de 1,63 M de parámetros. Se queda la lectura más segura de las dos (`cascade.py`).

| Examen, un núcleo | many-ocr-05 | many-ocr-06 | Mejora |
|---|---|---|---|
| SROIE | 81,4 % | **82,3 %** | +0,9 ± 0,4 |
| CORD, nunca entrenado | 67,5 % | **68,3 %** | +0,8 ± 0,8 |
| Sintéticas | 83,2 % | **85,1 %** | +1,9 |
| ms por línea, recibos | 2,16 | 3,09 | |

- **Se eligió en validación, con dos semillas del lector grande y dos del pequeño:** sintéticas +1,1 ± 0,2, SROIE +1,5 ± 0,3 y CORD +1,8 ± 0,5.
- **En el examen la mejora es menor.** La de CORD está dentro del ruido: arregla 54 líneas y rompe 44. La de SROIE apenas pasa de dos errores típicos: 88 y 60.
- **Frente a los demás:** en SROIE supera a OCRia-nano-1.5 por 1,8 ± 0,7 puntos, en 3,1 ms frente a 3,4. Con PP-OCRv5 latin (81,7 %) la diferencia es ruido, pero este tarda 22,9 ms. En CORD, OCRia sigue 17,6 puntos por delante (85,8 %).
- **El precio:** casi un milisegundo más, 2,35 M de parámetros en total en vez de 0,72 M, y 1.608 segundos de entrenamiento en vez de 631.
- El grande a dos miradas acierta más en validación (tabla de abajo), pero tarda 3,8 ms. Se descartó antes de mirar el examen, por velocidad.
- **Tampoco es difusión.**

| Validación, dos semillas | Sintéticas | SROIE | CORD | ms por línea, recibos |
|---|---|---|---|---|
| Pequeño, dos miradas (many-ocr-05) | 87,8 % | 84,9 % | 64,1 % | 2,1 |
| Grande, una mirada | 89,6 % | 86,1 % | 63,2 % | 2,3 |
| Pequeño y, si duda, grande (many-ocr-06) | 88,9 % | 86,4 % | 65,9 % | 3,1 |
| Grande, dos miradas | **90,3 %** | **87,2 %** | **67,2 %** | 3,8 |

**Difusión entre dos miradas: empata con su control** (`twolook.py`). Tapar solo donde las dos lecturas no coinciden y corregir ahí mejora a many-ocr-05 en validación, pero mejora lo mismo sin difusión. Dos semillas por bando, línea a línea:

| Validación | Sintéticas | SROIE | CORD |
|---|---|---|---|
| Con difusión, 1 paso, contra many-ocr-05 | +0,2 ± 0,1 | +0,6 ± 0,2 | +1,5 ± 0,4 |
| Sin difusión, contra many-ocr-05 | +0,2 ± 0,1 | +0,6 ± 0,2 | +1,5 ± 0,4 |
| **Difusión contra su control** | −0,07 ± 0,04 | +0,07 ± 0,09 | 0,00 ± 0,15 |

- Lo que ayuda es ver los rasgos de las dos miradas a la vez, no el estado de difusión. Cuatro pasos dan lo mismo que uno.
- Este refinador se queda por debajo de la cascada en SROIE y sintéticas, así que no entra en la versión nueva. No se ha medido su latencia.

Lo siguiente fue que el grande enseñara al pequeño: resultado en la entrada de arriba.

## 23-12-2026 · Un lector grande que solo trabaja cuando hay duda

**Todo en validación; el examen no se ha tocado y no hay versión nueva.**

**Tipografías inventadas: no mejoran.** Entrenar con letras a medio camino entre dos fuentes reales deja CORD igual (−0,04 ± 0,74), SROIE igual (+0,2 ± 0,5) y las sintéticas algo peor (−0,3 ± 0,2). Dos semillas por bando, comparación línea a línea.

**Un lector más grande sí mejora, pero no es gratis.** 1,63 M de parámetros en vez de 0,72 M, mismos datos, 977 segundos de entrenamiento. Y deja que el pequeño lea primero: si duda, la segunda mirada la hace el grande (`cascade.py`).

| Validación | Sintéticas | SROIE | CORD | ms por línea, recibos |
|---|---|---|---|---|
| Pequeño, dos miradas (many-ocr-05) | 87,8 % | 84,9 % | 64,1 % | 2,1 |
| Grande, una mirada | 89,4 % | 86,3 % | 62,3 % | 2,3 |
| Pequeño y, si duda, grande | 89,0 % | 86,5 % | 66,2 % | 3,1 |
| Grande, dos miradas | **90,3 %** | **87,3 %** | **67,2 %** | 3,8 |

- La cascada gana a many-ocr-05 en los tres juegos (+1,2 ± 0,2, +1,6 ± 0,4 y +2,1 ± 0,6) y cuesta un milisegundo más.
- A casi igual tiempo, un lector mayor y mirar dos veces se reparten las victorias: el mayor gana en SROIE y sintéticas; mirar dos veces, en CORD.
- **Falta confirmarlo.** El grande es una sola semilla. La segunda se está entrenando; sin ella no hay versión nueva.
- Los milisegundos son de una sola pasada en un núcleo. Las filas del pequeño promedian el acierto de dos semillas.

**En marcha: difusión entre dos miradas** (`twolook.py`). El 52 % de las líneas de CORD tienen zonas dudosas donde las dos lecturas no coinciden. Se tapan solo esas zonas y un refinador, que ve los rasgos de ambas miradas, corrige la lectura más segura. El control es la misma red con todo tapado, es decir, sin difusión. Dos semillas por bando.

- **Primer tropiezo:** cuando el refinador escribía la zona desde cero, perdía unos 10 puntos en una prueba corta. Partiendo de lo que ya dice el lector, la prueba corta empieza a la altura de many-ocr-05. En esa prueba, difusión y control empatan.

## 23-12-2026 · many-ocr-05: mirar dos veces

**Cambio:** los mismos pesos de many-ocr-04, sin entrenar nada. Si la primera lectura no es segura, el lector vuelve a mirar la línea un 25 % más ancha y con el contraste estirado, y se queda con la lectura más segura (`relook.py`).

| Examen, un núcleo | many-ocr-04 | many-ocr-05 | Mejora |
|---|---|---|---|
| CORD, nunca entrenado | 62,5 % | **67,5 %** | +5,0 ± 0,8 |
| SROIE | 80,4 % | **81,4 %** | +1,0 ± 0,4 |
| Sintéticas | 82,4 % | **83,2 %** | +0,9 |
| ms por línea, recibos | 1,23 | 2,16 | |

- **No es suerte de una semilla.** En validación, la media de dos entrenamientos sube 4,3 ± 0,7 puntos en CORD, 1,2 ± 0,4 en SROIE y 1,5 ± 0,2 en sintéticas.
- En el examen de CORD arregla 88 líneas y rompe 23; en SROIE, 76 y 46. La segunda mirada se usa en la mitad de las líneas de recibo.
- En CORD queda a la altura de PP-OCRv6 small (66,4 %, dentro del margen de error) y en SROIE a la de PP-OCRv5 latin (81,7 %), que tardan más de 22 ms. **OCRia-nano-1.5 sigue 18 puntos por delante en CORD** (85,8 %) y tarda 3,4 ms.
- **Lo que empeora:** en SROIE hay más líneas perfectas, pero el error por carácter sube de 8,7 % a 9,2 %. Cuando se equivoca, se equivoca más.
- La misma relectura podría ayudar a otros sistemas; a los rivales no se la hemos aplicado.
- **No es difusión.** El tamaño y el umbral se eligieron en validación entre unas 50 combinaciones. Mirar más estrecho empeora, y una tercera o cuarta mirada apenas añade.

**Símbolos compuestos: no mejoran.** Leer «,000», «00» o «ll» como una sola clase, con dos semillas por bando y comparando línea a línea en validación: sintéticas −1,3 ± 0,2 puntos (pierde), CORD +1,0 ± 0,9 y SROIE +0,3 ± 0,5 (ruido). El problema ya estaba resuelto: tras añadir líneas de recibo, los ceros perdidos son el único fallo en solo el 0,3 % de las líneas de CORD.

**Qué falla ahora en CORD** (validación, many-ocr-04): el 23 % de las líneas sale con varios errores, el 8 % falla solo en la puntuación, a menudo coma por punto, y el 6 % en una sola letra («Eree» por «Free», «12.000» por «72.000»).

**En marcha: tipografías inventadas** (`morph.py`). Cada línea se imprime con una letra que no existe, a medio camino entre dos fuentes reales y con otro grosor. Mismos textos, tamaños y desgaste que las líneas de recibo actuales, para que la única diferencia sea la forma de las letras. Dos semillas contra las dos de many-ocr-04. También se entrena un lector más grande, para saber si gastar ahí los milisegundos rinde más que mirar dos veces.

## 23-12-2026 · many-ocr-04 (solo lector)

**Cambio:** el mismo lector de 0,72 M, entrenado además con 90.000 líneas sintéticas de recibo. 6 pasadas en 631 s.

| Examen, un núcleo | many-ocr-03 | many-ocr-04 |
|---|---|---|
| CORD, nunca entrenado | 49,6 % | **62,5 %** |
| SROIE | 80,6 % | 80,4 % |
| Sintéticas | 82,6 % | 82,4 % |
| ms por línea, recibos | 1,23 | 1,23 |

- En CORD adelanta a Tesseract (52,3 %) y queda dos puntos por encima de PP-OCRv6 tiny (60,5 %, dentro del margen de error). Siguen delante PP-OCRv5 latin, PP-OCRv6 small y, con mucha ventaja, OCRia-nano-1.5 (85,8 %).
- Los formatos de importe se escribieron mirando fallos de la validación de CORD, no del examen.
- **La difusión como maestra no funciona, al menos así.** En validación de CORD: 59,2 % con difusión, 58,9 % con la misma cabeza sin difusión y 60,5 % sin cabeza. Todo dentro del ruido (±1,4), y entrenar cuesta un 17 % más de tiempo.
- **Dejar la cabeza al leer tampoco la salva:** repasando el 34 % de las líneas, la difusión da 56,5 % y su control sin difusión, 57,5 %.
- **El ruido de foto sobraba.** Sin él, CORD queda igual (59,8 % frente a 60,5 %, dentro del ruido) y las sintéticas suben de 85,1 % a 86,3 %. La mejora viene de las líneas, no del ruido; many-ocr-04 no lo usa.
- Es una sola semilla por modelo.

**Símbolos compuestos** (`symbols.py`, `train3.py --sym`; resultado, en la entrada de many-ocr-05). El lector necesita un hueco vacío entre dos letras iguales, y por eso se come ceros en «000». Con «,000», «00» o «ll» como una sola clase, las líneas de recibo con dos símbolos iguales seguidos pasan del 60 % al 3 %.

## 23-12-2026 · Líneas sintéticas de recibo (validación de many-ocr-04)

**Por qué:** en los recibos de validación de CORD, el lector de many-ocr-03 se comía 280 ceros y cambiaba 134 comas por puntos. Sus líneas sintéticas casi no tenían importes con miles.

**Cambio:** 90.000 líneas nuevas (`receipts.py`) con miles, columnas separadas, texto espaciado e impresión gastada, y un ruido de foto más fuerte (`train3.py --rcpt --photo`). Mismo modelo de 0,72 M; 6 pasadas en 634 s.

| Validación | many-ocr-03 | Con líneas de recibo |
|---|---|---|
| Sintéticas | 86,9 % | 85,1 % |
| SROIE | 85,1 % | 84,0 % |
| CORD, nunca entrenado | 46,4 % | **60,5 %** |

- Los ceros borrados en CORD bajan de 280 a 57, y las comas cambiadas por puntos, de 134 a 73.
- A cambio pierde algo en líneas sintéticas (1,8 puntos) y quizá en SROIE (1,1, cerca del ruido).
- Los formatos se escribieron a mano mirando los fallos de la validación de CORD, así que esa cifra puede ser optimista. El examen de CORD no se ha tocado.
- Es una sola semilla, y todavía no separa el efecto de las líneas del efecto del ruido de foto: esa prueba está en la cola.
- **Estirar el contraste al leer** sube many-ocr-03 en CORD (de 46,4 % a 48,9 %), pero baja el modelo nuevo (de 60,5 % a 58,0 %). Descartado.

**La difusión como maestra** (resultado, arriba)**.** Hasta ahora la difusión se pagaba en cada línea leída. En `train3.py --aux diffusion` solo existe durante el entrenamiento: tiene que reconstruir etiquetas tapadas a partir de lo que ve el lector, y luego se tira. Leer costaría lo mismo que ahora. El control es la misma cabeza sin difusión (`--aux plain`).

## 23-12-2026 · many-ocr-03 (solo lector)

**Cambio:** 23.239 líneas de recibos reales (SROIE, parte de entrenamiento) junto a las sintéticas. Mismo modelo de 0,72 M; 8 pasadas en 598 s, frente a las 4 del día 1.

| Validación | many-ocr S del día 1 | many-ocr-03 |
|---|---|---|
| Sintéticas | 87,7 % | 86,9 % |
| SROIE | 57,4 % | 85,1 % |
| CORD, nunca entrenado | 39,6 % | 46,4 % |

- En el examen de SROIE empata con OCRia-nano-1.5 (80,6 % y 80,5 %) y tarda 1,2 ms en vez de 3,4 ms.
- En CORD pierde por 36 puntos. Fallos típicos: la coma de miles, el texto muy espaciado y las fotos con poco contraste.
- SROIE trae las etiquetas en mayúsculas aunque el recibo no lo esté. Un lector entrenado solo con líneas sintéticas (entrenador antiguo, 9 pasadas) decide qué etiquetas corregir: conserva 18.874, corrige 4.365 y descarta 4.571; otras 2.787 eran demasiado largas.

## 23-12-2026 · Entrenador nuevo (`train2.py`)

Mismo modelo, mismos datos y mismas 4 pasadas. Una sola semilla.

| | Tiempo | Sintéticas | SROIE | CORD |
|---|---|---|---|---|
| Entrenador antiguo | 542 s | 87,7 % | 57,4 % | 39,6 % |
| Nuevo | 402 s | 86,7 % | 60,2 % | 40,4 % |
| Nuevo, saltando la mitad de las líneas fáciles | 310 s | 84,5 % | 59,3 % | 39,5 % |

- **Funciona:** agrupar las líneas por anchura, para no calcular relleno, y el optimizador fusionado (de 16 a 2 ms por paso).
- **No funciona:** el orden de memoria `channels_last` no terminó ni 23 pasos en más de medio minuto.
- **El fallo del primer intento:** iba más lento que el antiguo (1.001 líneas por segundo). El ajuste automático de las convoluciones se repetía con cada anchura y tamaño de lote nuevos. Sin él, el paso tarda lo mismo.
- Saltar líneas fáciles ahorra tiempo, pero a igual número de pasadas pierde acierto.

## 22-12-2026 · Primera prueba con documentos reales

many-ocr-02 ganaba a Tesseract en líneas sintéticas (83,7 % frente a 73,0 %). Con recibos reales pierde: 51,0 % frente a 63,6 % en SROIE y 38,9 % frente a 52,3 % en CORD. La ventaja venía de examinarnos con el mismo tipo de líneas con el que entrenamos.

## 22-12-2026 · many-ocr-02

Puerta de duda que ignora los bordes entre letras, y reparación solo de la zona dudosa. La difusión queda dentro del ruido frente al lector solo; el mismo añadido sin difusión acierta algo más (84,6 %).

## 22-12-2026 · many-ocr-01

Lector CTC con refinador de difusión. En 1.000 líneas de validación arregla 13 y rompe 12.
