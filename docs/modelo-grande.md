# many-ocr frente a un modelo de visión y lenguaje

31 de diciembre de 2026. Comparamos many-ocr-18 y PP-OCRv6 small con [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6), un modelo abierto (Apache 2.0) de unos mil millones de parámetros. Los tres leen los mismos recibos de validación. El criterio se escribió antes de que el modelo leyera nada.

**En una frase:** en la media de tres juegos de recibos el modelo grande queda 3,25 ± 1,09 puntos por detrás de many-ocr-18. Buena parte de esa distancia son páginas en las que repite texto sin parar.

**Medido con many-ocr-18.** Desde el 1-1-2027 el paquete lleva many-ocr-19, que cambia sobre todo los importes con coma ([registro](REGISTRO.md)). Estas pruebas no se han repetido con ella.

## Palabras acertadas

| F1 de palabras exactas | many-ocr-18 | PP-OCRv6 small | Modelo grande | Grande menos many-ocr-18 |
|---|---|---|---|---|
| SROIE, 60 páginas | **94,1** | 89,2 | 91,4 | −2,73 ± 0,58 |
| CORD, 100 páginas | **88,4** | 87,2 | 85,2 | −3,21 ± 2,02 |
| Fotos de campo, 193 | 89,6 | **90,1** | 85,8 | −3,83 ± 2,50 |
| **Media de los tres** | | | | **−3,25 ± 1,09** |
| CORD, 800 páginas (segunda mirada) | **87,4** | 86,8 | 59,2 | −28,18 ± 6,53 |

**La última fila engaña si se lee sola.** En 20 de esas 800 páginas el modelo grande entra en bucle y escribe hasta el límite. Pasa sobre todo donde CORD trae la cabecera borrada para proteger datos.

Dos cuentas hechas después de ver el resultado, que no deciden nada:

| Grande menos many-ocr-18 | Tal cual | Cortando lo que se repite diez veces | Sin esas páginas |
|---|---|---|---|
| Media de los tres | −3,25 ± 1,09 | −2,37 ± 0,71 | −1,96 ± 0,64 |
| CORD, 800 | −28,18 ± 6,53 | −0,56 ± 0,49 | +0,03 ± 0,47 |

En la página mediana de CORD 800 el modelo grande lee algo mejor: 92,8 frente a 91,8.

## Importes: aquí perdemos

| F1 de importes | many-ocr-18 | PP-OCRv6 small | Modelo grande | Grande, con el corte |
|---|---|---|---|---|
| SROIE | **99,15** | 97,66 | 98,92 | 98,92 |
| CORD, 800 | 84,08 | **86,73** | 82,43 | 85,99 |
| Fotos de campo | 95,60 | **95,87** | 78,03 | 95,01 |

En CORD, PP-OCRv6 small nos gana por 2,65 ± 0,74. CORD escribe los importes sin decimales, así que ahí se cuentan las cifras de tres o más.

## Texto que no está en el recibo

En todos los juegos es menos del 1,4 % de las palabras largas, y entre many-ocr y el modelo grande no hay una diferencia clara. En páginas con una letra cambiada en cada palabra, el modelo grande escribió la palabra correcta en vez de la impresa en el 1,33 % de los casos; PP-OCRv6 small en el 0,04 % y many-ocr en ninguno.

## Segundos por página

| Mediana | SROIE | CORD | Fotos de campo |
|---|---|---|---|
| many-ocr-18, 1 núcleo | 0,16 | 0,10 | 0,12 |
| PP-OCRv6 small, 1 núcleo | 2,99 | 1,64 | 1,63 |
| Modelo grande, tarjeta gráfica, el modo de los aciertos | 12,06 | 4,45 | 8,30 |
| Modelo grande, tarjeta gráfica, modo corto | 5,53 | 1,77 | 3,37 |
| Modelo grande, 1 núcleo, modo corto, 3 páginas por juego | 91 | 33 | 62 |

El núcleo es de un i7-12700 y la tarjeta, una RTX 2060: solo se comparan filas de la misma máquina.

## Límites

- **Es un solo modelo, y pequeño entre los de su tipo.** No dice nada de los modelos grandes de pago.
- **Va sin su detector de zonas.** Sus autores recomiendan el producto completo, que primero corta la página; con él podría atascarse menos.
- **Tiene dos modos y mostramos el que mejor le sentaba.** Con el otro queda en −8,87 ± 4,49.
- **El terreno nos favorece un poco.** many-ocr estudió otras páginas de SROIE y se eligió con estos juegos. El modelo grande también pudo ver SROIE o CORD: sus autores no lo detallan todo.
- **Las etiquetas de CORD no incluyen todo lo impreso:** leer de más ahí cuenta como error.
- **Encendimos la memoria de trabajo del modelo**, que venía apagada en su archivo. En 12 fotos el texto coincide en el 99,97 %. No hemos comprobado si sin ella se atasca en las mismas páginas.

Los números están en [results/vlm.csv](../results/vlm.csv). El programa es `vlm.py` y las miradas posteriores, `vlm_look.py`, `vlm_look2.py`, `vlm_eye.py` y `vlm_sheets.py`.
