# many-ocr frente a SumoOCR tiny

31 de diciembre de 2026. [SumoOCR tiny](https://github.com/docsumo/sumoOCR-tiny) (1,04 M de parámetros, Apache 2.0) es el rival más parecido a many-ocr: pequeño y pensado para un núcleo. Lo medimos con sus ajustes de fábrica y con los mismos recibos de validación. El criterio se escribió antes de que leyera ninguna página.

**En una frase:** many-ocr-18 acierta más palabras en los cinco juegos, pero SumoOCR no es más lento, así que los dos siguen en la frontera.

**Medido con many-ocr-18.** Desde el 1-1-2027 el paquete lleva many-ocr-19, que cambia sobre todo los importes con coma ([registro](REGISTRO.md)). Estas pruebas no se han repetido con ella.

## Palabras acertadas

| Juego | many-ocr-18 | PP-OCRv6 small | SumoOCR tiny | SumoOCR menos many-ocr-18 |
|---|---|---|---|---|
| WildReceipt, 423 fotos* | 83,92 | **86,78** | 76,95 | −6,97 ± 0,67 |
| CORD, 800 fotos | **87,39** | 86,82 | 80,49 | −6,90 ± 0,51 |
| SROIE, 60 escaneos | **94,11** | 89,20 | 90,01 | −4,10 ± 0,52 |
| Fotos de campo, 193 | 89,58 | **90,05** | 86,97 | −2,62 ± 0,47 |
| Estropeados, 256 fotos de 64 recibos | 73,92 | **79,22** | 67,61 | −6,30 ± 0,97 |
| **Media de los cinco** | 85,78 | **86,41** | 80,40 | **−5,38 ± 0,29** |

F1 de palabras exactas. ± es un error típico. *Las etiquetas de WildReceipt no tienen espacios: ahí es el porcentaje de etiquetas encontradas en un renglón.

**PP-OCRv6 small va algo por delante de nosotros en acierto:** en esta media many-ocr-18 queda a −0,63 ± 0,25 puntos en palabras y a −1,17 ± 0,33 en importes. A cambio tarda unas 13 veces menos.

## Importes

| Juego | many-ocr-18 | PP-OCRv6 small | SumoOCR tiny | SumoOCR menos many-ocr-18 |
|---|---|---|---|---|
| WildReceipt* | 73,79 | **74,84** | 66,63 | −7,16 ± 1,22 |
| CORD, 800 fotos | 84,08 | **86,73** | 82,57 | −1,51 ± 1,07 |
| SROIE | **99,15** | 97,66 | 97,58 | −1,58 ± 0,84 |
| Fotos de campo | 95,60 | **95,87** | 93,65 | −1,95 ± 0,49 |
| Estropeados | 85,85 | **89,22** | 78,69 | −7,17 ± 1,57 |
| **Media de los cinco** | 87,70 | **88,86** | 83,82 | **−3,87 ± 0,49** |

En CORD y SROIE la diferencia con SumoOCR no llega a dos errores: ahí no hay ventaja clara. CORD escribe los importes sin decimales, así que se cuentan las cifras de tres o más.

## Tiempo en 1 núcleo

| 105 páginas, 3 vueltas | Mediana | Media | 9 de cada 10 bajan de |
|---|---|---|---|
| many-ocr-18 | 129 ms | 147 ms | 219 ms |
| SumoOCR tiny | **126 ms** | **114 ms** | **168 ms** |
| PP-OCRv6 small | 1.642 ms | 1.846 ms | 2.776 ms |

En la mediana many-ocr-18 y SumoOCR empatan (−3 ± 4 ms). En la media SumoOCR es más rápido (−32 ± 7 ms), sobre todo en fotos estropeadas, donde tarda la mitad. Medido por turnos en el mismo núcleo de un i7-12700, sin entrenamientos en marcha.

## Dónde falla SumoOCR

Mirado después del resultado: ayuda a entenderlo, no lo decide (`sumo_look.py`).

- **Deja palabras sin acertar.** En las 800 fotos de CORD recupera el 77,1 % de las palabras; many-ocr-18, el 88,2 %.
- **Su filtro de confianza no es la causa.** Si se quita, CORD baja de 80,5 a 78,3 y los estropeados, de 67,6 a 64,9.
- **Las fotos movidas o pequeñas le cuestan más.** Movidas: 57,4 contra 66,5. A un tercio del tamaño: 54,4 contra 64,2.
- **Sus autores ya lo avisan:** los recibos y los escaneos de poca resolución son sus páginas más flojas.

## Límites

- **El terreno nos favorece.** many-ocr-18 se eligió con estos juegos y estudió otras páginas de SROIE.
- **SumoOCR está hecho para documentos de empresa en 15 idiomas.** Aquí solo hay recibos: esto no dice quién lee mejor una factura o un formulario.
- **El tiempo es de un solo ordenador.** Sus autores dan 0,28 s por página en un Mac mini M4 con otros documentos; las dos cifras no se comparan.
- **PP-OCRv6 small va sin su clasificador de giro**, como en todas nuestras tablas.

Versión 1.0.0, commit 09471fb. Los números están en [results/sumo.csv](../results/sumo.csv); el programa es `sumo.py`.
