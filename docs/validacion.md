# Validación con las pruebas de PP-OCRv6

30 de diciembre de 2026. El [informe de PP-OCRv6](https://arxiv.org/html/2606.13108) mide cuatro cosas: encontrar el texto, aguantar cambios de tamaño, leer y no inventar. Sus fotos son privadas, así que repetimos **sus pruebas con nuestros recibos**. Estas cifras no se pueden poner al lado de las de su informe: solo valen las comparaciones de esta página, hechas con las mismas fotos para todos.

**En una frase:** many-ocr-18 lee mejor los recibos escaneados y no inventa palabras, pero en fotos variadas PP-OCRv6 small encuentra mejor los renglones y los lee mejor.

**Medido con many-ocr-18.** Desde el 1-1-2027 el paquete lleva many-ocr-19, que cambia sobre todo los importes con coma ([registro](REGISTRO.md)). Estas pruebas no se han repetido con ella.

| Prueba | many-ocr-18 | PP-OCRv6 small | Diferencia |
|---|---|---|---|
| Encontrar el texto, 423 fotos variadas (Hmean) | 72,0 | **74,1** | −2,1 ± 0,9 |
| Lo mismo a siete tamaños, media de 141 fotos | 64,4 | **70,6** | en todos los tamaños por detrás |
| Leer trozos ya recortados, 423 fotos variadas | 80,5 | **84,6** | −4,1 ± 0,4 |
| Leer líneas escaneadas (examen de SROIE) | **94,6** | 91,8 | +2,7 ± 0,5 |
| Leer líneas de fotos (examen de CORD) | 85,5 | 86,6 | −1,2 ± 0,9, no concluye |
| Palabras cambiadas por la palabra «lógica» | 0,00 % | 0,04 % | ninguno inventa |

## Cambiar el tamaño de la foto

Hmean del detector con cada foto reducida o ampliada:

| Tamaño | 0,35× | 0,50× | 0,71× | 1× | 1,41× | 2× | 2,83× | Media | Variación |
|---|---|---|---|---|---|---|---|---|---|
| many-ocr-18 | 44,0 | 61,3 | 67,7 | 70,5 | 70,2 | 68,8 | 68,2 | 64,4 | 14,8 % |
| PP-OCRv6 small | 57,4 | 70,1 | 72,0 | 73,1 | 73,6 | 73,6 | 74,6 | 70,6 | 8,5 % |
| PP-OCRv6 tiny | 53,7 | 68,5 | 72,4 | 73,3 | 73,4 | 73,7 | 74,8 | 70,0 | 10,7 % |

Es nuestro punto más débil: a 0,35× perdemos 13,4 ± 1,6 puntos contra small. Hasta PP-OCRv6 tiny encuentra mejor el texto. El 31-12 vimos que ampliar más la foto lo arregla, pero sin leer más texto: el límite ahí es el lector ([registro](REGISTRO.md)).

## Leer líneas

Acierto exacto sin contar espacios, como en su código. En SROIE tampoco cuentan las mayúsculas.

| Lector | SROIE | CORD |
|---|---|---|
| many-ocr-18 | **94,6** | 85,5 |
| PP-OCRv6 small | 91,8 | 86,6 |
| PP-OCRv5 latin mobile | 89,7 | 76,4 |
| OCRia-nano-1.5 | 88,4 | **87,4** |
| PP-OCRv6 tiny | 83,7 | 77,2 |
| Tesseract 5 | 70,6 | 53,9 |

## Inventar

Su informe no explica cómo se hizo esta prueba. La nuestra: 40 páginas de 20 líneas, con letras que no usamos al entrenar, dibujadas tres veces.

| Líneas exactas | Palabras reales | Una letra cambiada en cada palabra | Letras barajadas |
|---|---|---|---|
| many-ocr-18 | 100,0 | 98,5 | 98,8 |
| PP-OCRv6 small | 100,0 | 99,8 | 99,1 |
| PP-OCRv6 tiny | 96,8 | 95,8 | 94,3 |

Son páginas limpias y fáciles: dicen que no corrige lo que ve, no que lea bien una foto mala.

## ¿Y los modelos de lenguaje grandes?

En el informe de PP-OCRv6, el modelo small (5,2 M de parámetros en el lector) acierta el 81,3 % de las líneas; Qwen3-VL-235B, el 74,9 %, Gemini 3.1 Pro, el 71,4 % y GPT-5.5, el 64,2 %. En inglés manuscrito es al revés: Qwen, 73,2 % y small, 61,1 %. Es su propia prueba y sus fotos no son públicas.

**many-ocr no se ha comparado con ninguno de esos.** Que small les gane allí no demuestra que nosotros les ganemos en recibos. Con un modelo abierto mucho más pequeño, PaddleOCR-VL-1.6, sí: está en [modelo-grande.md](modelo-grande.md).

## Límites

- WildReceipt ha servido para elegir nuestro lector, así que esa prueba nos favorece un poco. Sus fotos no indican licencia: solo medimos con ellas.
- Sus etiquetas parten un renglón en varios trozos, y eso baja el Hmean de todos.
- Las líneas de SROIE y CORD son las lecturas guardadas de cada examen; no se ha vuelto a abrir ninguno. many-ocr aprendió con otros recibos de SROIE.
- Sin medir: chino, japonés, manuscrito, texto vertical o artístico. PP-OCRv6 medium se quedó a medias por lento.
- Los tiempos no se han repetido, porque había un entrenamiento en marcha.

Repetirlo: `python tools/run.py ppbench run 0 1` y `python tools/run.py ppbench show`. Los números están en [results/ppbench.csv](../results/ppbench.csv).
