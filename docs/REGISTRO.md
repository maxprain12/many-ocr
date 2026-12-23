# Registro de mejoras

Cada entrada dice qué cambió, qué midió y qué falló. Lo más reciente, arriba.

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

**En marcha: símbolos compuestos** (`symbols.py`, `train3.py --sym`). El lector necesita un hueco vacío entre dos letras iguales, y por eso se come ceros en «000». Ahora «,000», «00» o «ll» son una sola clase: las líneas de recibo con dos símbolos iguales seguidos pasan del 60 % al 3 %. Se entrena con dos semillas, contra many-ocr-04 con otras dos.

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
