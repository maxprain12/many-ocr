# Pruebas de campo del paquete many-ocr 0.2.0

24 de diciembre de 2026. Qué pasa cuando many-ocr sale del laboratorio: instalado en limpio, con fotos que no sirvieron para entrenar y con fotos estropeadas a propósito.

**Aviso del 30-12-2026:** este informe es de la versión 0.2.0, con la 12 en el modo rápido. La 0.3.0 lleva many-ocr-18, que en las 193 fotos del punto 1 consigue 89,6 en palabras y 95,6 en importes (la 12: 87,3 y 95,1) y tarda lo mismo. El resto de las tablas no se ha repetido con ella. La 0.4.0 lleva many-ocr-19, que mejora los importes con coma. Detalle en el [registro](REGISTRO.md).

**En una frase:** se instala y funciona sin nube ni GPU, es unas 7 veces más rápido que PP-OCRv6 small, pero en fotos nuevas PP-OCRv6 small lee mejor (−1,6 ± 0,4 puntos de F1 para nosotros).

## 1. Examen nuevo: 193 fotos reales

Tickets de restaurante de EE. UU. fotografiados a mano, con todo su texto ([Auad et al., SIBGRAPI 2024](https://zenodo.org/records/13688441), CC BY 4.0). Ninguna versión se entrenó con estas fotos. La 12 no las había visto; la 16 sí las tuvo como control al elegirla: no podía empeorar en ellas.

![Palabras](pruebas-fotos.svg)
![Importes](pruebas-importes.svg)

| Lector | Palabras | Importes | Tiempo por foto |
|---|---|---|---|
| many-ocr-16 | 88,4 | 95,4 | 0,21 s |
| many-ocr-12 | 87,3 | 95,1 | 0,13 s |
| PP-OCRv6 small | 90,1 | 95,9 | 1,58 s |
| PP-OCRv6 tiny | 84,6 | 95,3 | 0,27 s |
| Tesseract 5 | 66,2 | 62,8 | 0,10 s |

- Contra PP-OCRv6 small, many-ocr-16: palabras −1,6 ± 0,4, importes −0,5 ± 0,4.
- **Corrección:** en el examen de CORD many-ocr-11 empataba con PP-OCRv6 small. Estas fotos dicen que ese empate no se generaliza.
- F1 de palabras exactas, sin contar el orden. Mayúsculas y signos cuentan. Importes: palabras con dos decimales (1652 en total). Tiempo: mediana de 33 fotos, un núcleo de un i7-12700, equipo libre.
- PP-OCRv6 va con los ajustes de fábrica de RapidOCR y sin clasificador de giro, salvo en las fotos giradas. No le hemos aplicado los 8 bits que usa many-ocr.

## 2. Tickets en español

**200 tickets generados** (`es_tickets.py`): tildes, ñ, €, IVA y comas, con tipografías libres que ningún lector nuestro ha visto y una cámara simulada.

![Español](pruebas-espanol.svg)

| Lector | Palabras | Importes |
|---|---|---|
| many-ocr-16 | 98,6 | 98,9 |
| many-ocr-12 | 98,4 | 98,2 |
| PP-OCRv6 small | 96,5 | 99,5 |
| PP-OCRv6 tiny | 91,7 | 95,1 |
| Tesseract 5 | 79,6 | 80,9 |

many-ocr-16 menos PP-OCRv6 small: palabras +2,2 ± 0,2, importes −0,6 ± 0,3. Son más limpios que un ticket real: sirven para comprobar el idioma, no para prometer un acierto. PP-OCRv6 va con su modelo general, no con uno del español.

**Un ticket español real** ([foto de Stéphane M. Grueso](https://commons.wikimedia.org/wiki/File:-sablazosmadrid_%27Caf%C3%A9_%26_Te%27--_%22en_fin_de_semana_cobramos_el_desayuno_por_separado%22_-haztefan_pero_no_vayas_(6225790880).jpg), CC BY-SA 2.0), el único reciente con licencia libre que encontramos en Wikimedia Commons:

| Lector | Palabras (de 60) | Importes (de 11) |
|---|---|---|
| many-ocr-16 | 42 | 2 |
| many-ocr-16, con --decimal , | 46 | 6 |
| many-ocr-12 | 41 | 2 |
| many-ocr-12, con --decimal , | 46 | 7 |
| PP-OCRv6 small | 55 | 11 |
| PP-OCRv6 tiny | 54 | 11 |
| Tesseract 5 | 21 | 1 |

Es un caso solo, pero falla donde más duele: la letra térmica estrecha convierte la M en V y la coma fina en punto o en nada. **Hoy no recomendamos many-ocr para contabilizar tickets españoles sin revisión.**

## 3. Fotos estropeadas

64 recibos del mismo conjunto, reservados hasta terminar los arreglos, con 14 estropicios. Para elegir la 16 miramos cuatro de estos daños en estos mismos recibos: movida, desenfocada, mitad y un tercio de píxeles. Su examen con recibos nuevos está en el registro. F1 de palabras:

![Fotos estropeadas](pruebas-malas.svg)

| Foto | many-ocr-16 | many-ocr-12 | PP-OCRv6 small | PP-OCRv6 tiny | Tesseract 5 | 16 menos small |
|---|---|---|---|---|---|---|
| Tal cual | 88,6 | 87,0 | 91,6 | 85,7 | 68,8 | −3,0 ± 0,7 |
| Ladeada 5° | 88,4 | 86,9 | 91,3 | 84,9 | 53,5 | −2,9 ± 0,6 |
| Ladeada 10° | 87,9 | 86,3 | 91,0 | 84,7 | 13,5 | −3,1 ± 0,6 |
| Ladeada 20° | 83,1 | 82,3 | 91,0 | 84,5 | 0,8 | −7,9 ± 1,2 |
| Tumbada 90° | 88,6 | 87,0 | 83,6 | 76,2 | 2,1 | +4,9 ± 1,3 |
| Boca abajo | 88,6 | 87,0 | 85,3 | 78,0 | 2,3 | +3,3 ± 1,2 |
| Tumbada 270° | 88,6 | 87,0 | 88,8 | 79,2 | 67,5 | −0,2 ± 0,7 |
| Mitad de píxeles | 78,1 | 77,5 | 83,3 | 73,9 | 43,3 | −5,2 ± 1,1 |
| Un tercio de píxeles | 58,5 | 57,2 | 69,5 | 56,3 | 9,5 | −11,1 ± 1,6 |
| Desenfocada | 80,7 | 79,4 | 89,0 | 80,3 | 40,6 | −8,3 ± 1,2 |
| Movida | 61,4 | 58,3 | 74,5 | 51,7 | 21,9 | −13,0 ± 1,6 |
| Muy oscura | 81,1 | 79,5 | 85,7 | 73,5 | 56,6 | −4,6 ± 0,9 |
| Muy comprimida | 81,6 | 79,9 | 80,9 | 72,0 | 59,5 | +0,7 ± 0,9 |
| Con sombra | 85,5 | 81,8 | 90,4 | 83,8 | 32,0 | −4,9 ± 0,7 |

## 4. Lo que se rompió y se arregló

| Fallo | Antes | Después | Cómo |
|---|---|---|---|
| Imagen de 16 bits por píxel | En blanco | Se lee | Se reescalan los grises antes de leer |
| Importes de los 200 tickets españoles generados (F1, many-ocr-11) | 98,6 | 98,8 | Los céntimos siguen el signo mayoritario del recibo |
| Los mismos, con --decimal , | 98,6 | 99,6 | La persona dice qué signo usa el ticket |
| Foto tumbada 90°, F1 | 4,7 | 88,5 | Si la foto no se lee bien, prueba los cuatro giros |
| Foto muy oscura, F1 | 69,3 | 81,4 | Aclara solo las fotos sin ninguna zona clara |

Los dos F1 son de many-ocr-11 en las 64 fotos reservadas. En fotos normales estos cambios no mueven el acierto. Detalle en [results/field_fix.csv](../results/field_fix.csv).

## 5. Pruebas del paquete

- La versión 0.1.0, instalada desde GitHub en un entorno limpio de Python 3.14 en Windows 11: 24 segundos y 284 MB con sus dependencias. No lo hemos probado en Linux ni en Mac.
- Lee exactamente lo mismo que el código de investigación en 160 de 160 recibos de validación, en los dos modos (`tests/test_same.py`).
- Pasan las 9 pruebas de uso (`tests/test_package.py`): formatos de imagen, giros, marca de orientación del móvil, 16 bits, páginas vacías o con ruido, 4.960 × 3.360 píxeles, comas, carpetas con tildes y un archivo roto entre otros buenos.

## 6. Ideas probadas en esta ronda

- **PP-OCRv6 small corrige las etiquetas de nuestro jurado** (`outside.py`): +0,08 ± 0,07 en 800 recibos de CORD. No llega al margen que fijamos y se cierra.
- **Elegir en cada recibo el ancho al que se leen las letras** (`adapt.py`), sin entrenar: −2,2 ± 0,3 en CORD y −0,2 ± 0,4 en la mitad reservada de las fotos nuevas. La certeza del lector no sabe elegir el ancho. Se cierra.
- **Lectores que estudian fotos movidas, borrosas y con pocos píxeles** (`shake.py`): +6,8 ± 0,9 puntos en fotos movidas y +2,1 ± 0,3 en el conjunto de fotos estropeadas. A cambio pierden 0,5 ± 0,2 en CORD y 0,4 ± 0,2 en SROIE, más de lo que admitía el margen escrito antes de mirar. No entran solos en el paquete.
- **Consultar a esos lectores solo cuando los dos primeros no se ponen de acuerdo** (`blend.py`, `exam16.py`): es many-ocr-16. En los recibos del examen, estropeados a propósito, gana a la 11 por 0,46 ± 0,07 (en las movidas, 1,8 ± 0,3) y tarda lo mismo. En los limpios no gana: −0,04 ± 0,06 en SROIE y −0,30 ± 0,24 en CORD, al borde del margen de −0,3.
- **Mezclar los pesos viejos con un 75 % de los nuevos** (`blend.py`): con semillas nuevas no se confirma. En el modo rápido, +0,8 ± 0,6 en fotos estropeadas. Se cierra.
- **Una impresora térmica simulada punto a punto** (`printer.py`): −0,21 ± 0,14 en CORD contra los mismos textos con letra normal, y −0,32 ± 0,07 en los tickets españoles generados. No entra.
- **Un lector que se ajusta a cada recibo antes de leerlo** (`norm_page.py`), sin entrenar: +2,9 ± 0,8 en fotos movidas, pero −0,7 ± 0,2 en las fotos nuevas tal cual. No entra.
- **Deshacer el movimiento o el desenfoque de la foto antes de leerla** (`move2.py`, `move3.py`, `realshake.py`): en fotos estropeadas por nosotros suma 9,1 ± 1,0 y 2,7 ± 0,5 puntos. En fotos reales, +1,6 ± 0,6 en las 43 desenfocadas y +0,9 ± 1,0, dentro del ruido, en las 48 movidas. Cuesta 86 ms más por página. No entra todavía.
- **Difusión que vuelve a dibujar la letra pequeña antes de leerla** (`lens.py`): −4,4 ± 0,5 puntos contra la misma red sin difusión en recibos reducidos y −5,2 ± 0,4 en fotos reales pequeñas. Se cierra.
- **Estudiar las líneas que el propio lector falla** (`hard.py`): +0,1 ± 0,1 en WildReceipt contra el mismo número de líneas al azar. No entra.

## Repetirlo

```
pip install "git+https://github.com/maxprain12/many-ocr"
python tests/test_package.py
python tools/run.py test_same                      # con los datos: el paquete lee igual que el código de investigación
python tools/run.py es_tickets                           # genera los 200 tickets españoles
python tools/run.py field ours srd && python tools/run.py field rivals srd && python tools/run.py field show srd
```

Los números completos están en [results/field_srd.csv](../results/field_srd.csv), [field_es.csv](../results/field_es.csv), [field_wear.csv](../results/field_wear.csv) y [field_wear2.csv](../results/field_wear2.csv).
