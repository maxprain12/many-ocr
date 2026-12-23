# many-ocr

OCR de líneas diseñado para **un solo núcleo de CPU**: un lector pequeño lee la línea de una pasada y un modelo de difusión vuelve a mirar solo donde duda. Buscamos la mejor relación entre acierto, velocidad y coste de entrenamiento, y publicamos también lo que no funciona.

*English: a one-CPU-core text-line OCR experiment (tiny CTC reader + masked-diffusion re-look on doubtful spots). Everything is measured on the same lines, including the negative results.*

![Acierto frente a latencia](docs/pareto.svg)

## Dónde estamos (23-12-2026)

Líneas leídas sin ningún error, un núcleo de un i7-12700, línea a línea:

| Sistema | SROIE (recibos escaneados) | CORD (fotos de recibos) | Sintéticas | ms por línea, recibos |
|---|---|---|---|---|
| **many-ocr-05, dos miradas** (0,72 M) | 81,4 % | 67,5 % | 83,2 % | 2,2 |
| many-ocr-04, solo lector (0,72 M) | 80,4 % | 62,5 % | 82,4 % | **1,2** |
| many-ocr-03, solo lector | 80,6 % | 49,6 % | 82,6 % | 1,2 |
| many-ocr-02 (lector + difusión) | 51,0 % | 38,9 % | 83,7 % | 1,8 |
| OCRia-nano-1.5, lector latino | 80,5 % | **85,8 %** | 87,0 % | 3,4 |
| Tesseract 5 (spa+eng) | 63,6 % | 52,3 % | 73,0 % | 3,2 |
| PP-OCRv6 tiny | 71,5 % | 60,5 % | 69,7 % | 5,1 |
| PP-OCRv5 latin mobile | **81,7 %** | 64,6 % | 86,0 % | 22,9 |
| PP-OCRv6 small | 81,1 % | 66,4 % | **87,4 %** | 24,3 |

**Cómo leerlo sin engañarse**

- many-ocr-03, 04 y 05 entrenaron con recibos de SROIE (los de entrenamiento, no los del examen) y con líneas sintéticas del mismo tipo que las de prueba. De los demás no sabemos con qué datos entrenaron.
- CORD es la prueba de generalización: many-ocr nunca entrena con él, y ahí OCRia-nano-1.5 nos gana con claridad. La mejora de la versión 04 viene de líneas sintéticas de recibo cuyos formatos se escribieron mirando fallos de su validación.
- La difusión todavía no aporta una mejora medible frente a su control sin difusión. Tampoco como «maestra», usada solo al entrenar. Las versiones 03, 04 y 05 no la incluyen.
- La versión 05 son los pesos de la 04, que lee otra vez, más ancha, la línea en la que duda. La mejora se repite con dos entrenamientos en validación. A los rivales no les hemos aplicado el mismo truco.
- Cada cifra de la tabla es de un único entrenamiento. Diferencias de un punto pueden ser ruido.
- Solo se mide leer líneas ya recortadas, no encontrarlas en la página.

**En marcha:** difusión entre dos miradas, que tapa solo donde las dos lecturas no coinciden, contra su control sin difusión. Y la segunda semilla de un lector más grande: en validación, usarlo solo cuando el pequeño duda sube CORD de 64,1 % a 66,2 % y cuesta 3,1 ms en vez de 2,1.

El detalle de cada paso está en [docs/REGISTRO.md](docs/REGISTRO.md) y lo que viene en [docs/ROADMAP.md](docs/ROADMAP.md). Los números completos, en [results/lines.csv](results/lines.csv).

## Coste de entrenamiento

Todo se entrena en una RTX 2060 de 6 GB. many-ocr-04 necesitó 631 segundos y many-ocr-03, 598. many-ocr-05 no añade entrenamiento.

## Reproducirlo

Probado en Windows 11 con Python 3.14. Las fuentes de las líneas sintéticas salen de `C:/Windows/Fonts`, y la fijación a un núcleo usa la API de Windows.

```
pip install torch numpy pillow onnx onnxruntime onnxscript rapidfuzz pyarrow
python data.py                                        # líneas sintéticas
get_real.cmd                                          # descarga SROIE y CORD
python real.py                                        # recorta las líneas reales
python train2.py base --epochs 4                      # lector inicial
python real32.py base                                 # corrige las mayúsculas de SROIE (*)
python train2.py v3_real --epochs 8 --prune 0.5 --real 3
mkdir onnx
python receipts.py 90000                              # líneas sintéticas de recibo
python train3.py v4_nophoto --rcpt                    # many-ocr-04
python bench_real.py test v3_real v4_nophoto          # acierto y latencia en un núcleo
python bench_real.py test v4_nophoto@look             # many-ocr-05: segunda mirada si duda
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
python train3.py v6_big --arch big --rcpt             # lector de 1,63 M
python cascade.py v4_nophoto,v4_nophoto_s1 v6_big     # el grande solo si el pequeño duda
python twolook.py train tl_diffusion diffusion        # difusión entre dos miradas
python twolook.py train tl_plain plain                # su control
python twolook.py eval tl_diffusion tl_plain
python reread_seq.py v4_nophoto v4_nophoto_s1         # elige la segunda mirada
python paired.py v4_nophoto v5_sym                    # comparación línea a línea
python joint_eval.py v3_real v4_base v4_diffusion v4_plain v4_nophoto v5_sym
```

(*) Nosotros usamos aquí un lector de 9 pasadas del entrenador antiguo, así que el resultado puede variar un poco.

## Datos y licencias

El código es [MIT](LICENSE). Este repositorio no redistribuye datos ni modelos de terceros:

- [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) (ICDAR 2019, Huang et al.), CC BY 4.0.
- [CORD v2](https://github.com/clovaai/cord) (Clova AI), CC BY 4.0.
- Textos de [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA, para generar líneas.
- [OCRia-nano-1.5](https://huggingface.co/llamaindex/OCRia-nano-1) tiene licencia propia, que permite evaluarlo y publicar los resultados.
