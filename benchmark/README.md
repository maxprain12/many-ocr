# benchmark

Cómo se mide many-ocr y cómo se mide a los demás: mismas líneas y páginas, un núcleo, de una en una. Se lanza desde la raíz con `python tools/run.py NOMBRE`.

| Programa | Qué mide |
|---|---|
| `bench`, `bench_real`, `bench_synth` | nuestros lectores en líneas sintéticas y reales |
| `engines_real`, `engine_ocria`, `page_ref`, `turk_ref` | los rivales: Tesseract, PP-OCR y OCRia |
| `page_exam`, `exam13` a `exam19`, `q8_exam`, `worn18` | el examen, una vez por versión |
| `field` y `field_*`, `tickets_es` | el paquete instalable con fotos de campo |
| `paired`, `paired_test`, `amounts` | diferencias con su error |
| `*_ms` | tiempos |

Los resultados están en [results/](../results) y explicados en [docs/resultados.md](../docs/resultados.md).
