# research

El código con el que se hizo many-ocr. Se lanza desde la raíz con `python tools/run.py NOMBRE`; las recetas están en [docs/reproducir.md](../docs/reproducir.md).

| Carpeta | Qué hay |
|---|---|
| [datasets/](datasets) | descarga de recibos con licencia abierta y líneas, tickets y daños dibujados |
| [readers/](readers) | la red (`model.py`), los entrenadores, el paso a 8 bits y las recetas de cada lector |
| [correction/](correction) | qué hacer cuando el lector duda: segunda mirada, voto, corrector y difusión |
| [pages/](pages) | detector de renglones, páginas enteras, jurado de lectores y arreglo de fotos movidas |
| [studies/](studies) | análisis de fallos: miran lecturas guardadas y no cambian ningún modelo |
| [queues/](queues) | preparación de tandas de experimentos ya cerradas |
