# Datos y licencias

El código y los pesos de `many_ocr/models` son nuestros y llevan la [licencia PolyForm Noncommercial 1.0.0](../LICENSE): gratis para uso no comercial; el comercial [necesita permiso](../COMMERCIAL.md). Lo publicado hasta la versión 0.3.0 salió con MIT y la conserva. Este repositorio no redistribuye datos de entrenamiento ni modelos de terceros:

- [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) (ICDAR 2019, Huang et al.), CC BY 4.0.
- [CORD v2](https://github.com/clovaai/cord) (Clova AI), CC BY 4.0.
- [CORU / ReceiptSense](https://huggingface.co/datasets/abdoelsayed/CORU) ([Abdallah et al.](https://arxiv.org/abs/2406.04493)), CC BY 4.0: líneas de fotos de recibos, se usan desde many-ocr-09. Las fotos enteras solo están en experimentos.
- Facturas y recibos portugueses de Cruz y Castelli ([1](https://zenodo.org/records/7213544), [2](https://zenodo.org/records/6371710)), CC BY 4.0. many-ocr-19 entrena con sus líneas con coma decimal; antes, solo en experimentos. No se redistribuyen.
- [Turkish Receipt Dataset](https://github.com/SCU-CENG/Receipt-Dataset), MIT según su página: recortes de tickets turcos. Solo en experimentos (`turk.py`); ninguna versión publicada los ha visto.
- Textos de [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA, para generar líneas. Los usan todas las versiones, de la 01 a la 19.
- Textos de [Proyecto Gutenberg](https://www.gutenberg.org), [BOE](https://www.boe.es) y [Federal Register](https://www.federalregister.gov) para las mismas líneas sin Wikipedia (`pd_texts.py`): solo en experimentos. El lector pequeño acierta lo mismo en WildReceipt: +0,20 ± 0,16, en validación.
- [OCRia-nano-1.5](https://huggingface.co/llamaindex/OCRia-nano-1) tiene licencia propia, que permite evaluarlo y publicar los resultados.
- [Tickets de la compra](https://huggingface.co/datasets/Sr-Carlos/tickets-de-la-compra) (fotos de Open Prices), CC BY-SA 4.0: solo para medir, nunca para entrenar. No se redistribuyen.
- [Fotos de tickets de Auad et al.](https://zenodo.org/records/13688441), CC BY 4.0: solo para la prueba de campo. No se redistribuyen.
- `docs/ejemplo-ticket.jpg` y `docs/ejemplo-lineas.jpg`: foto de Stéphane M. Grueso, CC BY-SA 2.0, vía Wikimedia Commons; la segunda lleva añadidos los recuadros.
