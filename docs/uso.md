# Uso

```
pip install "git+https://github.com/maxprain12/many-ocr"
many-ocr ticket.jpg                      # rápido: many-ocr-18
many-ocr ticket.jpg --accurate           # cuatro lectores y voto: many-ocr-16
many-ocr ticket.jpg --decimal ,          # tickets con coma decimal, como los españoles
many-ocr carpeta --json --out salida     # texto, confianza y posición de cada renglón
many-ocr ticket.jpg --draw salida        # la foto con los renglones que ha encontrado
```

```python
import many_ocr
print(many_ocr.read("ticket.jpg").text)
```

Python 3.10 o posterior, sin GPU, sin PyTorch y sin conexión al leer. Los modelos van dentro (20 MB). Cada versión está también, ya empaquetada, en [Releases](https://github.com/maxprain12/many-ocr/releases).

**Qué esperar.** En 193 fotos de tickets con las que no hemos entrenado, el modo rápido (many-ocr-18) consigue 89,6 de F1 en palabras y PP-OCRv6 small 90,1 (0,5 ± 0,4 puntos más). many-ocr tarda 0,15 s por foto en un núcleo; PP-OCRv6 small, medido otro día en el mismo equipo, 1,58 s. **Usa el modo rápido:** el preciso (many-ocr-16) es anterior, tarda más y en estas fotos lee 1,1 ± 0,3 puntos peor. En el único ticket español real que hemos podido probar, con las versiones 12 y 16, fallaban la mayoría de los importes, así que revisa los resultados. El informe de aquellas versiones está en [docs/PRUEBAS.md](PRUEBAS.md).
