# many-ocr

**De la foto de un ticket a su texto, en un solo núcleo de CPU y sin conexión.** 20 MB con los modelos dentro. Sin GPU, sin PyTorch y sin nube.

**[Pruébalo en tu navegador](https://maxprain12.github.io/many-ocr/)**: sin instalar nada y sin subir la foto. Para una carpeta de facturas hay un [portal de facturas](https://maxprain12.github.io/many-ocr/portal.html).

[English](README.md) | Español

![Páginas enteras: acierto frente a tiempo](docs/paginas.svg)

## Empezar

```
pip install "git+https://github.com/maxprain12/many-ocr"
many-ocr ticket.jpg
```

```python
import many_ocr
print(many_ocr.read("ticket.jpg").text)
```

Python 3.10 o posterior. Más opciones (JSON con posiciones, carpetas, coma decimal): [docs/uso.md](docs/uso.md). Versiones empaquetadas: [Releases](https://github.com/maxprain12/many-ocr/releases).

## Resultados

Páginas enteras, palabras exactas (F1), un núcleo de un i7-12700. Los rivales van con sus ajustes de fábrica.

| | many-ocr-19 (por defecto) | PP-OCRv6 small | Tesseract 5 |
|---|---|---|---|
| Recibos escaneados (SROIE, examen) | **92,8** | 88,1 | 74,2 |
| Fotos (CORD, examen) | 84,8 | 84,6 | 45,7 |
| 193 fotos de campo | 89,6 | **90,1** | 66,2 |
| 87 tickets de España, importes | **97,7** | 97,2 | 63,1 |
| 87 tickets de España, todas las palabras | 93,2 | **96,1** | 70,5 |
| Tiempo mediano por página del examen | **0,16 s** | 3,2 s | 0,23 s |

**Dónde pierde.** En fotos variadas de recibos (WildReceipt) PP-OCRv6 small encuentra mejor el texto (Hmean 74,1 frente a 72,0) y lo lee mejor (84,6 % frente a 80,5 %); las fotos pequeñas son nuestro punto más débil. También acierta más palabras en los tickets de España, y va muy por delante en los de otros países (importes, F1 82,8 frente a 73,1), donde many-ocr-19 aún confunde comas y puntos. En líneas recortadas de CORD va por delante OCRia-nano-1.5 (85,8 % frente a 84,0 %). many-ocr ha estudiado recibos del mismo tipo que los de SROIE, y nunca CORD. Está hecho para recibos: no esperes lo mismo en otros documentos, y revisa los importes. Todas las tablas y cómo leerlas: [docs/resultados.md](docs/resultados.md).

Los tiempos, las fotos de campo, las cifras de WildReceipt y las dos comparaciones de abajo se midieron con many-ocr-18. many-ocr-19 es la misma red, con un lector que ha estudiado además importes con coma decimal.

**Frente a un modelo de visión y lenguaje.** PaddleOCR-VL-1.6, un modelo abierto de unos mil millones de parámetros, queda 3,25 ± 1,09 puntos por detrás en la media de tres juegos de validación y tarda 66 s por página en un núcleo, frente a 0,13 s (9 páginas). Buena parte de esa distancia son páginas en las que repite texto sin parar; sin ellas empata en 800 páginas de CORD. Tablas y límites: [docs/modelo-grande.md](docs/modelo-grande.md).

**Frente al rival más parecido.** SumoOCR tiny (1,04 M de parámetros) no es más lento que many-ocr en un núcleo (mediana de 126 ms frente a 129; media de 114 frente a 147) y lee peor: 5,38 ± 0,29 puntos menos de palabras en la media de cinco juegos de validación. Los dos siguen en la frontera. En esa misma media PP-OCRv6 small lee 0,63 ± 0,25 puntos mejor que many-ocr y tarda unas 13 veces más. Tablas y límites: [docs/sumoocr.md](docs/sumoocr.md).

## Modelos

| Modo | Versión | Qué hace |
|---|---|---|
| por defecto | many-ocr-19 | detector de renglones, lector pequeño, lector mayor para lo dudoso y corrector de letras |
| `--accurate` | many-ocr-16 | cuatro lectores y un voto; es anterior, tarda más y hoy no lee mejor que el modo por defecto |

Archivos, origen y sumas de comprobación: [many_ocr/models/README.md](many_ocr/models/README.md).

## El repositorio

| Carpeta | Qué hay |
|---|---|
| [many_ocr/](many_ocr) | el paquete que instala `pip`, con sus modelos |
| [research/](research) | el código con el que se hizo: datos, lectores, corrección, páginas enteras y estudios |
| [benchmark/](benchmark) | nuestras medidas y las de los rivales, y el examen de cada versión |
| [results/](results) | los números de cada tabla |
| [web/](web) | la versión que funciona en el navegador |
| [tools/](tools) | `run.py` lanza cualquier programa por su nombre; empaquetado, gráficas e informes |
| [tests/](tests) | pruebas del paquete |
| [docs/](docs) | guías, resultados y el registro de cada experimento |

```
python tools/run.py                  # enumera los programas
python tools/run.py chart_pages      # lanza uno; las recetas de entrenamiento están en docs/reproducir.md
```

## Documentación

[Uso](docs/uso.md) · [Resultados](docs/resultados.md) · [Las pruebas de PP-OCRv6 con recibos](docs/validacion.md) · [Experimentos, también los que fallaron](docs/experimentos.md) · [Reproducirlo](docs/reproducir.md) · [Datos y licencias](docs/datos.md) · [Pruebas de campo](docs/PRUEBAS.md) · [Registro](docs/REGISTRO.md) · [Hoja de ruta](docs/ROADMAP.md)

## Licencia

Gratis para uso no comercial; **el uso comercial necesita permiso del autor** ([cómo pedirlo](COMMERCIAL.md)). El código y los pesos llevan la [licencia PolyForm Noncommercial 1.0.0](LICENSE). La versión 0.3.0 y todo lo anterior salieron con MIT y la conservan. Las líneas dibujadas para entrenar usan textos de Wikipedia (CC BY-SA); todas las fuentes están en [docs/datos.md](docs/datos.md).
