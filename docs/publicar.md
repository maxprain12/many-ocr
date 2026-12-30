# Publicar una versión

Solo se etiqueta una versión que ya pasó su prueba y está en `main`.

1. La versión nueva va en `tools/mk_pkg.py`, que escribe `pyproject.toml` y `many_ocr/__init__.py`.
2. `python tests/test_package.py` y, con los datos, `python tools/run.py test_same`.
3. Su entrada en el [registro](REGISTRO.md): qué cambia, qué midió y qué falló.
4. `git tag v0.3.0 && git push origin v0.3.0`.

La etiqueta arranca el único trabajo de GitHub Actions, [release.yml](../.github/workflows/release.yml): comprueba que etiqueta y paquete dicen la misma versión, construye la rueda y el código fuente, prueba esa misma rueda instalada y crea la [release](https://github.com/maxprain12/many-ocr/releases) con sus sumas SHA-256. Si algo falla, no se publica nada. Los commits normales no lanzan nada.
