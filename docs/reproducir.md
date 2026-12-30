# Reproducirlo

Cada programa se lanza por su nombre con `python tools/run.py NOMBRE`, desde cualquier carpeta. `python tools/run.py` sin nada los enumera. Los datos, los pesos y las lecturas se guardan en la raíz (`data/`, `ckpt/`, `onnx/`), fuera de git.

Probado en Windows 11 con Python 3.14. Las fuentes de las líneas sintéticas salen de `C:/Windows/Fonts`, y la fijación a un núcleo usa la API de Windows.

```
pip install torch numpy pillow onnx onnxruntime onnxscript rapidfuzz pyarrow
python tools/run.py data                                        # líneas sintéticas
research\datasets\get_real.cmd                                          # descarga SROIE y CORD
python tools/run.py real                                        # recorta las líneas reales
#   SROIE completo: esa copia corta los textos en la primera coma. antes de las páginas y del examen: sroie_txt.py ../sroie-full/txt, sroie_full.py build y whole.py texts
python tools/run.py train2 base --epochs 4                      # lector inicial
python tools/run.py real32 base                                 # corrige las mayúsculas de SROIE (*)
python tools/run.py train2 v3_real --epochs 8 --prune 0.5 --real 3
mkdir onnx
python tools/run.py receipts 90000                              # líneas sintéticas de recibo
python tools/run.py train3 v4_nophoto --rcpt                    # many-ocr-04
python tools/run.py bench_real test v3_real v4_nophoto          # acierto y latencia en un núcleo
python tools/run.py bench_real test v4_nophoto@look             # many-ocr-05: segunda mirada si duda
python tools/run.py train3 v6_big --arch big --rcpt             # lector de 1,63 M
python tools/run.py bench_real test v4_nophoto@v6_big           # many-ocr-06: la segunda mirada la hace el grande
python tools/run.py train3 v8_long --rcpt --epochs 10           # lector pequeño, 10 pasadas
python tools/run.py bench_real test v8_long@v6_big~vote         # many-ocr-07: cada desacuerdo se decide letra a letra
python tools/run.py receipt_docs 11000                          # recibos inventados completos
python tools/run.py slots synth && python tools/run.py slots sroie && python tools/run.py slots val
python tools/run.py docnet train rd_diffline_s0 diffusion --scope line --steps 3000
python tools/run.py bench_real test v8_long@v6_big~rd_diffline_s0:1   # many-ocr-08: corrige las letras dudosas

# many-ocr-09. Antes: detector (detect.py), coru.py, thermal.py y pboxes.py build
python tools/run.py nearby near pb_10 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox --seed 10
python tools/run.py nearby near pb_b --arch big --init v6_big.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox --seed 10
#   con SLOT_SMALL=pb_10, SLOT_BIG=pb_b y SLOT_TAG=_pb: slots.py val, sroie y synth; mixdoc.py data
python tools/run.py mixdoc train pb_diff_s0 diffusion --units line --seed 0
python tools/run.py bench_real test pb_10@pb_b~pb_diff_s0:1     # líneas
python tools/run.py page_exam ours det2,pb_10,pb_b,pb_diff_s0,-0.08,-0.2 det2,v8_long,v6_big,rd_diffline_s0,-0.08,-0.2   # páginas

# many-ocr-10: lo mismo con el recorte que deja el pie del renglón (PBOX_NAME=foot, PBOX_M=-0.12:0 en pboxes.py build)
#   pf_10, pf_11 y pf_b como pb_*, con --also comma,foot; pb_11 y pf_11 llevan --seed 11; pf_diff_s0 sobre pf_10 y pf_b
python tools/run.py team big results_team_big.json team plain solo     # validación, con su control
python tools/run.py team show results_team_big.json team-solo team-plain
python tools/run.py team test results_team_exam.json team solo         # examen de páginas

# many-ocr-11: los mismos lectores en INT8 y voto letra a letra; con OCR_QUANT=q8 en el entorno para leer
python tools/run.py int8 make pb_10 pb_11 pf_10 pf_11 pb_b:big pf_b:big
python tools/run.py team test results_team11_exam.json team+
python tools/run.py team ms team+

# many-ocr-12: la 09 con esos lectores en INT8. Líneas y tiempos; las páginas, con OCR_QUANT=q8
python tools/run.py q8_exam
python tools/run.py team test results_q8_exam.json solo

# many-ocr-13: líneas y tiempos por turnos con la 12; las páginas, con OCR_QUANT=q8
python tools/run.py exam13
python tools/run.py team test results_13_exam.json wsolo

# many-ocr-14 y 15: el ojo aprende con recibos sintéticos; páginas con OCR_QUANT=q8
python tools/run.py sign_eye train 6000 && python tools/run.py sign_eye fit && python tools/run.py eye export
python tools/run.py exam14
python tools/run.py team test results_14_exam.json solo esolo lsolo esoloplain team+ eteam+$

# many-ocr-16: segunda pareja del jurado con fotos movidas y borrosas; páginas con OCR_QUANT=q8
python tools/run.py shake hz_11 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox --seed 11
python tools/run.py shake hy_11 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,foot --seed 11
python tools/run.py int8 make hz_11 hy_11
python tools/run.py exam16 clean && python tools/run.py team test results_16_exam.json team+ shk+
python tools/run.py exam16 worn && python tools/run.py exam16 rivals && python tools/run.py exam16 show

# many-ocr-17: lector con atención y lector grande con más letras; confirmación y examen
python tools/run.py nearby near fr_10 --arch far2 --init v8_long.pt --rcpt --epochs 1 --lr 5e-4 --extra corux4 --blind --also comma,pbox,gface,wild --seed 10
python tools/run.py confirm17 read results_c17.json && python tools/run.py confirm17 show results_c17.json
python tools/run.py exam17 && python tools/run.py team test results_17_exam.json solo far17

# deshacer el movimiento de la foto (en validación)
python tools/run.py move2 data && python tools/run.py move2 train && python tools/run.py move2 tune
python tools/run.py move2 read results_move2.json && python tools/run.py move2 show results_move2.json
# lo mismo en fotos reales (WildReceipt, que hay que bajar aparte)
python tools/run.py realshake read results_realshake.json && python tools/run.py realshake rivals results_realshake_ref.json
python tools/run.py realshake show results_realshake.json results_realshake_ref.json
```

Otros experimentos, medidos solo en validación:

```
python tools/run.py train3 v4_base --rcpt --photo               # con ruido de foto
python tools/run.py train3 v4_diffusion --rcpt --photo --aux diffusion
python tools/run.py train3 v4_plain --rcpt --photo --aux plain  # control sin difusión
python tools/run.py train3 v5_sym --rcpt --sym                  # símbolos compuestos
python tools/run.py morph 90000                                 # recibos con tipografías inventadas
python tools/run.py train3 v6_morph --rcpt --rcptfile rcpt_morph
python tools/run.py train3 v4_nophoto_s1 --rcpt --seed 1        # segunda semilla
python tools/run.py train3 v8_kd --rcpt --teacher v6_big        # el grande enseña al pequeño
python tools/run.py cascade v4_nophoto,v4_nophoto_s1 v6_big     # el grande solo si el pequeño duda
python tools/run.py vote v4_nophoto,v4_nophoto_s1 v8_long,v8_long_s1 v6_big,v6_big_s1
python tools/run.py memo train mm_diff_s0 diffusion --epochs 2  # segunda mirada con memoria (none | feat | diffusion)
python tools/run.py textpre textpre --minutes 4                 # difusión que aprende solo con texto
python tools/run.py twolook train tl_diffusion diffusion        # difusión entre dos miradas
python tools/run.py twolook train tl_plain plain                # su control
python tools/run.py twolook eval tl_diffusion tl_plain
python tools/run.py reread_seq v4_nophoto v4_nophoto_s1         # elige la segunda mirada
python tools/run.py paired v4_nophoto v5_sym                    # comparación línea a línea
python tools/run.py docnet train rd_diffusion_s0 diffusion --steps 3000    # con el recibo entero; controles: plain, ar
python tools/run.py mixdoc data && python tools/run.py mixdoc train mx_diff_s0 diffusion --units mix
python tools/run.py joint_eval v3_real v4_base v4_diffusion v4_plain v4_nophoto v5_sym
```

(*) Nosotros usamos aquí un lector de 9 pasadas del entrenador antiguo, así que el resultado puede variar un poco.

## Coste de entrenamiento

Todo se entrena en una RTX 2060 de 6 GB. many-ocr-04 necesitó 631 segundos y many-ocr-03, 598. many-ocr-05 no añade entrenamiento. many-ocr-06 suma un lector mayor: 977 segundos más. many-ocr-07 usa ese mismo lector mayor y un pequeño de 935 segundos: 1.912 en total. many-ocr-08 añade 129 segundos de corrector: 2.041, sin contar los recibos inventados que se generan antes. many-ocr-09 parte de esos dos lectores y les da una pasada más, 232 y 348 segundos, además de su propio corrector. El detector de renglones son otros 14 minutos. many-ocr-10 suma tres lectores pequeños, uno grande y otro corrector: unos 20 minutos más.
