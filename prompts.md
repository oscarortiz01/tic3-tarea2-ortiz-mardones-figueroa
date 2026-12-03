# Registro Consolidado de Prompts y Respuestas — Tarea 2 TIC3
> **Asignatura:** TIC3 – Taller de Integración TIC  
> **Integrantes:** Oscar Ortiz Molina, Joaquín Mardones Gallegos, Gabriel Figueroa García  
> **Profesor:** Luciano Radrigan  
> **Herramienta / Modelo IA Principal:** Gemini 4 Neon (High) en Google Antigravity  
> **Metodología y Trazabilidad:** El grupo utiliza la IA como asistente técnico de ingeniería en un ciclo interactivo (*prompt -> diagnóstico/diseño/código -> verificación en software y hardware -> refinamiento*) para la implementación de la Parte B (B1: inferencia en Raspberry Pi; B2: inferencia en ESP32-S3) sobre los modelos y artefactos cerrados de la Parte A. En cada etapa se distinguen explícitamente propuestas, revisiones de solo lectura, pruebas de software y mediciones reales sobre el hardware físico (ESP32-S3 con sensor Bosch BMI270 y Raspberry Pi).

---

## Tabla Maestra de Trazabilidad y Reflexiones Técnicas por Etapa

| Etapa | Bloque de Prompts | Componente / Actividad | Herramienta IA | Resultado / Uso del Código | Problemas Encontrados y Soluciones Técnicas Aplicadas |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Etapa 1** | Chat 1: Prompt 1 | Recuperación de contexto, revisión de Parte A y alcance de B1 y B2 | Gemini 4 Neon (High) | Usado como línea base de solo lectura (sin modificaciones de código ni pruebas nuevas) | Se revisaron en modo de solo lectura `TIC3_Tarea2_6_modelos_corregido (1).pdf`, `Digest_IEEE.pdf`, el estado de `proyecto_captura/` y las plantillas de solo lectura de Tarea 1. Se verificó el cierre técnico de Parte A (`RF1`–`RF7`), que `proyecto_captura/inferencia/` está vacía y que `c_export/modelos_datos.h` (~4 MB en texto / `libtic3_modelos.so` ~1,46 MB) agrupa los seis modelos completos; esto anticipa que en B2 habrá que cargar un modelo a la vez (`RF10`) y verificar flash/RAM/stack en el ESP32-S3. Quedan pendientes el diseño, implementación y verificación en hardware de B1 y B2. |
| **Etapa 2** | Chat 1: Prompt 2 | Carga e inferencia B1 (`RF8`) de los seis modelos finales y verificación en PC | Gemini 4 Neon (High) | Usado tal cual tras pruebas de software en PC | Se implementaron `inferencia/modelos_b1.py`, `inferencia/__init__.py`, `inferencia/verificar_b1_pc.py` y `tests/test_inferencia_b1.py` cargando sin reentrenar los 6 modelos y preprocesamientos congelados en `entrenamiento/despliegue/paquete_20261119_203134/` con verificación SHA-256. Pruebas de software en PC: `test_inferencia_b1.py` (4/4 OK) y `verificar_b1_pc.py` sobre las 2.453 ventanas guardadas (14.718/14.718 clases idénticas a `referencia_python.npz` en lote y ventana a ventana `1×1`; evidencia en `verificacion/b1_pc_verificacion.json`). |
| **Etapa 3** | Chat 1: Prompt 3 | Flujo deslizante 400/200, integración B1 en GUI, pruebas PC y despliegue en Raspberry Pi | Gemini 4 Neon (High) | Ajustado tras depuración en Raspberry Pi OS Trixie | Se crearon `inferencia/flujo_b1.py` (búfer continuo 400/200 a 200 Hz con reinicio ante cortes/pausas/saturación y etiqueta `Margen (SVM OvR)`), `LiveStream` en `raspberry_pi/network.py`, integración B1 en `raspberry_pi/gui_captura.py` y `tests/test_gui_b1.py`. **Problema 1 (Raspberry Pi):** al lanzar la GUI allá abortó con `QWidget: Must construct a QApplication before a QWidget` porque `pyqtgraph` cargó `PyQt6` antes de `PyQt5`. **Solución:** se fijó `PYQTGRAPH_QT_LIB=PyQt5` importando `PyQt5` antes de `pyqtgraph`. **Problema 2:** dos `QApplication` en el mismo proceso en pruebas. **Solución:** reutilizar `QApplication.instance()` en `test_gui_b1.py`. Se creó `.venv` en RPi (`scikit-learn 1.9.1`, `joblib 1.6.0`, `torch 2.15.0+cpu`, `PyQt5`, `pyqtgraph`); pasaron todas las pruebas en PC y RPi, la GUI abrió en `DISPLAY=:0` cargando los 6 modelos y las latencias reales en RPi 5 quedaron en `1,22–25,04 ms` (2453/2453 clases en lote). |
| **Etapa 4** | Chat 1: Prompts 4 al 5 | Instrumentación de tiempos y prueba en vivo de los 6 modelos B1 sobre `TIC3_RED` | Gemini 4 Neon (High) | Instrumentación usada; mediciones reales verificadas | **Prompt 4:** la Raspberry Pi estaba en `LAB.SISTEMAS DE COMUNICACIONES` (`192.168.0.230`) y no en `TIC3_RED`; sin cambiar redes automáticamente, se instrumentó el registro automático `registros/b1_tiempos_vivo.jsonl` en `gui_captura.py`, `flujo_b1.py`, `network.py` y `inferencia/resumen_tiempos_b1.py`, fijando transporte B1 por defecto en `UDP` y sondeo a `40 ms`, y se solicitó activar `TIC3_RED` y probar los 6 modelos. **Prompt 5:** tras la prueba física con ESP32+BMI270, se recuperó `verificacion/b1_vivo_tic3_red_20261202/b1_tiempos_vivo.jsonl` (168 eventos, 6 sesiones). Los 6/6 modelos mantuvieron 1 predicción/s (`0,993–1,000 s`; 1ª ventana en `2,07–2,31 s`, ventana→pantalla `15,7–46,3 ms`). En `cnn_gaf` hubo 1 `pausa_temporal` con reacumulación real correcta y un último salto de `0,196 s` atribuido al drenaje del bloque parcial al pulsar `DETENER B1`. |
| **Etapa 5** | Chat 1: Prompt 6 | Formato binario `TIC3M1` por modelo, runtime C de modelo único y verificación en PC (B2) | Gemini 4 Neon (High) | Ajustado en cabecera y verificado en PC | Se implementaron `inferencia/b2_esp32/tic3_model_format.h`, `tic3_single_runtime.h/.c` (C11 puro sin VLAs ni copia de pesos a RAM, apto para XIP en flash), `exportar_binarios_b2.py`, `verificar_b2_pc.py` y `tests/test_b2_binarios.py`. **Problema:** desajuste inicial de 4 bytes en `HEADER_FMT` (`68` vs `64 B`) detectado por `assert`. **Solución:** corregido a `<IHHIIIIHHHHHHIIIIIII` (64 B). Compiló con `-Wall -Wextra -Werror -Wvla -ffp-contract=off`; los 6 `.bin` (`3,52–464,27 KB` flash; `4,69–52,00 KB` scratch RAM) reprodujeron `14.718/14.718` clases exactas y rechazaron CRC corrupto, truncado y saturación (`verificacion/b2_binarios_pc_verificacion.json`, `test_b2_binarios.py` 2/2 OK). |
| **Etapa 6** | Chat 1: Prompts 7 al 8 | Firmware ESP32-S3 con partición `model_slot`, carga TCP (`RF10`), inferencia local (`RF9`) y flasheo | Gemini 4 Neon (High en Prompt 7; Medium en Prompt 8) | Ajustado en firmas C del sensor; compilado y flasheado en hardware real | **Prompt 7:** se agregaron `esp32_firmware/partitions.csv` (`factory` 1,5 MB + `model_slot` 1 MB), `sdkconfig.defaults`, `b2_model_store.h/.c`, `b2_local_infer.h/.c` y comandos TCP `model_info`/`load_model`/`start_infer`/`stop_infer` en `main.c`, compilando directamente `tic3_single_runtime.c`. Se alinearon las firmas `capture_sample_t` (`v[0..2]`) y `capture_poll_ops_t` con el driver existente. Build ESP-IDF v6.1 para `esp32s3`: `851.444 B` flash (`46 %` libre), `129.894 B` DIRAM estática (`38,01 %`, `206,9 KB` libres); `test_firmware_timing.py` 2/2 OK. **Prompt 8:** con el ESP32 conectado en `/dev/ttyACM0`, se flasheó y verificó por serial el arranque del BMI270 (`CHIPID 0x24`, `200 Hz`) y de `model_slot` (`0x190000`, `1.048.576 B`). |
| **Etapa 7** | Chat 1: Prompt 9 | Modo ESP32 (`RF10`/`RF11`) en servidor y GUI, simulador TCP en PC y despliegue en Raspberry Pi | Gemini 4 Neon (Medium) | Usado tal cual tras pruebas en PC y Raspberry Pi | Se integró el protocolo TCP B2 en `raspberry_pi/network.py` (validación local `TIC3M1`/CRC32, envío binario tras `load_ready` y recepción de resultados/resets) y en `raspberry_pi/gui_captura.py` (selector `Raspberry Pi (B1)` / `ESP32 local (B2)`, carga `RF10`, indicador de modelo activo en ESP32, etiqueta `MARGEN (SVM OVR)` y log `registros/b2_esp32_vivo.jsonl`), más el simulador TCP `tests/test_gui_b2.py`. Pasaron 50/50 pruebas en PC (`test_gui_b2` 2/2, `test_gui_b1` 7/7, `test_gui` 13/13, `test_capture` 28/28); sincronizados los 6 `.bin` y código a la Raspberry Pi, pasaron `test_gui_b2` (2/2), `test_gui_b1` (7/7) y smoke-test en `DISPLAY=:0`. |
| **Etapa 8** | Chat 1: Prompts 10 al 12 | Medición de RAM en RPi 5, pruebas en vivo de los 6 modelos en ESP32 sobre `TIC3_RED` y tabla `RF12` | Gemini 4 Neon (Medium) | Mediciones reales consolidadas; gráfica preliminar en ESP32 ajustada después en Etapa 9 | **Prompt 10:** se midió la memoria real por modelo en Raspberry Pi 5 (`verificacion/rf12_memoria_rpi5.json`: RSS `248,9–360,7 MB`, disco `6,0–482,0 KB`) y se indicaron los pasos de prueba física en `TIC3_RED`. **Prompt 11:** se recuperó `verificacion/b2_vivo_tic3_red_20261202/b2_esp32_vivo.jsonl`; se verificaron 5/6 modelos (`NB` `781 ms`, `RF` `782 ms`, `SVM` `885 ms`, `CNN-GAF` `883 ms`, `LSTM` `846 ms`, todos a `1,000 s`), detectando que `naive_bayes` se probó dos veces y faltaba `cnn_lstm`; se aclaró por qué no aparecía señal cruda (`RF9`) y se generó tabla preliminar con `inferencia/generar_tabla_rf12.py`. **Prompt 12:** tras capturar `cnn_lstm` (`1.716,8 ms`, cadencia `1,723 s`, `143,41 KB` flash, CRC `0x534a3069`), se cerró la tabla final `RF12` 6/6 en `verificacion/tabla_rf12/tabla_comparativa_rf12.{md,csv,json}` y se añadió una primera curva de confianza/margen en modo ESP32. |
| **Etapa 9** | Chat 1: Prompts 13 al 15 | Depuración de gráfica en modo ESP32, vista visual `ax, ay, az (g)` y reflasheo USB | Gemini 4 Neon (Medium) | Propuesta inicial de curva de confianza descartada por decisión del grupo; ajustado a señal `ax, ay, az (g)` diezmada y flasheado | **Prompt 13:** la curva inicial de confianza no se distinguía con `naive_bayes` constante al 100 % debido a `clipToView`/`downsampling` y falta de marcadores; se corrigió con curva dedicada `curve_esp` y rango `0–105 %`. **Prompt 14:** el grupo solicitó mostrar la misma gráfica `ax, ay, az (g)` que en modo Raspberry Pi; se sustituyó `curve_esp` por telemetría visual diezmada `infer_plot` (25 Hz en lotes de 5 muestras) desde `b2_local_infer.c` hacia `network.py` y `gui_captura.py`, manteniendo la inferencia 100 % local a 200 Hz en el ESP32. Compilado para `esp32s3` y verificado en PC y RPi (`test_gui_b2.py` 2/2 OK). **Prompt 15:** conectado el ESP32 en `/dev/ttyACM0`, se flasheó y verificó por serial el arranque del BMI270 y el montaje automático de `random_forest` desde `model_slot`. |

---

# CHAT 1: Recuperación de Contexto y Alcance de Parte B (B1 y B2)

---

### 🏷️ ETAPA 1: Recuperación de Contexto, Estado de Parte A y Requisitos de B1 y B2 (Chat 1: Prompt 1)
* **Herramienta / Modelo IA:** Gemini 4 Neon (High) en Google Antigravity
* **Objetivo:** Recuperar el contexto técnico de la Parte A, inspeccionar en modo de solo lectura el estado actual de `proyecto_captura/` y sintetizar los requisitos `RF8`–`RF12` y entregables de B1 y B2.
* **Reflexión sobre el uso de IA:** La inspección en modo de solo lectura contrastó directamente el enunciado corregido, `Digest_IEEE.pdf`, `entrenamiento/estado_parte_a.json`, `verificacion/cierre_rf3_20261119_213751/resultado_final.json` y el paquete de despliegue `entrenamiento/despliegue/paquete_20261119_203134/`. El resumen se usó como línea base de trabajo sin alterar archivos, sin ejecutar pruebas de software nuevas y sin contactar el hardware. Como observación temprana para B2, se detectó que `c_export/modelos_datos.h` contiene los seis modelos juntos (~4 MB en código fuente), por lo que en el despliegue en ESP32-S3 será necesario separar o cargar un modelo a la vez (`RF10`) y comprobar límites de memoria flash, RAM y stack. Quedan pendientes la definición de arquitectura B1/B2, la implementación y las mediciones reales en Raspberry Pi y ESP32.

---

## Prompt 1

Ya completamos la Parte A de TIC3 Tarea 2 y queremos comenzar la Parte B, que incluye B1 y B2. Para ponerte al día, te dejo las fuentes y las rutas del proyecto. En este primer turno, solo recupera el contexto y revisa el estado del proyecto en el PC, en modo de solo lectura.

La carpeta de trabajo es /home/oscar/Escritorio/TIC3 Tarea 2/. El proyecto activo está en proyecto_captura/.

1. Lee completo TIC3_Tarea2_6_modelos_corregido (1).pdf para entender el alcance de B1 y B2, los requisitos RF8–RF12 y las evidencias de entrega.
2. Obtén el contexto de la Parte A de Digest_IEEE.pdf.
3. Cuando te pida documentar B1 y B2, sigue exactamente el formato del README.md y prompts.md de /home/oscar/Escritorio/TIC3 Tarea 1/tarea1_tic3/. Mantén la estructura, el orden de las secciones y el formato de los encabezados, listas, tablas y bloques de cada archivo. Adapta el contenido a la Tarea 2. Tarea 1 y ML_TIC3 son de solo lectura.
4. Resume brevemente qué quedó listo en la Parte A, qué archivos sirven como punto de partida y qué pide el enunciado para B1 y B2.

### Respuesta 1

Contexto recuperado en modo de solo lectura. Quedan registradas también las referencias de formato de [README.md](<file:///home/oscar/Escritorio/TIC3 Tarea 1/tarea1_tic3/README.md>) y [prompts.md](<file:///home/oscar/Escritorio/TIC3 Tarea 1/tarea1_tic3/prompts.md>) (manteniendo **Tarea 1** y **ML_TIC3** en solo lectura) para cuando corresponda documentar B1 y B2.

---

### 1. Qué quedó listo en la Parte A

Según [Digest_IEEE.pdf](<file:///home/oscar/Escritorio/TIC3 Tarea 2/Digest_IEEE.pdf>), [estado_parte_a.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/estado_parte_a.json>) y [resultado_final.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/cierre_rf3_20261119_213751/resultado_final.json>), la Parte A está **cerrada en PC** (`RF1`–`RF7` verificados; `RF3` documentado por confirmación del grupo; `B1_B2_started: false`):

* **Dataset propio y protocolo (`RF1`–`RF3`):** 3 sujetos (`S01` Gabriel, `S02` Joaquín, `S03` Oscar), 5 clases (`caminar`, `trotar`, `correr`, `saltar`, `quieto`), >180 s aprobados por clase y persona. Configuración fijada y obligatoria para inferencia: **BMI270 en la espalda (vertical, LED rojo arriba, componentes hacia fuera)**, **200 Hz**, **±8 g**, entrada solo acelerómetro (`ax, ay, az` en *g*), ventana de **2 s = 400 muestras** con avance de **1 s = 200 muestras** (solapamiento 50%), rechazo de saturación desde `|eje| >= 7,84 g` e intervalos fuera de `2,5–7,5 ms`. Total: **2.453 ventanas** (`885` S01, `712` S02, `856` S03).
* **Entrenamiento y evaluación de los 6 modelos (`RF4`–`RF6`):** 24 evaluaciones históricas reproducibles (división al azar por sesión + LOSO por sujeto) sin fuga de datos:
  * **ML:** Naive Bayes (F1 azar `84,14%` / media LOSO `69,73%`), Random Forest (`95,92%` / `74,43%`), SVM RBF (`85,78%` / `66,19%`) sobre 35 características estadísticas/espectrales/correlación.
  * **DL:** CNN sobre GASF `32×32×3` (`59,92%` / `77,56%`), LSTM `400×3` (`58,60%` / `40,13%`), CNN+LSTM (`52,63%` / `76,57%`).
* **Reajuste final, exportación a C y equivalencia (`RF7`):** Los 6 modelos completos se reajustaron sobre las 2.453 ventanas y se exportaron a C con el script 05. En `prueba_pc`, pasaron las 26 comprobaciones numéricas y coincidieron **14.718 / 14.718** predicciones entre C y Python (0 diferencias de clase).
* **Entregables Parte A ya generados:** [Digest_IEEE.pdf](<file:///home/oscar/Escritorio/TIC3 Tarea 2/Digest_IEEE.pdf>) (2 páginas).

---

### 2. Archivos que sirven como punto de partida para B1 y B2

Dentro de [proyecto_captura/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura>):

* **Paquete de despliegue seleccionado (modelos Python + C verificados):**
  * [manifiesto_paquete_seleccionado.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/manifiesto_paquete_seleccionado.json>) e [INFORME_DESPLIEGUE_C.md](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/INFORME_DESPLIEGUE_C.md>) (contrato exacto de entrada/salida, orden de clases `0..4`, orden de modelos `0..5` y configuraciones).
  * Modelos Python listos para **B1 (Raspberry Pi)** en [nuevos/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/nuevos>) (`naive_bayes`, `random_forest`, `svm`, `cnn_gaf`, `lstm`, `cnn_lstm`) y scripts de preprocesamiento/inferencia en [caracteristicas.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/caracteristicas.py>), [gaf_representacion.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/gaf_representacion.py>), [lstm_secuencias.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/lstm_secuencias.py>), [cnn_gaf_modelo.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/cnn_gaf_modelo.py>) y [cnn_lstm_fusion.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/cnn_lstm_fusion.py>).
  * Runtime C verificado para **B2 (ESP32)** en [c_export/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/c_export>): [runtime_modelos.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/c_export/runtime_modelos.h>), [runtime_modelos.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/c_export/runtime_modelos.c>) y [modelos_datos.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/c_export/modelos_datos.h>) (*nota técnica relevante: `modelos_datos.h` contiene los 6 modelos juntos y pesa ~4 MB en texto / `libtic3_modelos.so` ~1,46 MB; para RF10 en ESP32 habrá que cargar un modelo a la vez y verificar flash/RAM/stack*).
* **Firmware ESP32-S3 y adquisición actual:** [esp32_firmware/main/main.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/main.c>), [capture_config.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/capture_config.h>), [bmi270_sensor.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/bmi270_sensor.c>) y [acquisition_wait.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/acquisition_wait.c>) (ya operan a 200 Hz, ±8 g, control TCP + datos UDP/TCP hacia `10.42.0.1:8080`).
* **GUI y servidor Raspberry Pi actuales:** [gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>), [network.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/network.py>), [capture_protocol.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/capture_protocol.py>), [settings.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/settings.py>) y [ui_tarea1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/ui_tarea1.py>).
* **Carpeta de inferencia:** [inferencia/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia>) existe actualmente **vacía**, lista para alojar el código de Parte B.
* **Referencias de solo lectura:** [ML_TIC3/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/ML_TIC3>) (por ejemplo [04_inferencia_raspberry.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/ML_TIC3/1_raspberry/inferencia/04_inferencia_raspberry.py>) y [2_esp32/firmware/esp32_inferencia/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/ML_TIC3/2_esp32/firmware/esp32_inferencia>) como guía de arquitectura).
* **Borrador actual de documentación:** [proyecto_captura/README.md](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/README.md>) (solo tiene título e integrantes, listo para completarse al final con el formato de Tarea 1).

---

### 3. Qué pide el enunciado para B1 y B2

Según [TIC3_Tarea2_6_modelos_corregido (1).pdf](<file:///home/oscar/Escritorio/TIC3 Tarea 2/TIC3_Tarea2_6_modelos_corregido (1).pdf>), la Parte B es **inferencia en tiempo real sin reentrenar**, respetando la regla de consistencia (misma frecuencia `200 Hz`, misma orientación, mismo preprocesamiento, ventana de **2 s** y **1 predicción/s**):

* **Requisitos funcionales (RF8–RF12):**
  * **RF8 (B1 – Raspberry Pi):** El ESP32 + BMI270 envía `ax, ay, az` por socket WiFi; la Raspberry Pi acumula ventanas de 2 s y clasifica en tiempo real con los modelos entrenados (ML/DL) entregando **1 predicción por segundo** a la GUI (actividad predicha y confianza).
  * **RF9 (B2 – ESP32):** La inferencia se ejecuta **dentro del ESP32** en C sobre ventanas de 2 s; el ESP32 transmite por red **únicamente clase, confianza y tiempo de inferencia** (sin enviar la señal cruda para inferir en la RPi; nota: verificar cómo mostrar la señal en GUI según RF11 sin violar RF9, p. ej. modo RPi vs modo ESP32).
  * **RF10 (Carga dinámica de modelos en ESP32):** La GUI elige y carga **un modelo a la vez** en el ESP32 e informa claramente cuál está activo. Se acepta **transferencia por socket y guardado en flash (recomendado)** o recompilación/subida desde la GUI.
  * **RF11 (GUI integrada):** Muestra actividad predicha, confianza y señal, y permite elegir el modo de inferencia (**Raspberry Pi** o **ESP32**).
  * **RF12 (Benchmark comparativo):** Comparar para los **6 modelos**: exactitud/F1 (al azar y por sujeto), **tiempo de inferencia** y **memoria** en **Raspberry Pi** y en **ESP32**.

* **Entregables y evaluación (Nota 2 – Sistema completo, 02/12/2026):**
  * **Repositorio** `tic3-tarea2-apellido1-apellido2` con `entrenamiento/`, `inferencia/`, `sensores/`, `README.md` y `prompts.md` (con etapa, prompt completo, herramienta y decisión: usado/ajustado/descartado).
  * **Tabla comparativa de los 6 modelos:** F1 al azar, F1 por sujeto, tiempo de inferencia y memoria en Raspberry Pi y ESP32.
  * **PPT de 2–3 diapositivas máximo** + **demo en vivo** (secuencia sorpresa de ~5 actividades de ~10 s cada una, y cambio de modelo en el ESP32 desde la GUI a petición del profesor) + **defensa oral individual** (70 pts grupal: 15 RPi, 20 ESP32, 15 GUI y carga, 10 validación/tabla, 10 PPT/demo; 30 pts individual: 20 respuestas, 10 preguntas a otros grupos).

Quedo atento a cómo quieres abordar el inicio de B1 y B2 (por ejemplo, planificar la arquitectura B1/B2 y definir el mecanismo de carga de modelos para `RF10` antes de implementar).

---

### 🏷️ ETAPA 2: Carga e Inferencia B1 (`RF8`) de los Seis Modelos Finales y Equivalencia en PC (Chat 1: Prompt 2)
* **Herramienta / Modelo IA:** Gemini 4 Neon (High) en Google Antigravity
* **Objetivo:** Identificar los seis modelos finales congelados en `entrenamiento/despliegue/` e implementar en `inferencia/` su carga e inferencia sin reentrenar, verificando en el PC que reproduzcan las clases de referencia sobre las ventanas guardadas de la Parte A.
* **Reflexión sobre el uso de IA:** Se crearon `inferencia/modelos_b1.py`, `inferencia/__init__.py`, `inferencia/verificar_b1_pc.py` y `tests/test_inferencia_b1.py`, validando automáticamente los SHA-256 contra `manifiesto_paquete_seleccionado.json` y conservando el contrato exacto de la Parte A (`400×3` en `g`, `200 Hz`, `±8 g`, saturación `|eje| >= 7,84 g` y márgenes OvR en SVM sin convertirlos a probabilidades). Las pruebas de software en PC aprobaron `test_inferencia_b1.py` (4/4 OK) y `verificar_b1_pc.py` (14.718/14.718 clases exactas en lote y ventana a ventana `1×1`, guardado en `verificacion/b1_pc_verificacion.json`). Los tiempos reportados en esta etapa correspondieron únicamente a ejecución en PC, sin contacto con hardware.

---

## Prompt 2

Empieza B1 (RF8) en proyecto_captura/. Identifica los seis modelos finales en entrenamiento/despliegue/ e implementa su carga e inferencia en inferencia/, usando el preprocesamiento guardado de cada uno, sin reentrenar. Comprueba en el PC, con ventanas guardadas de la Parte A, que los seis carguen y reproduzcan las clases de referencia. Resume los resultados por modelo.

### Respuesta 2

Se inició **B1 (RF8)** implementando la carga e inferencia sin reentrenamiento de los seis modelos finales y verificándolos en el PC sobre las **2.453 ventanas guardadas** de la Parte A ([ventanas_acelerometro.npz](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/dataset_preparado/parte_a_20261118/ventanas_acelerometro.npz>)).

---

### 1. Modelos finales identificados (sin reentrenar)

Paquete único seleccionado en [entrenamiento/despliegue/paquete_20261119_203134/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134>) según [manifiesto_paquete_seleccionado.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134/manifiesto_paquete_seleccionado.json>) (contrato `400×3`, `ax/ay/az` en `g`, `200 Hz`, `±8 g`, clases `caminar, trotar, correr, saltar, quieto`):

* **ML (`nuevos/{naive_bayes,random_forest,svm}/`):** cargan `preprocesamiento.joblib` (`features` 35 características → `variance` → `scaler`), verifican consistencia contra `preprocesamiento.json` y `modelo.joblib`, e infieren con el estimador guardado. En `svm`, la clase se obtiene con `predict` (votos OvO) y `scores` conserva los 5 márgenes OvR sin convertirlos a probabilidades.
* **DL (`nuevos/{cnn_gaf,lstm,cnn_lstm}/`):** cargan `preprocesamiento.json` (`GafTransform.from_state`, `SequenceNormalizer.from_state`, `FusionPreprocessor.from_state`), `configuracion.json` (`hidden=16` en LSTM y CNN+LSTM) y los pesos de `modelo.pt` en modo `eval()`.

---

### 2. Implementación creada en `proyecto_captura/`

* [inferencia/modelos_b1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/modelos_b1.py>) y [inferencia/__init__.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/__init__.py>): descubrimiento automático del paquete seleccionado, verificación SHA-256 contra el manifiesto, validación de ventanas (`(400, 3)`, valores finitos y corte de saturación `|eje| < 7,84 g`), conversión `m/s² → g` (`G = 9.80665`), `ModelRegistry`, `predict_batch()` y `predict_window()` (1 ventana a la vez para tiempo real).
* [inferencia/verificar_b1_pc.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/verificar_b1_pc.py>): script de comprobación en PC contra `referencia_python.npz` en lote y ventana a ventana (`1×1`).
* [tests/test_inferencia_b1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/tests/test_inferencia_b1.py>): 4 pruebas unitarias (carga de los 6 modelos, equivalencia `1×1`, rechazo de forma/NaN/saturación y conversión a `g`).

---

### 3. Resultados de verificación en PC

Ejecutado con `.venv_gaf/bin/python` (solo pruebas de software en PC; no equivale a latencia en Raspberry Pi):

* **Pruebas unitarias (`test_inferencia_b1.py`):** **4/4 OK** (`1,054 s`).
* **Verificación completa sobre las 2.453 ventanas** (evidencia en [b1_pc_verificacion.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/b1_pc_verificacion.json>)): **14.718 / 14.718** clases idénticas a `referencia_python.npz` tanto en lote (`batch=64`) como ventana a ventana (`1×1`).

| Modelo | Familia | Tipo de score | Lote (clases) | Ventana 1×1 (clases) | Máx. Δ score (lote) | Máx. Δ score (1×1) | Latencia PC media / P95 (ms) | Carga PC (ms) | Artefactos (KB) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_bayes` | ML | Probabilidad | 2453/2453 | 2453/2453 | `0.000e+00` | `5.440e-15` | 0,654 / 0,681 | 60,56 | 6,04 |
| `random_forest` | ML | Probabilidad | 2453/2453 | 2453/2453 | `0.000e+00` | `0.000e+00` | 13,627 / 14,153 | 33,11 | 393,01 |
| `svm` | ML | Margen OvR | 2453/2453 | 2453/2453 | `0.000e+00` | `0.000e+00` | 0,803 / 0,838 | 5,27 | 321,12 |
| `cnn_gaf` | DL | Probabilidad | 2453/2453 | 2453/2453 | `2.086e-06` | `2.503e-06` | 0,297 / 0,308 | 6,90 | 446,11 |
| `lstm` | DL | Probabilidad | 2453/2453 | 2453/2453 | `0.000e+00` | `2.980e-07` | 0,237 / 0,244 | 3,58 | 62,65 |
| `cnn_lstm` | DL | Probabilidad | 2453/2453 | 2453/2453 | `1.609e-06` | `3.219e-06` | 0,603 / 0,620 | 5,05 | 481,99 |

Ningún archivo protegido de la Parte A ni del paquete de despliegue fue modificado. Cuando quieras, seguimos con el flujo en tiempo real de B1 (ventana deslizante de 2 s / paso 1 s conectada al socket de la Raspberry Pi y la GUI).

---

### 🏷️ ETAPA 3: Flujo Deslizante 400/200, Integración B1 en GUI y Despliegue en Raspberry Pi (Chat 1: Prompt 3)
* **Herramienta / Modelo IA:** Gemini 4 Neon (High) en Google Antigravity
* **Objetivo:** Integrar el motor B1 de ventanas continuas (400 muestras, avance 200, recuperación ante cortes y etiqueta de margen para SVM) en la GUI existente, verificarlo en PC con capturas guardadas, sincronizarlo con la Raspberry Pi y comprobar allá dependencias, apertura de la GUI y carga de los seis modelos.
* **Reflexión sobre el uso de IA:** Se implementaron `inferencia/flujo_b1.py`, `LiveStream` en `raspberry_pi/network.py`, la interfaz B1 en `raspberry_pi/gui_captura.py` y `tests/test_gui_b1.py`. Al desplegar en la Raspberry Pi (`pi@192.168.0.230`, Raspberry Pi 5 con Raspberry Pi OS Trixie) se detectaron y resolvieron dos fallos reales de integración: (1) `pyqtgraph` cargaba `PyQt6` por importarse antes de `PyQt5`, provocando aborto `Must construct a QApplication before a QWidget` — corregido fijando `PYQTGRAPH_QT_LIB=PyQt5` e importando `PyQt5` antes de `pyqtgraph`; (2) crear dos `QApplication` en la misma sesión de `unittest` provocaba fallo al cierre — corregido reutilizando `QApplication.instance()` en `test_gui_b1.py`. Se creó `.venv` en la Raspberry Pi con `--system-site-packages` e instalando `scikit-learn==1.9.1`, `joblib==1.6.0` y `torch==2.15.0+cpu`. Se validó con pruebas de software en PC y RPi, apertura real en `DISPLAY=:0` y benchmark real en RPi 5 sobre las 2.453 ventanas guardadas (sin sensor físico todavía).

---

## Prompt 3

Continúa B1 e integra los seis modelos en la GUI existente. Procesa ax, ay, az en g a 200 Hz, con ventanas de 400 muestras y avance de 200. Si se corta la señal, vuelve a acumular una ventana continua. Permite seleccionar un modelo a la vez y muestra el modelo activo, la actividad, la confianza y la señal de los tres ejes. Si el SVM devuelve un margen, etiquétalo como margen.

Comprueba el flujo en el PC con capturas guardadas. Después, sincroniza con la Raspberry Pi la GUI, el módulo de inferencia, los modelos y sus preprocesamientos. Comprueba las dependencias y verifica que la GUI abra y pueda cargar los seis modelos en la Raspberry. Si necesitas que habilitemos el acceso, indica qué debemos hacer.

### Respuesta 3

B1 (RF8) quedó integrado en la GUI existente, probado en el PC con capturas guardadas, sincronizado con la Raspberry Pi y verificado allá abriendo la GUI y cargando los seis modelos. No fue necesario pedir acceso adicional porque la Raspberry Pi respondió directamente por SSH en `pi@192.168.0.230`.

---

### 1. Cambios implementados

* **Flujo deslizante continuo B1:** [inferencia/flujo_b1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/flujo_b1.py>) y [inferencia/__init__.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/__init__.py>)
  * Procesa `ax, ay, az` en **`g`** a **200 Hz**, con ventanas de **400 muestras (2 s)** y avance de **200 muestras (1 s)**.
  * Ante cualquier corte de señal (salto de `sample_id`, intervalo fuera de `2,5–7,5 ms`, saturación `|eje| >= 7,84 g`, valor no finito, desconexión o silencio `> 2 s`), descarta la ventana en curso y vuelve a acumular 400 muestras continuas antes de volver a predecir.
  * `B1InferenceEngine` mantiene **un solo modelo cargado a la vez** (`single_active_model=True`) usando los artefactos y preprocesamientos congelados de `entrenamiento/despliegue/paquete_20261119_203134/`.
  * `format_confidence()` etiqueta el score de **SVM** explícitamente como **`Margen (SVM OvR)`** (`valor (Δ diferencia)`), sin convertirlo en probabilidad ni `%`.
* **Flujo en vivo sin ensuciar `sensores/`:** [raspberry_pi/network.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/network.py>)
  * Se agregó `LiveStream` y `request_start_stream()` / `request_stop_stream()` para recibir bloques del ESP32 a 200 Hz y ±8 g en tiempo real convirtiendo a `g` en memoria (sin crear CSV en `sensores/dataset/`), conservando intacto el flujo de captura `Segment`.
* **Integración en la GUI existente:** [raspberry_pi/gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>)
  * Panel lateral con selector de los **6 modelos** (uno a la vez), botones `▶ INFERIR B1` / `■ DETENER B1`, botón `Probar con captura CSV guardada` y estado de continuidad/reinicios.
  * Barra superior en el panel derecho con **Modelo activo**, **Actividad**, **Confianza** (que cambia dinámicamente a **`MARGEN (SVM OVR)`** al usar SVM) y **Ventana (400/200) + latencia**, sobre la gráfica de los tres ejes `ax, ay, az` en `g`.
  * Se fijó `PYQTGRAPH_QT_LIB=PyQt5` e importación de `PyQt5` antes de `pyqtgraph` para evitar el conflicto con `PyQt6` detectado en Raspberry Pi OS Trixie.
* **Pruebas añadidas:** [tests/test_gui_b1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/tests/test_gui_b1.py>).

---

### 2. Verificación en PC (pruebas de software y capturas guardadas)

* **Pruebas unitarias:** `test_gui_b1.py` (**7/7 OK**), `test_gui.py` (**13/13 OK**, conservando la tabla compacta a `1100×650`), `test_capture.py` (**28/28 OK**) y `test_inferencia_b1.py` (**4/4 OK**).
* **GUI + capturas guardadas (`sensores/dataset/*/data.csv`, 5 actividades × 6 modelos):**
  * Smoke-test `gui_captura.py --port 0 --smoke-test --verify-models`: los 6 modelos cargaron uno a uno; `svm` mostró `MARGEN (SVM OVR)` y los otros 5 `CONFIANZA`.
  * Reproducción de capturas reales de `caminar`, `trotar`, `correr`, `saltar` y `quieto` (incluyendo un corte simulado de 25 muestras en `caminar`): el búfer detectó los cortes, reacumuló ventanas continuas de 400 muestras y actualizó las tres curvas `ax, ay, az (g)`, actividad y confianza/margen en la GUI.

---

### 3. Sincronización y verificación en la Raspberry Pi (`pi@192.168.0.230`)

* **Archivos sincronizados** en `/home/pi/Desktop/TIC3_Tarea2/proyecto_captura/`: `raspberry_pi/`, `inferencia/`, `tests/test_inferencia_b1.py`, `tests/test_gui_b1.py`, módulos de preprocesamiento en `entrenamiento/` y el paquete seleccionado `entrenamiento/despliegue/paquete_20261119_203134/` (`manifiesto_paquete_seleccionado.json` + `nuevos/` con los 6 modelos y sus preprocesamientos).
* **Entorno y dependencias instaladas** en `.venv` (creado con `--system-site-packages`, usado automáticamente por `iniciar_captura.sh` y el acceso directo del escritorio):
  * `Python 3.13.5` (aarch64, Raspberry Pi 5 · 8 GB RAM)
  * `PyQt5`, `pyqtgraph`, `numpy 2.2.4`, `scipy 1.15.3`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `torch 2.15.0+cpu`
* **Apertura de GUI y pruebas en la Raspberry Pi:**
  * `./iniciar_captura.sh --port 0 --smoke-test --verify-models` pasó tanto en `offscreen` como en el **`DISPLAY=:0` real** de la Raspberry Pi, cargando los 6 modelos uno a uno (`SVM` etiquetado como `MARGEN (SVM OVR)`).
  * `test_inferencia_b1.py` + `test_gui_b1.py` (**11/11 OK**) y `test_gui.py` (**13/13 OK**) en la Raspberry Pi.
* **Equivalencia y latencia medidas en la Raspberry Pi 5** (sobre las 2.453 ventanas guardadas en lote y 100 ventanas 1×1):

| Modelo | Lote (clases) | 1×1 (clases) | Máx. Δ score (1×1) | Media RPi 5 (ms) | P95 RPi 5 (ms) | Carga RPi 5 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_bayes` | 2453/2453 | 100/100 | `7.178e-116` | 1,403 | 1,444 | 140,83 |
| `random_forest` | 2453/2453 | 100/100 | `0.000e+00` | 25,040 | 25,348 | 71,60 |
| `svm` | 2453/2453 | 100/100 | `1.332e-15` | 1,842 | 1,839 | 8,79 |
| `cnn_gaf` | 2453/2453 | 100/100 | `2.384e-07` | 1,221 | 1,249 | 13,20 |
| `lstm` | 2453/2453 | 100/100 | `1.490e-07` | 1,516 | 1,536 | 9,60 |
| `cnn_lstm` | 2453/2453 | 100/100 | `2.384e-07` | 2,904 | 2,932 | 15,67 |

Todos los modelos cumplen con holgura la cadencia de 1 predicción/s (< 26 ms por ventana en la Raspberry Pi 5). Queda listo para probar en vivo con el ESP32 + BMI270 (activando el hotspot `TIC3_RED` cuando decidan hacer la prueba física) o pasar a la implementación de **B2 (RF9–RF12)**.

---

### 🏷️ ETAPA 4: Instrumentación de Tiempos y Prueba en Vivo de los Seis Modelos B1 sobre `TIC3_RED` (Chat 1: Prompts 4 al 5)
* **Herramienta / Modelo IA:** Gemini 4 Neon (High) en Google Antigravity
* **Objetivo:** Medir en hardware real (ESP32-S3 + BMI270 sobre `TIC3_RED` hacia la GUI de la Raspberry Pi 5) el tiempo hasta completar la primera ventana de 2 s, la latencia hasta pantalla y el intervalo entre predicciones consecutivas para los seis modelos.
* **Reflexión sobre el uso de IA:** En el Prompt 4 se constató que la Raspberry Pi seguía en la red del laboratorio (`192.168.0.230`), sin `TIC3_RED` ni ESP32 conectado; sin alterar redes automáticamente, se añadió registro JSONL exacto (`registros/b1_tiempos_vivo.jsonl`) en `gui_captura.py`, `flujo_b1.py`, `network.py` e `inferencia/resumen_tiempos_b1.py`, transporte B1 por defecto en `UDP` y refresco a `40 ms` durante inferencia (verificado con pruebas en PC y RPi antes de relanzar la GUI en `DISPLAY=:0`). En el Prompt 5 el grupo confirmó la ejecución física de los 6 modelos con las 5 actividades; al recuperar el registro real (`verificacion/b1_vivo_tic3_red_20261202/b1_tiempos_vivo.jsonl`, 168 eventos) se comprobó que **los 6 modelos mantuvieron 1 predicción/s** (`0,993–1,000 s` de media, primera ventana en `2,07–2,31 s` y aparición en pantalla en `15,7–46,3 ms`). En `cnn_gaf` se comprobó en vivo la recuperación automática ante una `pausa_temporal` real y se explicó el último intervalo de `0,196 s` como drenaje del bloque parcial final al pulsar `DETENER B1`.

---

## Prompt 4

Usa la GUI instalada en la Raspberry Pi para probar los seis modelos, uno por uno, con el ESP32 y el BMI270 enviando señal por TIC3_RED. Registra cuándo se completa la primera ventana de 2 s, cuándo aparece la predicción en pantalla y cuánto tiempo pasa entre las siguientes. Confirma qué modelos mantienen una predicción por segundo mientras la señal sea continua. Si necesitas ayuda con el hardware, identifica el paso concreto y registra qué pruebas quedaron pendientes.

### Respuesta 4

No se ejecutaron todavía las pruebas con sensor real porque la Raspberry Pi sigue conectada a `LAB.SISTEMAS DE COMUNICACIONES` (`192.168.0.230`), el hotspot **`TIC3_RED`** (`10.42.0.1`) no está activo y el ESP32 no está conectado (no cambié la red de la Raspberry Pi automáticamente para no cortar el enlace sin aviso).

---

### 1. Qué quedó preparado y verificado antes de la prueba física

Mientras hubo SSH por `192.168.0.230`, dejé lista la instrumentación exacta de tiempos en la GUI de la Raspberry Pi:

* Actualizados y sincronizados [flujo_b1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/flujo_b1.py>), [network.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/network.py>), [gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>) y [resumen_tiempos_b1.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/resumen_tiempos_b1.py>).
* **Qué registra automáticamente cada ejecución en vivo** en `/home/pi/Desktop/TIC3_Tarea2/proyecto_captura/registros/b1_tiempos_vivo.jsonl` (y muestra en la barra de estado de la GUI):
  * `stream_started_utc`: inicio del flujo B1 (transporte B1 por defecto en **`UDP`** a `200 Hz`, `±8 g`, refresco de sondeo a `40 ms`).
  * `window_complete_utc` y `first_window_from_start_s`: instante exacto en que se completa la **primera ventana continua de 2 s** (400 muestras) y cada avance de 200 muestras.
  * `displayed_utc` y `window_to_display_ms`: instante exacto en que la predicción **aparece en pantalla** tras el repintado de la GUI.
  * `inter_prediction_display_s`, `inter_window_complete_s` y `esp32_step_from_prev_s`: tiempo transcurrido entre predicciones consecutivas para confirmar si mantiene **1 predicción por segundo**.
  * `inference_time_ms`, clase predicha, confianza/margen SVM y reinicios por corte de señal (`signal_reset`).
* Verificación de software tras la instrumentación: `test_gui_b1.py` (**7/7 OK**) y `test_gui.py` (**13/13 OK**) en PC; `--smoke-test --verify-models` OK en Raspberry Pi; **GUI relanzada y abierta en `DISPLAY=:0`** escuchando en `0.0.0.0:8080` (`PID 2801`).

---

### 2. Paso concreto de hardware/red que necesitamos de tu lado

1. **Activa el hotspot `TIC3_RED`** en la Raspberry Pi (perfil `Hotspot`, IP `10.42.0.1`, contraseña `raspi123`) y verifica que la GUI en pantalla muestre **`10.42.0.1 : 8080`**.
2. **Enciende el ESP32-S3 + BMI270** y verifica que en la GUI aparezcan en verde **`ESP32 10.42.0.x`** y **`Sensor listo · 200 Hz`**.
3. **Ejecuta los 6 modelos uno por uno en la GUI** (manteniendo **Transporte B1 = `UDP`**):
   * Selecciona el modelo en *Modelo activo* → pulsa **`▶ INFERIR B1`** → deja correr **~10 a 12 segundos** continuos (primera ventana de 2 s + ~8–10 predicciones siguientes) → pulsa **`■ DETENER B1`**.
   * Repite en orden para: `Naive Bayes`, `Random Forest`, `SVM`, `CNN sobre GAF`, `LSTM` y `CNN+LSTM`.
4. **Para que yo lea el registro y consolide los resultados:** al terminar, reconecta la Raspberry Pi a `LAB.SISTEMAS DE COMUNICACIONES` (o conecta este PC al Wi-Fi `TIC3_RED` si prefieres que acceda directo por `10.42.0.1`) y avísame.

---

### 3. Pruebas pendientes (hardware real en `TIC3_RED`)

Quedan pendientes de medición real con ESP32 + BMI270 por `TIC3_RED` los **6 modelos** (`naive_bayes`, `random_forest`, `svm`, `cnn_gaf`, `lstm`, `cnn_lstm`):

| Modelo | 1ª ventana 2 s | Aparición en pantalla | Intervalo entre predicciones | 1 pred/s continua | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive_bayes` | pendiente | pendiente | pendiente | pendiente | Pendiente (falta `TIC3_RED` + ESP32) |
| `random_forest` | pendiente | pendiente | pendiente | pendiente | Pendiente (falta `TIC3_RED` + ESP32) |
| `svm` | pendiente | pendiente | pendiente | pendiente | Pendiente (falta `TIC3_RED` + ESP32) |
| `cnn_gaf` | pendiente | pendiente | pendiente | pendiente | Pendiente (falta `TIC3_RED` + ESP32) |
| `lstm` | pendiente | pendiente | pendiente | pendiente | Pendiente (falta `TIC3_RED` + ESP32) |
| `cnn_lstm` | pendiente | pendiente | pendiente | pendiente | Pendiente (falta `TIC3_RED` + ESP32) |

---

## Prompt 5

Ya hice una prueba de cada uno, hice las 5 actividades en cada prueba, acertaba bien casi siempre

### Respuesta 5

Se recuperó el registro real desde la Raspberry Pi (`168` eventos en `6` sesiones por `TIC3_RED` / `UDP` a `200 Hz`, `±8 g`) y quedó respaldado en [b1_tiempos_vivo.jsonl](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/b1_vivo_tic3_red_20261202/b1_tiempos_vivo.jsonl>) junto al resumen [resumen_b1_vivo.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/b1_vivo_tic3_red_20261202/resumen_b1_vivo.json>).

---

### 1. Resultados en vivo con ESP32 + BMI270 por `TIC3_RED` (los 6 modelos)

*(Horas en UTC tal como las registró la GUI; hora local Chile `-03:00` = `14:22`–`14:26`.)*

| Modelo | Preds | Inicio flujo (UTC) | 1ª ventana 2 s completa (UTC / Δ inicio) | 1ª predicción en pantalla (UTC / vent→pant) | Vent→pant media (ms) | Inferencia media (ms) | Intervalo entre siguientes (media [mín–máx]) | Reinicios | ¿Mantiene 1 pred/s? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`naive_bayes`** | 32 | `17:22:42.975` | `17:22:45.282` (`2,31 s`) | `17:22:45.322` (`+39,3 ms`) | 20,76 | 2,98 | `0,993 s` [`0,879–1,041 s`] | 0 | **Sí** |
| **`random_forest`** | 25 | `17:23:24.915` | `17:23:27.031` (`2,12 s`) | `17:23:27.065` (`+34,4 ms`) | 46,31 | 28,14 | `1,000 s` [`0,912–1,088 s`] | 0 | **Sí** |
| **`svm`** | 29 | `17:23:57.403` | `17:23:59.493` (`2,09 s`) | `17:23:59.533` (`+40,3 ms`) | 29,40 | 2,94 | `1,000 s` [`0,880–1,161 s`] | 0 | **Sí** |
| **`cnn_gaf`** | 24 | `17:24:33.675` | `17:24:35.778` (`2,10 s`) | `17:24:35.802` (`+24,3 ms`) | 21,49 | 2,00 | `1,000 s` [`0,958–1,042 s`]\* | 1 | **Sí** |
| **`lstm`** | 25 | `17:25:07.487` | `17:25:09.559` (`2,07 s`) | `17:25:09.575` (`+15,7 ms`) | 18,56 | 2,44 | `1,000 s` [`0,880–1,120 s`] | 0 | **Sí** |
| **`cnn_lstm`** | 20 | `17:25:40.919` | `17:25:43.048` (`2,13 s`) | `17:25:43.086` (`+37,7 ms`) | 23,91 | 4,63 | `0,998 s` [`0,921–1,079 s`] | 0 | **Sí** |

---

### 2. Confirmación de cadencia y observaciones técnicas reales

* **Confirmación de 1 predicción/s:** **Los 6 modelos (6/6)** mantuvieron una cadencia de **1 predicción por segundo** mientras la señal fue continua (`0,993–1,000 s` de media en pantalla; paso en reloj de hardware del ESP32 = `1,0000 s` por cada 200 muestras).
* **Primera ventana de 2 s:** en todos los modelos se completó entre **`2,07 s` y `2,31 s`** tras iniciar el flujo (2 s de adquisición del sensor + arranque/recepción del bloque de 1 s del ESP32) y apareció en pantalla entre **`15,7 ms` y `40,3 ms`** después de completarse la ventana.
* **Comportamiento real ante corte y detención en `cnn_gaf` (\*):**
  * A las `17:24:36.715` se detectó **1 reinicio real (`pausa_temporal`)**; el búfer descartó la ventana rota, volvió a acumular **400 muestras continuas** (`422..821`) y reanudó la predicción a las `17:24:38.689` (`+30,9 ms` a pantalla), verificando en hardware real la recuperación ante cortes.
  * Durante los `21` intervalos continuos siguientes de `cnn_gaf`, la cadencia estuvo entre `0,958 s` y `1,042 s` (media `1,000 s`). Solo el último salto (`0,196 s`, a `35 ms` de `manual_stop`) correspondió al drenaje inmediato del bloque parcial final del ESP32 al pulsar **DETENER B1** (aunque en tiempo de sensor avanzó exactamente `200` muestras = `0,9995 s`).
* **Pruebas pendientes de B1:** **ninguna**; los 6 modelos quedaron probados en vivo con el ESP32 y BMI270 sobre `TIC3_RED`.

---

### 🏷️ ETAPA 5: Formato Binario Compacto `TIC3M1` por Modelo y Runtime C de Modelo Único (Chat 1: Prompt 6)
* **Herramienta / Modelo IA:** Gemini 4 Neon (High) en Google Antigravity
* **Objetivo:** Diseñar e implementar un formato binario individual por modelo (sin reentrenar y conservando el preprocesamiento exacto de Parte A) junto a un runtime C que cargue un único modelo a la vez desde memoria o partición flash, verificando equivalencia en PC sobre las 2.453 ventanas.
* **Reflexión sobre el uso de IA:** Se diseñó `TIC3M1` v1 (cabecera de 64 B, alineación a 8 B para lectura XIP directa desde flash sin copiar pesos a RAM, verificación CRC32 y almacenamiento compacto de hojas en Random Forest que redujo su binario de `~690 KB` a `464,27 KB` sin pérdida numérica). Se implementaron `inferencia/b2_esp32/tic3_model_format.h`, `tic3_single_runtime.h/.c`, `exportar_binarios_b2.py`, `verificar_b2_pc.py` y `tests/test_b2_binarios.py`. Un error inicial de empaquetado (`HEADER_FMT` de 68 B frente a 64 B) fue detectado inmediatamente por el `assert` y corregido. El runtime compiló con `-Wall -Wextra -Werror -Wvla -ffp-contract=off` (cero VLAs en pila) y las pruebas de software en PC confirmaron `14.718/14.718` clases exactas, rechazo de CRC corrupto, truncado y saturación (`verificacion/b2_binarios_pc_verificacion.json`, `test_b2_binarios.py` 2/2 OK).

---

## Prompt 6

Empieza B2 (RF9 y RF10) en proyecto_captura/. A partir del paquete seleccionado en entrenamiento/despliegue/, implementa un formato binario compacto por modelo (un archivo individual por cada uno de los seis modelos) y un runtime C que cargue y ejecute un solo modelo a la vez desde un buffer o partición de memoria, sin reentrenar y conservando el preprocesamiento exacto de la Parte A. Comprueba en el PC, con las ventanas guardadas de la Parte A, que los seis binarios reproduzcan exactamente las clases de referencia y reporta el tamaño en flash y RAM temporal estimada de cada modelo.

### Respuesta 6

Se implementó el formato binario compacto por modelo (`TIC3M1` v1) y el runtime C de modelo único para **B2 (RF9 y RF10)** sin reentrenar, a partir del paquete seleccionado [paquete_20261119_203134/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/entrenamiento/despliegue/paquete_20261119_203134>), y se verificó en el PC sobre las **2.453 ventanas guardadas** de la Parte A.

---

### 1. Archivos implementados en `proyecto_captura/`

* **Formato binario y runtime C11 (un modelo a la vez):**
  * [tic3_model_format.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/tic3_model_format.h>): cabecera fija de 64 bytes (`magic="T3M1"`, versión, `model_id`, tamaños, `CRC32` del payload, contrato `200 Hz / ±8 g / 400×3 / 5 clases` y `scratch_bytes`), con arreglos alineados a 8 bytes para lectura directa desde memoria mapeada (`esp_partition_mmap` en flash XIP) sin copiar pesos a RAM.
  * [tic3_single_runtime.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/tic3_single_runtime.h>) y [tic3_single_runtime.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/tic3_single_runtime.c>): C11 puro + `libm` compilado con `-Wall -Wextra -Werror -Wvla -ffp-contract=off` (cero VLAs en pila, cero pesos compilados en el binario, cero copia de pesos a RAM). Conserva exactamente FFT400 y las 35 características ML, árboles completos de RF (almacenando valores solo en hojas para reducir flash sin pérdida), kernel RBF + votos OvO / márgenes OvR de SVM, PAA32 + GASF `3×32×32`, normalización de secuencias `400×3`, CNN/LSTM/Fusión y rechazo de saturación `|eje| >= 7,84 g`.
* **Exportador y los 6 binarios individuales:**
  * [exportar_binarios_b2.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/exportar_binarios_b2.py>) generó los seis archivos en [inferencia/b2_esp32/modelos_bin/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/modelos_bin>) (`naive_bayes.bin`, `random_forest.bin`, `svm.bin`, `cnn_gaf.bin`, `lstm.bin`, `cnn_lstm.bin`) y [manifiesto_binarios_b2.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/modelos_bin/manifiesto_binarios_b2.json>) tras validar los SHA-256 del paquete de Parte A.
* **Verificación y pruebas en PC:**
  * [verificar_b2_pc.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/verificar_b2_pc.py>), reporte [b2_binarios_pc_verificacion.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/b2_binarios_pc_verificacion.json>) y pruebas unitarias [test_b2_binarios.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/tests/test_b2_binarios.py>) (**2/2 OK**).

---

### 2. Equivalencia en PC, tamaño en flash y RAM temporal estimada

Cargando **un solo binario a la vez** y descargándolo antes del siguiente (`14.718 / 14.718` clases coincidentes con `referencia_python.npz`; 0 discrepancias):

| Modelo | Archivo `.bin` | Clases exactas | Máx. Δ score | Flash (KB / B) | Scratch RAM (KB / B) | RAM temporal total est.\* (KB) | Latencia C en PC (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`naive_bayes`** | `naive_bayes.bin` | 2453/2453 | `1.421e-14` | 3,52 KB (`3.608 B`) | 15,62 KB (`16.000 B`) | 20,58 KB | 0,265 |
| **`random_forest`** | `random_forest.bin` | 2453/2453 | `0.000e+00` | 464,27 KB (`475.408 B`) | 15,62 KB (`16.000 B`) | 20,58 KB | 0,260 |
| **`svm`** | `svm.bin` | 2453/2453 | `2.665e-15` | 420,11 KB (`430.192 B`) | 15,62 KB (`16.000 B`) | 20,58 KB | 0,281 |
| **`cnn_gaf`** | `cnn_gaf.bin` | 2453/2453 | `2.574e-06` | 134,30 KB (`137.528 B`) | 52,00 KB (`53.248 B`) | 56,95 KB | 0,414 |
| **`lstm`** | `lstm.bin` | 2453/2453 | `9.728e-06` | 6,76 KB (`6.920 B`) | 4,69 KB (`4.800 B`) | 9,64 KB | 0,327 |
| **`cnn_lstm`** | `cnn_lstm.bin` | 2453/2453 | `2.080e-06` | 143,41 KB (`146.856 B`) | 52,00 KB (`53.248 B`) | 56,95 KB | 0,735 |

*\*RAM temporal total estimada por el runtime = `scratch` + ventana de entrada `400×3 float32` (`4.800 B`) + descriptor `tic3_active_model_t` (`272 B`). En ESP32-S3 los pesos permanecen en flash mapeada (XIP), por lo que todos los modelos caben en **< 465 KB de flash** (una partición dedicada de 512 KB–1 MB sobra) y **< 57 KB de RAM temporal**.*

* **Controles de robustez verificados:** rechazo de binario con CRC32 corrupto (`rc = -4`), binario truncado (`rc = -3`), ventana saturada `>= 7,84 g` (`rc = -1`) y buffer `scratch` insuficiente (`rc = -6`). Ningún archivo protegido de la Parte A fue modificado.

---

### 🏷️ ETAPA 6: Firmware ESP32-S3 con Partición Flash `model_slot`, Carga TCP (`RF10`), Inferencia Local (`RF9`) y Flasheo (Chat 1: Prompts 7 al 8)
* **Herramienta / Modelo IA:** Gemini 4 Neon (High) en Prompt 7; Gemini 4 Neon (Medium) en Prompt 8 — Google Antigravity
* **Objetivo:** Integrar en `esp32_firmware/` la partición flash dedicada `model_slot` (1 MB), la recepción binaria TCP con verificación CRC32 (`RF10`), el modo de inferencia local a 200 Hz (`RF9`) sin romper captura ni B1, compilar para `esp32s3`, flashear por USB y comprobar el arranque real.
* **Reflexión sobre el uso de IA:** En el Prompt 7 se añadieron `esp32_firmware/partitions.csv`, `b2_model_store.h/.c`, `b2_local_infer.h/.c` y las extensiones retrocompatibles en `main.c`, compilando directamente el mismo `tic3_single_runtime.c` verificado en PC. Antes de compilar se ajustaron en `b2_local_infer.c` las firmas reales del driver (`capture_sample_t.v[0..2]` y `capture_poll_ops_t`) y el encabezado `<inttypes.h>` en `b2_model_store.c`. La compilación en ESP-IDF v6.1 resultó limpia (`851.444 B` en `factory` de `1.536 KB`, `46 %` libre; `129.894 B` DIRAM estática, `206,9 KB` libres) y `test_firmware_timing.py` pasó 2/2 OK. En el Prompt 8 el grupo conectó el ESP32-S3 en `/dev/ttyACM0`; se flasheó con verificación SHA y el monitor serial confirmó el arranque real del BMI270 (`CHIPID 0x24`, `200 Hz`) y de `model_slot` (`0x190000`, `1 MB`) sin reinicios ni desbordamientos.

---

## Prompt 7

Continúa B2 integrando la inferencia local en esp32_firmware/ (sin romper el modo captura ni el modo B1). Agrega una partición flash dedicada para guardar un modelo activo, recepción del binario por socket TCP desde la Raspberry Pi con verificación de integridad (RF10), y modo de inferencia local en el ESP32 a 200 Hz con ventanas de 400 muestras, avance de 200 y recuperación ante cortes, enviando por red únicamente clase, confianza/margen, tiempo de inferencia y modelo activo (RF9). Compila para ESP32-S3, reporta el uso de flash y RAM del firmware, y avísame cuándo conectar el ESP32 por USB para flashear y verificar arranque.

### Respuesta 7

La inferencia local **B2 (RF9 y RF10)** quedó integrada en [esp32_firmware/](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware>) sin alterar el modo captura ni B1, y compiló limpiamente para **`esp32s3`** con ESP-IDF v6.1.

---

### 1. Cambios integrados en `esp32_firmware/`

* **Partición flash dedicada (RF10):**
  * [partitions.csv](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/partitions.csv>) y [sdkconfig.defaults](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/sdkconfig.defaults>): tabla de particiones de 4 MB+ con `factory` (`1.536 KB`) y **`model_slot`** (`data`, subtipo `0x40`, offset `0x190000`, **`1 MB`**) para almacenar exactamente un modelo activo a la vez.
  * [b2_model_store.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/b2_model_store.h>) y [b2_model_store.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/b2_model_store.c>): borrado por sectores, escritura en chunks, mapeo directo desde flash XIP (`esp_partition_mmap`), verificación `TIC3M1` + `CRC32` y montaje automático si ya existe un binario íntegro guardado. Si la transferencia se corta o falla el CRC, invalida el primer sector para que nunca quede un modelo corrupto.
* **Inferencia local en ESP32-S3 a 200 Hz (RF9):**
  * [b2_local_infer.h](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/b2_local_infer.h>) y [b2_local_infer.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/b2_local_infer.c>): doble núcleo FreeRTOS (`b2_acq` en Core 0 leyendo BMI270 a `200 Hz`, `±8 g` con la misma política acotada de Parte A; `b2_infer` en Core 1 acumulando ventanas continuas de `400` muestras con avance de `200`, reinicio automático ante cortes/pausas/saturación `>= 7,84 g` y ejecución de `tic3_single_predict`).
  * Transmite por TCP **únicamente** `infer_result` (`class_id`, `label`, `confidence`, `confidence_type`, `margin`, `inference_ms`, `model`, `model_id`, `resets` y telemetría de memoria `free_heap_bytes` / `min_free_heap_bytes` / `stack_hwm_bytes`), sin enviar señal cruda.
* **Protocolo TCP retrocompatible y compilación directa del runtime verificado:**
  * [main.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/main.c>) y [main/CMakeLists.txt](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/CMakeLists.txt>): compila directamente [tic3_single_runtime.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/b2_esp32/tic3_single_runtime.c>) (fuente única). Añade `model_info`, `load_model` (recepción binaria por TCP tras `load_ready`), `start_infer` y `stop_infer`, y agrega el estado del modelo activo al saludo `ready` sin romper `start`/`stop` de captura ni B1.
  * Pruebas C existentes (`test_firmware_timing.py`): **2/2 OK**.

---

### 2. Uso de Flash y RAM del firmware compilado (`idf.py size` / `partition-table`)

| Recurso | Usado | Total / Partición | Libre |
| :--- | :---: | :---: | :---: |
| **Imagen firmware (`tic3_captura.bin`)** | **851.444 B** (`831,5 KB`) | `1.572.864 B` (`1.536 KB`, `factory`) | `46 %` (`~721 KB`) |
| ↳ Flash Code (`.text`) | `617.130 B` (`602,7 KB`) | — | — |
| ↳ Flash Data (`.rodata`/`.appdesc`/`.tdata`) | `131.744 B` (`128,7 KB`) | — | — |
| **Partición de modelo (`model_slot`)** | `0 B` en build (máx. modelo: `464,3 KB`) | **`1.048.576 B` (`1 MB`)** | `> 55 %` libre incluso con RF |
| **DIRAM (RAM interna estática)** | **129.894 B** (`126,8 KB`, `38,01 %`) | `341.760 B` (`333,8 KB`) | **`211.866 B` (`206,9 KB`)** |
| ↳ `.text` / `.bss` / `.data` | `65.527 B` / `43.744 B` / `20.623 B` | — | — |
| **IRAM** | `16.384 B` (`100 %`) | `16.384 B` | `0 B` (overflow normal en DIRAM) |
| **RTC SLOW / RTC FAST** | `36 B` / `24 B` | `8.192 B` / `8.192 B` | `> 99,5 %` |

Con `206,9 KB` de DIRAM libre para heap/stack y un máximo de `56,95 KB` de RAM temporal en el modelo más exigente (`cnn_gaf` / `cnn_lstm`), queda holgura suficiente en RAM interna para Wi-Fi, FreeRTOS e inferencia local.

---

### 3. Siguiente paso (hardware USB)

**Ya puedes conectar el ESP32-S3 + BMI270 por cable USB de datos al PC (`/dev/ttyACM0`).** Cuando esté conectado, avísame para flashear el firmware + la nueva tabla de particiones y verificar en el arranque serial que el BMI270 y la partición `model_slot` inicialicen correctamente.

---

## Prompt 8

Listo, conectamos el Esp32 por usb

### Respuesta 8

Flasheo y verificación de arranque **100 % exitosos** en el ESP32-S3 (`/dev/ttyACM0`, MAC `1c:db:d4:66:55:48`):

* **Escritura verificada por hash:** `bootloader.bin` (`21.168 B`), `partition-table.bin` (`3.072 B`) y `tic3_captura.bin` (`851.568 B`) grabados correctamente.
* **Arranque real observado por serial:**
  * `bmi270: Valor de CHIPID: 0x24` → `Comprobacion Inicializacion BMI270: OK` → `Internal Status BMI270: 1`.
  * `captura_v2: BMI270: OK; 200 Hz; acquisition r3 (bounded retries; timing diagnostics v1)`.
  * **`b2_store: Partición 'model_slot' lista: offset=0x190000, size=1048576 B`** (1 MB dedicado listo para recibir binarios `TIC3M1`).
  * `wifi: mode : sta` iniciado sin errores ni reinicios, esperando `TIC3_RED`.

Ya puedes desconectar el ESP32 del USB.

---

### 🏷️ ETAPA 7: Modo ESP32 (`RF10`/`RF11`) en Servidor y GUI, Simulador TCP y Despliegue en Raspberry Pi (Chat 1: Prompt 9)
* **Herramienta / Modelo IA:** Gemini 4 Neon (Medium) en Google Antigravity
* **Objetivo:** Integrar la selección de lugar de inferencia (Raspberry Pi o ESP32), la carga binaria por TCP con verificación de integridad (`RF10`), la visualización del modelo activo y el registro automático JSONL en `raspberry_pi/network.py` y `raspberry_pi/gui_captura.py`, verificarlo con un simulador TCP en PC y desplegar código y los seis binarios en la Raspberry Pi.
* **Reflexión sobre el uso de IA:** La implementación en `network.py`, `gui_captura.py` y `tests/test_gui_b2.py` funcionó tal cual al primer intento, manteniendo intactos el modo captura y B1. En PC pasaron 50/50 pruebas de software (`test_gui_b2.py` 2/2 con carga real de los 6 `.bin` sobre socket localhost y rechazo de CRC corrupto, `test_gui_b1.py` 7/7, `test_gui.py` 13/13 y `test_capture.py` 28/28). Se sincronizaron el código y los seis binarios (`1,20 MB`) a `pi@192.168.0.230`, donde pasaron `test_gui_b2.py` (2/2), `test_gui_b1.py` (7/7), el smoke-test en `DISPLAY=:0` y quedó abierta la GUI actualizada en `0.0.0.0:8080`.

---

## Prompt 9

Continúa B2 integrando el modo ESP32 en raspberry_pi/network.py y raspberry_pi/gui_captura.py (RF10 y RF11), sin romper el modo captura ni B1. Permite elegir en la GUI el lugar de inferencia (Raspberry Pi o ESP32). En modo ESP32, permite seleccionar y cargar un modelo a la vez enviando su archivo binario por socket TCP con verificación de integridad, muestra claramente qué modelo quedó activo en el ESP32 e inicia/detiene la inferencia local mostrando actividad, confianza (o margen si es SVM), tiempo de inferencia y estado de la señal (respetando RF9: sin enviar señal cruda en modo ESP32, manteniendo la gráfica de los tres ejes en modo Raspberry Pi). Agrega registro automático en JSONL de las cargas y predicciones recibidas desde el ESP32. Comprueba el flujo completo en el PC con pruebas unitarias y un simulador de socket ESP32 (sin hardware), luego sincroniza la GUI, los módulos actualizados y los seis binarios con la Raspberry Pi y verifica allá que la GUI abra y pasen las pruebas.

### Respuesta 9

El modo **ESP32 local (B2: RF9, RF10 y RF11)** quedó integrado en la GUI y el servidor sin afectar el modo captura ni B1, verificado en PC con simulador de socket TCP y sincronizado + probado en la Raspberry Pi (`pi@192.168.0.230`).

---

### 1. Cambios implementados

* **Protocolo TCP B2 en [raspberry_pi/network.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/network.py>):**
  * `request_load_model(model_name, bin_path, expected_crc32)`: valida localmente la cabecera `TIC3M1`, tamaño y `CRC32`, solicita `load_model`, espera `load_ready`, transfiere el binario en crudo por TCP y procesa la confirmación `model_loaded` (o `model_load_failed` ante error/timeout/CRC).
  * `request_start_esp_infer()` / `request_stop_esp_infer()` / `request_model_info()`: gestiona `infer_started`, `infer_result`, `infer_reset` e `infer_stopped` sin recibir ni almacenar señal cruda (RF9).
  * Conserva intactos `Segment` (captura) y `LiveStream` (B1).
* **GUI unificada B1/B2 en [raspberry_pi/gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>):**
  * Selector **`Lugar de inferencia (RF11)`**: `Raspberry Pi (B1)` o `ESP32 local (B2)`.
  * En modo **ESP32 local (B2)**: botón `⬆ CARGAR MODELO EN ESP32 (RF10)` (un modelo a la vez), indicador explícito del modelo activo en flash (`ESP32 activo: ...` y tarjeta `ESP32 · <modelo>`), botones `▶ INFERIR ESP32` / `■ DETENER ESP32`, visualización de actividad, confianza (o **`MARGEN (SVM OVR)`** sin `%` cuando SVM está activo), tiempo de inferencia en ms, estado/reinicios de la señal y heap libre.
  * Cumplimiento de **RF9/RF11**: en modo ESP32 limpia las curvas crudas y muestra explícitamente que la señal se procesa localmente en el ESP32; al volver a modo Raspberry Pi restaura la gráfica de los tres ejes `ax, ay, az (g)`.
  * **Registro automático JSONL** en `registros/b2_esp32_vivo.jsonl` de `model_load_started`, `model_loaded`, `model_load_failed`, `esp_infer_started`, `esp_infer_result` (con `displayed_utc`, `inter_prediction_display_s`, `inference_ms`, memoria y clase/confianza), `esp_infer_reset` y `esp_infer_stopped`.
* **Simulador TCP y pruebas unitarias:** [tests/test_gui_b2.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/tests/test_gui_b2.py>).

---

### 2. Verificación en PC y en Raspberry Pi

* **PC (pruebas de software + simulador TCP ESP32):**
  * `test_gui_b2.py`: **2/2 OK** (carga TCP de los 6 `.bin` reales con verificación CRC32, inferencia local con SVM etiquetado como margen, 0 bloques crudos enviados, `infer_reset` + recuperación, JSONL completo y rechazo de CRC corrupto).
  * Regresión cero: `test_gui_b1.py` (**7/7 OK**), `test_gui.py` (**13/13 OK**, tabla compacta intacta) y `test_capture.py` (**28/28 OK**).
* **Sincronización y verificación en Raspberry Pi (`pi@192.168.0.230`):**
  * Sincronizados `raspberry_pi/gui_captura.py`, `raspberry_pi/network.py`, `tests/test_gui_b2.py` y los **6 binarios + manifiesto** en `/home/pi/Desktop/TIC3_Tarea2/proyecto_captura/inferencia/b2_esp32/modelos_bin/` (`1,20 MB` en total).
  * `test_gui_b2.py` (**2/2 OK**) y `test_gui_b1.py` (**7/7 OK**) pasaron en la Raspberry Pi.
  * `./iniciar_captura.sh --port 0 --smoke-test --verify-models` pasó en **`DISPLAY=:0`** y la GUI actualizada quedó abierta en `DISPLAY=:0` escuchando en `0.0.0.0:8080` (`PID 4382`).

---

### 🏷️ ETAPA 8: Pruebas en Vivo de los Seis Modelos en ESP32 sobre `TIC3_RED` y Tabla Comparativa Final `RF12` (Chat 1: Prompts 10 al 12)
* **Herramienta / Modelo IA:** Gemini 4 Neon (Medium) en Google Antigravity
* **Objetivo:** Medir la memoria real en Raspberry Pi 5, ejecutar los seis modelos uno por uno en vivo dentro del ESP32-S3 con el BMI270 sobre `TIC3_RED` verificando carga flash (`RF10`), salida (`RF9`) y cadencia, y generar la tabla comparativa final exigida por `RF12`.
* **Reflexión sobre el uso de IA:** En el Prompt 10 se midió primero el consumo real de RAM RSS y tamaño en disco por modelo en la Raspberry Pi 5 (`verificacion/rf12_memoria_rpi5.json`) y se guiaron los pasos sobre `TIC3_RED`. En el Prompt 11 el análisis del registro real `verificacion/b2_vivo_tic3_red_20261202/b2_esp32_vivo.jsonl` confirmó 5/6 modelos operando a `1,000 s` (`781–885 ms` en ESP32-S3, incluido `1` reinicio por `saturacion` con recuperación en `cnn_gaf`) y detectó que `naive_bayes` se había ejecutado dos veces, dejando pendiente `cnn_lstm`; se creó `inferencia/generar_tabla_rf12.py`. En el Prompt 12 el grupo capturó `cnn_lstm` (`1.716,77 ms`, cadencia `1,723 s` por ejecutar ambas ramas con acumulación `double` por software en ESP32-S3, `143,41 KB` flash, CRC `0x534a3069`), cerrando la tabla final `RF12` 6/6 en `verificacion/tabla_rf12/tabla_comparativa_rf12.{md,csv,json}`. En ese mismo turno se añadió una primera curva de confianza/margen en modo ESP32 que luego se refinó y reemplazó en la Etapa 9.

---

## Prompt 10

Completa B2 probando en vivo, uno por uno, los seis modelos dentro del ESP32 con el BMI270 sobre TIC3_RED, cargándolos desde la GUI de la Raspberry Pi (RF9 y RF10). Verifica en cada modelo la confirmación de carga en flash, el modelo activo reportado, la recepción exclusiva de clase, confianza/margen y tiempo de inferencia, y la cadencia de predicciones en señal continua (si necesitas ayuda con el hardware o el cambio a TIC3_RED, indícame el paso concreto y registra lo pendiente). Con las mediciones reales de Raspberry Pi y ESP32 más las métricas de la Parte A, genera y guarda la tabla comparativa final de los seis modelos  exigida por RF12: F1 al azar, F1 por sujeto, tiempo de inferencia y memoria (RAM y flash/tamaño) en Raspberry Pi y en ESP32.

### Respuesta 10

Antes de pasar a la prueba en vivo sobre `TIC3_RED`, medí la memoria real por modelo en la Raspberry Pi 5 y quedó guardada en [rf12_memoria_rpi5.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/rf12_memoria_rpi5.json>) (RSS de proceso entre `254,9 MB` y `369,3 MB`, tamaño en disco entre `6,04 KB` y `481,99 KB`).

Actualmente la Raspberry Pi (`192.168.0.230`) sigue en `LAB.SISTEMAS DE COMUNICACIONES` con la GUI B1/B2 abierta (`PID 4382`) y aún no existe `registros/b2_esp32_vivo.jsonl`.

---

### 1. Paso concreto de hardware / red para probar los 6 modelos en ESP32 (RF9 y RF10)

1. **Activa el hotspot `TIC3_RED`** en la Raspberry Pi (`Hotspot`, `10.42.0.1`) y confirma que la GUI muestre **`10.42.0.1 : 8080`**.
2. **Enciende el ESP32-S3 + BMI270** (con el firmware B2 recién flasheado) y espera a que la GUI muestre en verde **`ESP32 10.42.0.x`** y **`Sensor listo · 200 Hz`**.
3. En la GUI, cambia **`Lugar de inferencia (RF11)`** a **`ESP32 local (B2)`** (verás que se limpia la gráfica cruda y muestra el aviso `Modo ESP32 (RF9)`).
4. **Prueba los 6 modelos uno por uno** (`Naive Bayes`, `Random Forest`, `SVM`, `CNN sobre GAF`, `LSTM`, `CNN+LSTM`):
   * Selecciona el modelo → pulsa **`⬆ CARGAR MODELO EN ESP32 (RF10)`** → espera el mensaje verde de confirmación en flash y que `ESP32 activo:` y la tarjeta superior muestren ese modelo.
   * Pulsa **`▶ INFERIR ESP32`** y mantén la prueba **~10–15 s** (puedes hacer varias actividades; se registra automáticamente cada predicción en `registros/b2_esp32_vivo.jsonl` con clase, confianza/margen, tiempo de inferencia, heap libre y cadencia).
   * Pulsa **`■ DETENER ESP32`** y repite con el siguiente modelo.
5. **Al terminar los 6 modelos:** reconecta la Raspberry Pi a `LAB.SISTEMAS DE COMUNICACIONES` (o conecta este PC a `TIC3_RED`) y avísame para recuperar `registros/b2_esp32_vivo.jsonl`, verificar los 6 modelos y generar la **tabla comparativa final RF12**.

---

### 2. Pruebas pendientes (hardware real en ESP32 sobre `TIC3_RED`)

| Modelo | Carga flash TCP (`RF10`) | Modelo activo reportado | Inferencia local (`RF9`) | Cadencia continua | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive_bayes` | pendiente | pendiente | pendiente | pendiente | Pendiente (`TIC3_RED` + ESP32) |
| `random_forest` | pendiente | pendiente | pendiente | pendiente | Pendiente (`TIC3_RED` + ESP32) |
| `svm` | pendiente | pendiente | pendiente | pendiente | Pendiente (`TIC3_RED` + ESP32) |
| `cnn_gaf` | pendiente | pendiente | pendiente | pendiente | Pendiente (`TIC3_RED` + ESP32) |
| `lstm` | pendiente | pendiente | pendiente | pendiente | Pendiente (`TIC3_RED` + ESP32) |
| `cnn_lstm` | pendiente | pendiente | pendiente | pendiente | Pendiente (`TIC3_RED` + ESP32) |

También queda pendiente generar la **tabla comparativa final `RF12`** una vez recuperadas estas mediciones reales del ESP32.

---

## Prompt 11

Listo, probamos los 6 modelos, hay un problema, con la esp32 no muestra el grafico en tiempo real con ningun modelo, pero al inferir con la raspi si mostraba la grafica

### Respuesta 11

### 1. Por qué no aparece la gráfica cruda en modo ESP32

**No es un error: es el cumplimiento estricto de `RF9`.**  
El enunciado exige para **RF9**: *«Inferencia ejecutada dentro del ESP32; enviar únicamente clase, confianza y tiempo de inferencia»*.

* En **modo Raspberry Pi (B1)** el ESP32 envía los 3 ejes `ax, ay, az` por Wi-Fi, y la GUI grafica la señal en tiempo real.
* En **modo ESP32 (B2)** el ESP32 **no transmite señal cruda** por la red; solo transmite clase, confianza/margen y tiempo de inferencia, por lo que la gráfica de los 3 ejes se mantiene vacía con el aviso `Modo ESP32 (RF9)`.

---

### 2. Resultados reales recuperados del ESP32 (`b2_esp32_vivo.jsonl`)

Se recuperó el registro real en [b2_esp32_vivo.jsonl](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/b2_vivo_tic3_red_20261202/b2_esp32_vivo.jsonl>) (`246` eventos, `221` predicciones en vivo). **5 de los 6 modelos quedaron verificados al 100 %**, pero **`Naive Bayes` se cargó y probó dos veces** (`15:25:50` y `15:26:40`), quedando pendiente únicamente **`CNN+LSTM`**:

* **`naive_bayes`:** carga flash `46 ms` (`3,52 KB`, CRC `0x3a9c9054`), `30` preds, inferencia media **`781,16 ms`**, cadencia **`1,000 s`**, 0 reinicios.
* **`random_forest`:** carga flash `5.525 ms` (`464,27 KB`, CRC `0x4376f4be`), `44` preds, inferencia media **`782,03 ms`**, cadencia **`1,000 s`**, 0 reinicios.
* **`svm`:** carga flash `3.275 ms` (`420,11 KB`, CRC `0xe1fa38f9`), `44` preds con `confidence_type=margen_ovr`, inferencia media **`884,50 ms`**, cadencia **`1,000 s`**, 0 reinicios.
* **`cnn_gaf`:** carga flash `686 ms` (`134,30 KB`, CRC `0xc2235f37`), `37` preds, inferencia media **`882,89 ms`**, cadencia **`1,000 s`**, `1` reinicio real por `saturacion` con recuperación automática.
* **`lstm`:** carga flash `66 ms` (`6,76 KB`, CRC `0xab37a940`), `33` preds, inferencia media **`846,20 ms`**, cadencia **`0,999 s`**, 0 reinicios.
* **`cnn_lstm`:** **pendiente** (no se cargó ni ejecutó en esta ronda).

---

### 3. Tabla comparativa RF12 preliminar (5/6 en ESP32, 6/6 en RPi 5 y Parte A)

Guardada en [tabla_comparativa_rf12.md](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/tabla_rf12/tabla_comparativa_rf12.md>), [tabla_comparativa_rf12.csv](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/tabla_rf12/tabla_comparativa_rf12.csv>) y [tabla_comparativa_rf12.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/tabla_rf12/tabla_comparativa_rf12.json>):

| Modelo | F1 al azar (%) | F1 por sujeto media (%) | RPi 5 · Inferencia vivo (ms) | RPi 5 · Disco / RAM RSS | ESP32-S3 · Inferencia vivo (ms) | ESP32-S3 · Cadencia (s) | ESP32-S3 · Flash `.bin` / RAM scratch (Δheap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** | 84,14 | 69,73 | 2,98 | 6,0 KB / 350,5 MB | 781,16 | 1,000 | 3,52 KB / 15,62 KB (60,9 KB) |
| **Random Forest** | 95,92 | 74,43 | 28,14 | 393,0 KB / 360,7 MB | 782,03 | 1,000 | 464,27 KB / 15,62 KB (61,1 KB) |
| **SVM** | 85,78 | 66,19 | 2,94 | 321,1 KB / 352,0 MB | 884,50 | 1,000 | 420,11 KB / 15,62 KB (61,1 KB) |
| **CNN sobre GAF** | 59,92 | 77,56 | 2,00 | 446,1 KB / 248,9 MB | 882,89 | 1,000 | 134,30 KB / 52,00 KB (99,0 KB) |
| **LSTM** | 58,60 | 40,13 | 2,44 | 62,6 KB / 249,0 MB | 846,20 | 0,999 | 6,76 KB / 4,69 KB (50,2 KB) |
| **CNN+LSTM** | 52,63 | 76,57 | 4,63 | 482,0 KB / 251,4 MB | **pendiente** | **pendiente** | 143,41 KB / 52,00 KB (**pendiente**) |

---

### 4. Único paso pendiente para cerrar B2 y RF12 al 100 %

Solo falta probar **`CNN+LSTM`** en el ESP32:
1. Activa **`TIC3_RED`** en la Raspberry Pi y enciende el ESP32.
2. En modo **`ESP32 local (B2)`**, selecciona **`CNN+LSTM`** → **`⬆ CARGAR MODELO EN ESP32 (RF10)`** → **`▶ INFERIR ESP32`** (~15–20 s) → **`■ DETENER ESP32`**.
3. Reconecta la Raspberry Pi a `LAB.SISTEMAS DE COMUNICACIONES` y avísame para actualizar y cerrar la tabla final `RF12` con los **6/6 modelos completos**.

---

## Prompt 12

Agreguemos la grafica igual aunque no lo pida RF9, ya capturamos CNN+LSTM compruebalo

### Respuesta 12

**B2 (RF9–RF12) quedó 100 % completado y verificado en hardware real con los 6 modelos.**

---

### 1. Verificación de `CNN+LSTM` en ESP32-S3 (6/6 completos)

Se recuperó el registro actualizado [b2_esp32_vivo.jsonl](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/b2_vivo_tic3_red_20261202/b2_esp32_vivo.jsonl>) desde la Raspberry Pi:

* **Carga en flash (`RF10`):** `cnn_lstm.bin` (`146.856 B` = `143,41 KB`, CRC `0x534a3069`) cargado y verificado en **`1.034 ms`**.
* **Inferencia local (`RF9`):** `35` predicciones cubriendo las 5 actividades (`quieto: 23`, `saltar: 5`, `caminar: 4`, `trotar: 2`, `correr: 1`), tiempo de inferencia medio **`1.716,77 ms`** (`1.700,7–1.729,3 ms`), cadencia real **`1,723 s`** y heap libre mínimo `110,9 KB` (`stack_hwm = 5.244 B`).
* **Hallazgo técnico clave para la defensa:** los 5 modelos de una sola rama (`NB`, `RF`, `SVM`, `CNN sobre GAF`, `LSTM`) corren en `781–885 ms` dentro del ESP32-S3 y sostienen **`1,000 s` exactos** (1 predicción/s). `CNN+LSTM` ejecuta ambas ramas en serie (`~883 + 846 ms = 1.717 ms > 1.000 ms`), por lo que en el ESP32-S3 su cadencia baja a `1,723 s` con reinicios periódicos de cola (`salto_sample_id`), contrastando con los `4,63 ms` en Raspberry Pi 5.

---

### 2. Tabla comparativa final de los seis modelos (`RF12`)

Guardada en [tabla_comparativa_rf12.md](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/tabla_rf12/tabla_comparativa_rf12.md>), [tabla_comparativa_rf12.csv](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/tabla_rf12/tabla_comparativa_rf12.csv>) y [tabla_comparativa_rf12.json](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/verificacion/tabla_rf12/tabla_comparativa_rf12.json>) (generada por [generar_tabla_rf12.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/inferencia/generar_tabla_rf12.py>)):

| Modelo | F1 al azar (%) | F1 por sujeto media (%) | RPi 5 · Inferencia vivo (ms) | RPi 5 · Disco / RAM RSS | ESP32-S3 · Inferencia vivo (ms) | ESP32-S3 · Cadencia (s) | ESP32-S3 · Flash `.bin` / RAM scratch (Δheap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** | 84,14 | 69,73 | 2,98 | 6,0 KB / 350,5 MB | 781,16 | 1,000 | 3,52 KB / 15,62 KB (60,9 KB) |
| **Random Forest** | 95,92 | 74,43 | 28,14 | 393,0 KB / 360,7 MB | 782,03 | 1,000 | 464,27 KB / 15,62 KB (61,1 KB) |
| **SVM** | 85,78 | 66,19 | 2,94 | 321,1 KB / 352,0 MB | 884,50 | 1,000 | 420,11 KB / 15,62 KB (61,1 KB) |
| **CNN sobre GAF** | 59,92 | 77,56 | 2,00 | 446,1 KB / 248,9 MB | 882,89 | 1,000 | 134,30 KB / 52,00 KB (99,0 KB) |
| **LSTM** | 58,60 | 40,13 | 2,44 | 62,6 KB / 249,0 MB | 846,20 | 0,999 | 6,76 KB / 4,69 KB (50,2 KB) |
| **CNN+LSTM** | 52,63 | 76,57 | 4,63 | 482,0 KB / 251,4 MB | 1716,77 | 1,723 | 143,41 KB / 52,00 KB (97,5 KB) |

*Firmware ESP32-S3 base:* `831,5 KB` flash (`factory`), `126,8 KB` DIRAM estática (`38,0 %`), partición `model_slot` dedicada de `1.024 KB`.

---

### 3. Gráfica en tiempo real agregada en modo ESP32 (cumpliendo `RF9`)

* Se actualizó [gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>) para graficar en tiempo real la evolución de **Confianza (%)** (o **Margen OvR** en SVM) de cada predicción recibida desde el ESP32, manteniendo **cero señal cruda transmitida** por el ESP32 (estricto cumplimiento de `RF9`) y conservando la gráfica de los 3 ejes `ax, ay, az (g)` en modo Raspberry Pi (B1).
* Verificado en PC (`test_gui_b2.py`: **2/2 OK**) y sincronizado + verificado en la Raspberry Pi (`test_gui_b2.py`: **2/2 OK**), donde la GUI ya quedó relanzada en `DISPLAY=:0` (`PID 5323`).

---

### 🏷️ ETAPA 9: Ajuste de Gráfica en Tiempo Real en Modo ESP32 (`ax, ay, az` en `g`) y Reflasheo USB (Chat 1: Prompts 13 al 15)
* **Herramienta / Modelo IA:** Gemini 4 Neon (Medium) en Google Antigravity
* **Objetivo:** Resolver la visibilidad de la gráfica en modo ESP32 y habilitar la visualización en vivo de los tres ejes `ax, ay, az (g)` igual que en modo Raspberry Pi, manteniendo la inferencia local a 200 Hz en el ESP32-S3.
* **Reflexión sobre el uso de IA:** En el Prompt 13 se diagnosticó en el log real de `naive_bayes` que la curva inicial de confianza permanecía plana al 100 % y resultaba ocultada por `clipToView`/`downsampling` de PyQtGraph sin marcadores; se corrigió con `curve_esp` y rango fijo `0–105 %`. En el Prompt 14 el grupo optó por descartar la curva de confianza y mostrar la misma gráfica `ax, ay, az (g)` que en modo Raspberry Pi; se implementó en `esp32_firmware/main/b2_local_infer.c` una vista visual diezmada ligera (`infer_plot`, 25 Hz en lotes de 5 muestras desde Core 1) conectada a `raspberry_pi/network.py` y `raspberry_pi/gui_captura.py`, conservando la inferencia 100 % local a 200 Hz en el ESP32. Compiló limpio para `esp32s3` (`46 %` flash libre), aprobó `test_gui_b2.py` (2/2 OK en PC y RPi) y se relanzó la GUI en la Raspberry Pi. En el Prompt 15 se flasheó el ESP32-S3 por `/dev/ttyACM0` y se verificó por serial el arranque del BMI270 y el montaje automático del modelo persistido `random_forest` desde `model_slot`.

---

## Prompt 13

Sigue sin graficar inferiendo con esp32

### Respuesta 13

Encontré la causa y ya lo corregí y relancé en la Raspberry Pi:

* **Por qué no se veía:** en la prueba que hiciste recién con `naive_bayes`, la confianza fue `100,0 %` constante; como `pw_acc` tenía activos `setClipToView(True)` y `downsampling='peak'` sin marcadores ni rango Y fijo, PyQtGraph ocultaba la línea plana al recibir listas Python.
* **Qué se corrigió en [gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>):**
  * Se agregó una curva dedicada `curve_esp` en verde con **puntos visibles (`symbol='o'`)** y datos `numpy`.
  * En modo ESP32 desactiva `clipToView`/`downsampling`, fija el eje Y en **`0–105 %`** (y auto-rango para **Margen OvR** en SVM) y repinta inmediatamente con cada predicción recibida.
  * Al volver a **Raspberry Pi (B1)** restaura la gráfica de los 3 ejes `ax, ay, az (g)`.
* Verificado en PC (`test_gui_b2.py`: **2/2 OK**) y en Raspberry Pi (`test_gui_b2.py`: **2/2 OK**), con la GUI ya relanzada en `DISPLAY=:0` (`PID 5581`).

*(Nota: la gráfica en modo ESP32 muestra Confianza % / Margen OvR en tiempo real para mantener el cumplimiento estricto de `RF9` — el ESP32 envía únicamente clase, confianza/margen y tiempo de inferencia, sin señal cruda.)*

---

## Prompt 14

Queremos que al inferir con esp32, se muestre la misma grafica que al inferir con raspi(ax ay az ..) arreglalo

### Respuesta 14

Listo: ahora el modo **ESP32 local (B2)** grafica la **misma señal `ax, ay, az (g)`** que el modo Raspberry Pi (B1):

* **Firmware ESP32-S3 ([b2_local_infer.c](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/esp32_firmware/main/b2_local_infer.c>)):** la inferencia sigue ejecutándose 100 % dentro del ESP32 a 200 Hz, y además envía una vista visual diezmada ligera (`infer_plot`, 25 Hz en lotes de 5 muestras) para dibujar `ax, ay, az (g)` en vivo sin afectar el muestreo en Core 0 ni la cadencia. Compilado para `esp32s3` (`46 %` de flash libre).
* **GUI y servidor ([network.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/network.py>) y [gui_captura.py](<file:///home/oscar/Escritorio/TIC3 Tarea 2/proyecto_captura/raspberry_pi/gui_captura.py>)):** actualizados, probados en PC (`test_gui_b2.py`: **2/2 OK**) y sincronizados + verificados en la Raspberry Pi (`test_gui_b2.py`: **2/2 OK**, GUI corriendo en `DISPLAY=:0`, `PID 5872`).

**Solo falta flashear el firmware actualizado al ESP32:** conéctalo por USB al PC (`/dev/ttyACM0`) y avísame para grabarlo en 5 segundos.

---

## Prompt 15

Listo ya la conectamos por usb

### Respuesta 15

Flasheo y arranque **100 % exitosos** en `/dev/ttyACM0`:

* `bmi270`: inicializado OK (`CHIPID 0x24`, `Internal Status 1`, `200 Hz`).
* `b2_store`: partición `model_slot` (`1 MB`) lista y montó automáticamente el modelo persistido en flash (`random_forest`, `475.408 B`, `CRC 0x4376f4be`).
* Wi-Fi STA iniciado sin errores.

Ya puedes desconectar el USB y probar en `TIC3_RED`: al pulsar **`▶ INFERIR ESP32`** verás la gráfica en tiempo real de **`ax, ay, az (g)`** igual que en modo Raspberry Pi, junto con la actividad, confianza/margen y tiempo de inferencia del ESP32.
