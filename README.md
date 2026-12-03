# Sistema de Reconocimiento de Actividad Física con ESP32-S3 + BMI270 y Raspberry Pi 5

Este repositorio contiene los entregables completos de la **Tarea 2 de TIC3**: adquisición de dataset propio, entrenamiento y exportación a C de seis modelos (Parte A), e inferencia en tiempo real en Raspberry Pi 5 y ESP32-S3 con carga dinámica por red (Parte B).

## Contenido del Repositorio

* [entrenamiento/](entrenamiento/): Preparación, entrenamiento, exportación a C y resultados de la Parte A:
  * [digest/Digest_IEEE.pdf](entrenamiento/digest/Digest_IEEE.pdf): Informe digest en formato IEEE.
  * `01_clasificadores_clasicos.py` a `04_cnn_lstm.py`: Entrenamiento sin fuga de datos (azar por sesión y LOSO por sujeto) de los seis modelos (`Naive Bayes`, `Random Forest`, `SVM`, `CNN sobre GAF`, `LSTM`, `CNN+LSTM`).
  * `05_exportar_a_c.py`, `runtime_modelos.{c,h}` y `prueba_pc.c`: Exportación a C y verificación de equivalencia exacta C/Python (`14.718/14.718`).
  * [dataset_preparado/parte_a_20261118/](entrenamiento/dataset_preparado/parte_a_20261118/): Snapshot de `2.453` ventanas reales (`400×3`) y particiones fijas.
  * [despliegue/paquete_20261119_203134/](entrenamiento/despliegue/paquete_20261119_203134/): Seis modelos finales entrenados (`nuevos/`), `c_export/` y resumen de `prueba_pc`.
  * [resultados/](entrenamiento/resultados/): Informes finales, métricas, matrices de confusión y gráficos *(cachés pesados como `gaf_todas_ventanas.npz` se regeneran con `02_cnn_gaf.py`)*.
  * [requirements.txt](entrenamiento/requirements.txt): Dependencias de Python para entrenamiento en PC.
* [inferencia/](inferencia/): Inferencia en vivo en Raspberry Pi (B1) y en ESP32-S3 (B2):
  * [modelos_b1.py](inferencia/modelos_b1.py) y [flujo_b1.py](inferencia/flujo_b1.py): Carga sin reentrenamiento y búfer deslizante `400/200` para inferencia en Raspberry Pi (Parte B1).
  * [b2_esp32/](inferencia/b2_esp32/): Formato binario `TIC3M1` con CRC32, motor C11 de modelo único (`tic3_single_runtime.{h,c}`) y los seis binarios listos en [modelos_bin/](inferencia/b2_esp32/modelos_bin/).
  * [raspberry_pi/](inferencia/raspberry_pi/): GUI unificada ([gui_captura.py](inferencia/raspberry_pi/gui_captura.py)), servidor TCP/UDP ([network.py](inferencia/raspberry_pi/network.py)) y [requirements.txt](inferencia/raspberry_pi/requirements.txt) con captura etiquetada, selector Raspberry Pi / ESP32 y carga de modelos por TCP.
  * [esp32_firmware/](inferencia/esp32_firmware/): Firmware ESP-IDF para `esp32s3` con partición flash `model_slot` (`1 MB`), lectura XIP (`esp_partition_mmap`) e inferencia local FreeRTOS a `200 Hz`.
  * [tests/](inferencia/tests/) y [verificacion/](inferencia/verificacion/): Pruebas automatizadas, [tabla comparativa final](inferencia/verificacion/tabla_rf12/tabla_comparativa_rf12.md) y evidencias reales en vivo sobre `TIC3_RED`.
* [sensores/](sensores/): Dataset propio real (`32` sesiones en `dataset/` para 3 sujetos y 5 actividades) y metadatos de revisión en `sensores/revisiones/`.
* [prompts.md](prompts.md): Registro cronológico y tabla de trazabilidad de los prompts usados con IA en la Parte B (Chat 1: Prompts 1 al 15).

## Arquitectura y Decisiones de Diseño

* **Adquisición y contrato físico:** BMI270 a **`200 Hz`** y **`±8 g`**, fijado en la espalda con cinta (vertical, LED rojo arriba, componentes hacia fuera). Se usan exclusivamente `ax, ay, az` en `g` con ventanas de **`2 s` (`400` muestras)** y avance de **`1 s` (`200` muestras)**.
* **Modos integrados en una sola GUI:**
  * **Captura etiquetada (Parte A):** transmisión UDP por bloques y almacenamiento estructurado en `sensores/`.
  * **Inferencia en Raspberry Pi (Parte B1):** flujo continuo a `200 Hz` por UDP y ejecución local en Python de los 6 modelos entrenados a `1` predicción/s.
  * **Inferencia local en ESP32-S3 (Parte B2):** carga de un modelo `.bin` (`TIC3M1`) a la vez por TCP hacia flash `model_slot` (`1 MB`) con verificación CRC32, ejecución en C11 sobre Core 1 mientras Core 0 muestrea a `200 Hz`, envío de clase/confianza (o margen OvR en SVM)/tiempo/modelo activo y vista visual `ax, ay, az (g)` diezmada a `25 Hz`.
* **Validación sin fuga de datos:** particiones agrupadas por sesión completa y por sujeto (LOSO), ajustando todo preprocesamiento solo sobre entrenamiento.

## Tabla Comparativa Final de los Seis Modelos

Mediciones reales en vivo con el BMI270 sobre `TIC3_RED` (Parte B) junto con las métricas de evaluación offline (Parte A):

| Modelo | F1 azar (%) | F1 sujeto media (%) | RPi 5 · Vivo (ms) | RPi 5 · Disco / RAM RSS | ESP32-S3 · Vivo (ms) | ESP32-S3 · Cadencia (s) | ESP32-S3 · Flash `.bin` / RAM scratch (Δheap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** | 84.14 | 69.73 | 2.98 | 6.0 KB / 350.5 MB | 781.16 | 1.000 | 3.52 KB / 15.62 KB (60.9 KB) |
| **Random Forest** | 95.92 | 74.43 | 28.14 | 393.0 KB / 360.7 MB | 782.03 | 1.000 | 464.27 KB / 15.62 KB (61.1 KB) |
| **SVM** | 85.78 | 66.19 | 2.94 | 321.1 KB / 352.0 MB | 884.50 | 1.000 | 420.11 KB / 15.62 KB (61.1 KB) |
| **CNN sobre GAF** | 59.92 | 77.56 | 2.00 | 446.1 KB / 248.9 MB | 882.89 | 1.000 | 134.30 KB / 52.00 KB (99.0 KB) |
| **LSTM** | 58.60 | 40.13 | 2.44 | 62.6 KB / 249.0 MB | 846.20 | 0.999 | 6.76 KB / 4.69 KB (50.2 KB) |
| **CNN+LSTM** | 52.63 | 76.57 | 4.63 | 482.0 KB / 251.4 MB | 1716.77 | 1.723 | 143.41 KB / 52.00 KB (97.5 KB) |

* **Firmware ESP32-S3 base:** `831,5 KB` flash (`factory`, 46 % libre), `126,8 KB` DIRAM estática (`38,0 %`) y partición `model_slot` de `1.024 KB`.
* **Compromiso observado:** en Raspberry Pi 5 todos los modelos infieren en `2,0–28,1 ms` (`1,000 s` de cadencia). En ESP32-S3 (sin FPU `double` en hardware), 5 de 6 modelos mantienen `1,000 s` exactos (`781–885 ms`); `CNN+LSTM` ejecuta ambas ramas secuencialmente (`1.716,8 ms`), bajando su cadencia real a `1,723 s`.

## Instrucciones de Instalación y Ejecución

### 1. Red Wi-Fi en Raspberry Pi
* **SSID:** `TIC3_RED` · **IP Servidor:** `10.42.0.1` · **Puerto TCP/UDP:** `8080`

### 2. Servidor y GUI (B1 y B2) en Raspberry Pi
```bash
sudo apt update && sudo apt install -y python3-pyqt5 python3-pyqtgraph python3-venv
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r inferencia/raspberry_pi/requirements.txt
./inferencia/iniciar_captura.sh
```

### 3. Compilación y Flasheo del Firmware en ESP32-S3
```bash
cd inferencia/esp32_firmware
idf.py set-target esp32s3
idf.py build flash monitor
```

### 4. Pruebas y Reproducción en PC
```bash
pip install -r entrenamiento/requirements.txt
python3 -m unittest discover -s inferencia/tests -p "test_*.py"
python3 inferencia/verificar_b1_pc.py
python3 inferencia/b2_esp32/verificar_b2_pc.py
```

### Integrantes:

* Oscar Ortiz Molina
* Joaquín Mardones Gallegos
* Gabriel Figueroa García
