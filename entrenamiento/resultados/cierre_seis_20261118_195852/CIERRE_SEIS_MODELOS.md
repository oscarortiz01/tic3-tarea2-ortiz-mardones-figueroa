# Cierre de entrenamiento y evaluación de los seis modelos — Parte A

**Cerrados el entrenamiento de los seis modelos y sus evaluaciones al azar y por sujeto: 24/24 verificadas.** Seis modelos × una prueba al azar agrupada por sesión y tres pruebas reservando un sujeto completo. El guardado de estas instancias de evaluación también está cerrado.

Trabajo realizado únicamente en PC y Tarea 2. Originales, revisiones, snapshot, particiones y todos los resultados anteriores permanecen intactos. No se conectaron ni actualizaron Raspberry o ESP32. C/prueba_pc y B1/B2 no se ejecutaron.

## Qué se comprobó para declarar comparabilidad

- Misma fuente verificada: 2453 ventanas de 400 muestras, ax/ay/az en g, 200 Hz y ±8 g. Ningún giroscopio, persona, sesión o timestamp como entrada predictora. Las etiquetas son objetivos supervisados, no características.
- Exactamente los mismos índices de entrenamiento/prueba, personas reservadas, sesiones, orden de ventanas y soportes por clase en cada evaluación externa.
- Mismas cinco clases y orden de matrices: Caminar, Trotar, Correr, Saltar y Quieto. Accuracy global y precision/recall/F1 macro con zero_division=0; F1 ponderado y métricas por clase también conservados.
- Agrupaciones internas excluyen prueba y no mezclan sesiones. En LOSO tampoco mezclan sujetos. Los preprocesamientos finales fueron recalculados exclusivamente con entrenamiento y coinciden con los guardados.
- ML usa características fijas y pipelines; CNN usa GASF32; LSTM usa secuencias 400×3; CNN+LSTM fusiona ambos. Estas diferencias de representación son explícitas y propias de cada modelo. Comparabilidad no significa idéntica arquitectura o presupuesto de búsqueda.
- Se recargaron los 24 modelos guardados, se reprodujeron 19212 predicciones externas y se recalcularon matrices, accuracy, precision, recall, F1 y soportes. En DL también coinciden los logits y probabilidades archivados.
- Se verificaron hashes de los modelos, preprocesamiento, código ejecutado, configuraciones y manifiestos. La auditoría no escribe en las carpetas fuente; los informes de cierre están separados.

## F1 macro comparable (%)

| Modelo | Al azar/sesión | S01 reservado | S02 reservado | S03 reservado | Media por sujeto | LOSO consolidado |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 84.14 | 64.96 | 64.64 | 79.59 | 69.73 | 74.49 |
| Random Forest | 95.92 | 66.37 | 68.91 | 88.03 | 74.43 | 76.80 |
| SVM | 85.78 | 86.60 | 58.73 | 53.24 | 66.19 | 71.48 |
| CNN sobre GAF | 59.92 | 97.84 | 49.30 | 85.54 | 77.56 | 83.65 |
| LSTM | 58.60 | 35.37 | 33.77 | 51.25 | 40.13 | 49.27 |
| CNN+LSTM | 52.63 | 97.05 | 51.33 | 81.34 | 76.57 | 82.63 |

La media por sujeto da el mismo peso a cada persona. LOSO consolidado junta las 2453 predicciones, cada una obtenida con un modelo que excluyó a ese sujeto. No es la media de F1 entre personas ni un modelo adicional.

## Las 24 evaluaciones: métricas de prueba (%)

| Modelo | Prueba | Ventanas | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---|---:|---:|---:|---:|---:|
| Naive Bayes | Al azar por sesión | 749 | 86.25 | 86.58 | 86.13 | 84.14 |
| Random Forest | Al azar por sesión | 749 | 96.40 | 95.99 | 96.32 | 95.92 |
| SVM | Al azar por sesión | 749 | 87.45 | 89.31 | 87.72 | 85.78 |
| CNN sobre GAF | Al azar por sesión | 749 | 64.62 | 80.27 | 68.07 | 59.92 |
| LSTM | Al azar por sesión | 749 | 52.87 | 58.36 | 58.89 | 58.60 |
| CNN+LSTM | Al azar por sesión | 749 | 47.13 | 55.70 | 54.38 | 52.63 |
| Naive Bayes | S01 — Gabriel | 885 | 68.47 | 87.82 | 68.42 | 64.96 |
| Random Forest | S01 — Gabriel | 885 | 71.53 | 85.77 | 71.30 | 66.37 |
| SVM | S01 — Gabriel | 885 | 87.23 | 90.81 | 87.09 | 86.60 |
| CNN sobre GAF | S01 — Gabriel | 885 | 97.85 | 97.94 | 97.83 | 97.84 |
| LSTM | S01 — Gabriel | 885 | 43.84 | 61.61 | 44.22 | 35.37 |
| CNN+LSTM | S01 — Gabriel | 885 | 97.06 | 97.15 | 97.05 | 97.05 |
| Naive Bayes | S02 — Joaquín | 712 | 77.11 | 78.25 | 79.02 | 64.64 |
| Random Forest | S02 — Joaquín | 712 | 75.84 | 82.14 | 78.35 | 68.91 |
| SVM | S02 — Joaquín | 712 | 71.21 | 54.83 | 74.33 | 58.73 |
| CNN sobre GAF | S02 — Joaquín | 712 | 65.59 | 46.79 | 55.67 | 49.30 |
| LSTM | S02 — Joaquín | 712 | 45.22 | 42.18 | 53.39 | 33.77 |
| CNN+LSTM | S02 — Joaquín | 712 | 67.98 | 48.10 | 58.30 | 51.33 |
| Naive Bayes | S03 — Oscar | 856 | 82.13 | 85.22 | 81.88 | 79.59 |
| Random Forest | S03 — Oscar | 856 | 88.32 | 88.36 | 88.10 | 88.03 |
| SVM | S03 — Oscar | 856 | 60.28 | 49.63 | 61.37 | 53.24 |
| CNN sobre GAF | S03 — Oscar | 856 | 85.75 | 87.06 | 86.00 | 85.54 |
| LSTM | S03 — Oscar | 856 | 58.29 | 66.26 | 59.41 | 51.25 |
| CNN+LSTM | S03 — Oscar | 856 | 81.78 | 86.09 | 82.41 | 81.34 |

## Trotar frente a Correr: LOSO consolidado

| Modelo | Trotar→Correr / real Trotar | Correr→Trotar / real Correr | Aciertos exactos entre ambas % |
|---|---:|---:|---:|
| Naive Bayes | 181/500 | 136/372 | 52.52 |
| Random Forest | 175/500 | 189/372 | 56.08 |
| SVM | 175/500 | 118/372 | 53.10 |
| CNN sobre GAF | 14/500 | 103/372 | 85.89 |
| LSTM | 317/500 | 99/372 | 42.55 |
| CNN+LSTM | 2/500 | 102/372 | 87.61 |

La medida de aciertos en ambas clases también penaliza predicciones de terceras actividades. Los resultados no garantizan separación por correr a mayor velocidad; no se midieron velocidades. S02 Correr tiene solo 28 ventanas completas por rango y fragmentación documentados: no se interpoló ni se cambió el conjunto para compensarlo.

## Ejecuciones faltantes, fallos y conservación

La comprobación no encontró ejecuciones externas faltantes ni fallos demostrados de recarga, índices, normalización o métricas. La ejecución faltante al comenzar era CNN+LSTM, que se completó en las cuatro particiones. No fue necesario repetir ni reemplazar resultados anteriores. Las configuraciones con rendimiento bajo permanecen registradas como resultados reales.

Permanecen intactos 346 archivos de datos protegidos y 703 archivos de las ejecuciones fuente. Los manifiestos y rutas exactas están en auditoria_cierre.json y modelos_fuente_sha256.json.

## Alcance del cierre y pendientes

Se cierran entrenamiento, evaluación al azar, las tres evaluaciones por sujeto y guardado de los seis modelos para este experimento. Son 24 modelos ajustados en los entrenamientos de sus particiones; no se ha seleccionado ni reajustado un modelo de despliegue con todos los sujetos.

Quedan pendientes preparación/exportación a C y equivalencia con prueba_pc; después se abordará inferencia en equipos destino. No se midieron aquí latencia o memoria de Raspberry/ESP32. No se inició B1/B2. La Parte A completa no está cerrada hasta resolver los entregables restantes.

Solo hay tres sujetos y ventanas solapadas. No se afirma significancia estadística ni se consideran miles de ventanas como miles de personas. Las búsquedas y presupuestos prefijados varían entre modelos; las métricas describen esas configuraciones y no un óptimo universal. No se ocultaron errores ni se modificó prueba para elevar resultados.

## Archivos de cierre

- auditoria_cierre.json: condiciones y evidencia del cierre 24/24, rutas fuente y hashes.
- evaluaciones_24.csv/json: accuracy, precision, recall, F1, soportes e índices de referencia por evaluación.
- comparacion_f1.csv/json y comparacion_f1.png/pdf: comparación por los cuatro protocolos, media entre sujetos y consolidación.
- loso_consolidado/: predicciones, métricas y matrices recalculadas por modelo. matrices_loso_seis.png/pdf reúne las seis.
- modelos_fuente_sha256.json y entradas_sha256.json: integridad de todos los resultados y datos protegidos. Los informes individuales y sus artefactos permanecen en las carpetas fuente.
