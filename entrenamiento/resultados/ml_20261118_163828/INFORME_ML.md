# Parte A — etapa ML completada

Entrenamiento y evaluación realizados únicamente en PC con datos reales previamente capturados. No hubo conexiones a Raspberry o ESP32 ni nuevas mediciones. No se entrenaron modelos DL ni se inició B1/B2.

## Dataset y evaluación

- 2453 ventanas de 400×3 en g, 200 Hz y ±8 g; avance de 200 muestras. Las únicas entradas son ax/ay/az y sus derivados.
- Se conservaron los originales, revisiones y particiones. División al azar existente: 1704/749 ventanas; por sujeto: 1568/885 para S01, 1741/712 para S02 y 1597/856 para S03 (entrenamiento/prueba).
- 35 características fijas: media, desviación poblacional, mínimo, máximo, rango, RMS, frecuencia dominante y energía FFT de cada eje y magnitud; tres correlaciones entre ejes. Adaptadas del ejemplo docente de solo lectura a 200 Hz. No se mezclan CSV ni se crean ventanas nuevas.
- Pipeline guardado completo: características → eliminación de varianza nula → StandardScaler → clasificador. Todo paso aprendido se ajusta dentro de cada fold interno y después se reajusta exclusivamente sobre entrenamiento externo.
- Validación interna al azar: dos folds estratificados por sesiones completas (solo hay dos sesiones de caminar en entrenamiento). En LOSO: dos folds, reservando cada vez uno de los dos sujetos internos. Índices globales y límites de grupos guardados en validacion_interna.json.
- Búsqueda fijada antes de observar pruebas, selección por F1 macro: NB, seis valores de var_smoothing; RF, ocho combinaciones de profundidad/hojas/características; SVM RBF, doce combinaciones de C y gamma. Parámetros y semillas exactos en configuracion.json y resultados por candidato en busqueda_cv.csv.
- Semilla 20261118. RF usa 200 árboles y balanced_subsample; SVM usa balanced. Los pesos se calculan al ajustar cada entrenamiento, nunca desde la prueba. No hay calibración de probabilidades ni cambios después de observar resultados.

## Resultados de prueba

Precision, recall y F1 son promedios macro de las cinco clases. Accuracy es global. Cero divisiones se contabilizan como cero. Se guardan además métricas ponderadas, métricas por clase y soportes.

| Evaluación | Modelo | Ventanas | Accuracy % | Precision % | Recall % | F1 % |
|---|---|---:|---:|---:|---:|---:|
| Al azar por sesión | Naive Bayes | 749 | 86.25 | 86.58 | 86.13 | 84.14 |
| Al azar por sesión | Random Forest | 749 | 96.40 | 95.99 | 96.32 | 95.92 |
| Al azar por sesión | SVM | 749 | 87.45 | 89.31 | 87.72 | 85.78 |
| Prueba S01 — Gabriel | Naive Bayes | 885 | 68.47 | 87.82 | 68.42 | 64.96 |
| Prueba S01 — Gabriel | Random Forest | 885 | 71.53 | 85.77 | 71.30 | 66.37 |
| Prueba S01 — Gabriel | SVM | 885 | 87.23 | 90.81 | 87.09 | 86.60 |
| Prueba S02 — Joaquín | Naive Bayes | 712 | 77.11 | 78.25 | 79.02 | 64.64 |
| Prueba S02 — Joaquín | Random Forest | 712 | 75.84 | 82.14 | 78.35 | 68.91 |
| Prueba S02 — Joaquín | SVM | 712 | 71.21 | 54.83 | 74.33 | 58.73 |
| Prueba S03 — Oscar | Naive Bayes | 856 | 82.13 | 85.22 | 81.88 | 79.59 |
| Prueba S03 — Oscar | Random Forest | 856 | 88.32 | 88.36 | 88.10 | 88.03 |
| Prueba S03 — Oscar | SVM | 856 | 60.28 | 49.63 | 61.37 | 53.24 |

## Consolidación por sujeto

La media aritmética de métricas por sujeto da el mismo peso a cada persona. La métrica de predicciones LOSO consolidadas junta las 2453 ventanas, cada una predicha por un modelo que excluyó su sujeto; no es la media de los F1 de sujetos y no corresponde a un cuarto modelo reajustado.

| Modelo | Accuracy media sujetos % | Precision media % | Recall media % | F1 media % | DE F1 (puntos) | F1 LOSO consolidado % |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 75.90 | 83.76 | 76.44 | 69.73 | 6.98 | 74.49 |
| Random Forest | 78.56 | 85.42 | 79.25 | 74.43 | 9.67 | 76.80 |
| SVM | 72.91 | 65.09 | 74.26 | 66.19 | 14.60 | 71.48 |

## Trotar frente a Correr

El criterio operativo de correr a velocidad claramente mayor no garantiza separación. No se midieron velocidades y no se usan velocidades supuestas como características. La siguiente tabla proviene de las matrices de las cinco clases, sin reentrenar un clasificador binario.

| Evaluación | Modelo | Trotar→Correr / trotar real | Correr→Trotar / correr real | Aciertos sobre ambas clases % |
|---|---|---:|---:|---:|
| Al azar por sesión | Naive Bayes | 82/152 | 10/114 | 63.16 |
| Al azar por sesión | Random Forest | 24/152 | 3/114 | 89.85 |
| Al azar por sesión | SVM | 78/152 | 3/114 | 68.05 |
| Prueba S01 — Gabriel | Naive Bayes | 0/179 | 126/174 | 64.31 |
| Prueba S01 — Gabriel | Random Forest | 0/179 | 153/174 | 52.12 |
| Prueba S01 — Gabriel | SVM | 0/179 | 90/174 | 69.69 |
| Prueba S02 — Joaquín | Naive Bayes | 57/154 | 0/28 | 15.93 |
| Prueba S02 — Joaquín | Random Forest | 111/154 | 0/28 | 37.36 |
| Prueba S02 — Joaquín | SVM | 89/154 | 0/28 | 15.38 |
| Prueba S03 — Oscar | Naive Bayes | 124/167 | 10/170 | 59.94 |
| Prueba S03 — Oscar | Random Forest | 64/167 | 36/170 | 70.33 |
| Prueba S03 — Oscar | SVM | 86/167 | 28/170 | 56.08 |
| LOSO consolidado | Naive Bayes | 181/500 | 136/372 | 52.52 |
| LOSO consolidado | Random Forest | 175/500 | 189/372 | 56.08 |
| LOSO consolidado | SVM | 175/500 | 118/372 | 53.10 |

Los aciertos sobre ambas clases consideran correctas únicamente las predicciones exactas de Trotar o Correr; las confusiones hacia otras actividades también son errores. No se confunde esta medida con el número de errores cruzados entre las dos clases.

## Interpretación y límites

- Random Forest alcanza el mayor F1 al azar y la mayor media de F1 por sujeto entre estos tres modelos. Esto no equivale a seleccionar todavía el modelo final de los seis.
- La caída frente a sujetos reservados es real. RF confunde Correr de Gabriel con Trotar en 153 de 174 ventanas; también predice Correr en 111 de las 154 ventanas de Trotar de Joaquín. Las matrices completas muestran otras confusiones, incluidas Trotar/Saltar y, en SVM, Caminar/Quieto.
- S02 Correr aporta solo 28 ventanas por las exclusiones y la fragmentación ya documentadas. Se conserva ese conjunto de prueba; no se balancea ni se inventan ventanas para elevar resultados.
- Hay solo tres personas y ventanas solapadas dentro de cada sesión. Las ventanas no son observaciones independientes para inferir intervalos de confianza; no se presentan miles de ventanas como miles de sujetos ni se atribuye causalmente la caída a una sola razón.
- Las características están correlacionadas (por ejemplo, RMS/energía/rango). Naive Bayes sigue siendo una línea base con una hipótesis de independencia que puede incumplirse. La orientación del montaje no se normaliza usando datos de prueba.
- La validación interna por sujeto dispone solo de dos personas y es variable. Los valores de prueba no se usaron para volver a ajustar la rejilla ni cambiar particiones. Los resultados no garantizan separación Trotar/Correr.

## Archivos y reproducción

- Cada carpeta evaluación/modelo contiene modelo.joblib (pipeline completo), preprocesamiento.json (estadísticos y orden), metricas.json, predicciones_prueba.csv, busqueda_cv.csv y matriz_confusion.csv/png.
- resumen_metricas.csv/json compara las doce evaluaciones; loso_consolidado/ conserva predicciones y matrices combinadas de cada modelo.
- configuracion.json, codigo/, requirements.lock.txt y entradas_sha256.json fijan código, entorno, configuración, semillas y entradas. Los modelos son instancias de evaluación entrenadas en el conjunto de entrenamiento correspondiente; no se ajustó un modelo de despliegue con todos los sujetos.
- verificacion_resultados.json confirma recarga de 12 modelos, reproducción de 9606 predicciones externas y estadísticos del escalador iguales a los calculados exclusivamente con entrenamiento. integridad_datos.json confirma los 346 archivos protegidos intactos.
- matrices_resumen.png/pdf reúne las 15 matrices (12 particiones y tres consolidaciones), con filas reales y columnas predichas. Cada matriz individual incluye conteo y porcentaje por fila.

Desde proyecto_captura, consultar entrenamiento/README.md para crear el entorno, repetir en una carpeta nueva o verificar esta ejecución sin volver a entrenar.

## Pendientes de la Parte A

Entrenar/evaluar CNN sobre GAF, LSTM y CNN+LSTM, comparar los seis modelos y completar guardado global, exportación a C y prueba_pc. El entrenamiento, evaluación y guardado de los tres ML quedan cerrados; la Parte A completa todavía no. No se inició inferencia en Raspberry o ESP32.
