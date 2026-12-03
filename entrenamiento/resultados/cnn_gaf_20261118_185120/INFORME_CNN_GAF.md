# Parte A — CNN sobre GAF completada en PC

Se entrenó y evaluó exclusivamente CNN sobre GAF. LSTM y CNN+LSTM no se entrenaron. No se conectaron Raspberry ni ESP32. Originales, revisiones, particiones y artefactos de los tres modelos ML previos permanecen intactos.

## Representación conservada y reducción explícita

- Entrada: la ventana original de **400×3**, ax/ay/az en g, adquirida a 200 Hz y ±8 g. Ventana de 2 s, avance de 200 muestras. No se cambió ni volvió a ventanear el snapshot.
- PAA32 por eje: se utilizan las 400 muestras, divididas en 16 bloques consecutivos de 13 y 16 de 12. Cada punto es la media float32 de su bloque. Los bordes exactos están en cada preprocesamiento.json. Cada bloque abarca 65 o 60 ms. Se pierde detalle de alta frecuencia; no es una nueva captura a otra frecuencia ni se conservan las 400 muestras en la imagen reducida.
- Cada eje se escala a u∈[0,1] con mínimo/máximo de las muestras **raw de entrenamiento de ese ajuste**, sin normalizar por ventana. Se recorta u al aplicar; un eje constante de entrenamiento se fija en 0,5. Los límites se vuelven a aprender dentro de cada entrenamiento interno y después solo con entrenamiento externo.
- Tipo **GASF (Gramian Angular Summation Field)**: G[i,j]=cos(arccos(u[i])+arccos(u[j])). Se calcula mediante u[i]u[j]−sqrt(max(0,1−u[i]²))sqrt(max(0,1−u[j]²)), equivalente y más directa para C.
- Tres canales separados ax, ay, az; imagen lógica **32×32×3**, tensor real **N×3×32×32 (NCHW)**, float32 en [−1,1]. No son características estadísticas ni una CNN sobre señal cruda. No se utilizan magnitud, giroscopio, persona, sesión o timestamps como canales.
- Cada partición guarda su propio gaf_todas_ventanas.npz: 2453 imágenes vinculadas por window_indices a las ventanas originales. No hay un único GAF ajustado con todos los sujetos. La reducción evita el tensor completo 400×400×3, que ocuparía aproximadamente 4,39 GiB para las 2453 ventanas, frente a 28,75 MiB de GAF32 por partición sin comprimir.

## Arquitectura y entrenamiento

- CNN: Conv2D 3→8, kernel 3, padding 1; ReLU; MaxPool2D 2; Conv2D 8→16, kernel 3, padding 1; ReLU; MaxPool2D 2; Flatten 1024; Dense 32; ReLU; Dense 5 logits. No se usan redes preentrenadas, BatchNorm ni dropout.
- **34357 parámetros**, 137428 bytes de pesos float32 (134,2 KiB). Una entrada GAF ocupa 12 KiB; la mayor activación individual de una ventana, 32 KiB. Estos son conteos de tensores y no una medición de RAM total en ESP32/Raspberry.
- Adam, learning rate 0,001, weight decay 0,0001, lote 32, cuatro hilos CPU, un hilo interop, DataLoader sin procesos adicionales y ajustes secuenciales. Entorno separado .venv_gaf, sin modificar el entorno .venv_ml.
- Configuración fijada antes de observar prueba. Máximo 40 épocas internas, paciencia 7, mejora mínima de F1 macro 0,0001. Pesos de clase calculados únicamente con entrenamiento de cada ajuste: n/(5×conteo_clase). No se balancea la prueba ni se usa aumento de datos.
- Dos folds internos por sesiones para la partición al azar; dos por sujeto para cada LOSO, iguales a los grupos de la etapa ML. Se selecciona la mejor época interna por F1 macro y se reajusta desde cero con todo el entrenamiento externo durante ceil(mediana de las dos mejores épocas). La prueba no controla early stopping, escalado ni selección.
- Semilla base 20261118; semillas por ajuste, generador de mezcla, algoritmo determinista, versión de librerías, pesos del optimizador, historial y reglas de selección conservados. Los refits fueron de 7, 9, 13 y 19 épocas. No se cambió la configuración después de observar los resultados.
- Ejecución completa de ajustes, guardados y evaluación: 21.79 s; pico RSS del proceso de PC 714.19 MiB. Son recursos del PC, no mediciones de los equipos destino.

## Resultados reales

Precision, recall y F1 son macro de las cinco actividades. Se conservan además soportes, métricas por clase, F1 ponderado y matrices completas. Las particiones externas siguen siendo 1704/749, 1568/885, 1741/712 y 1597/856 ventanas (entrenamiento/prueba).

| Prueba | Ventanas | Épocas refit | Accuracy % | Precision % | Recall % | F1 % |
|---|---:|---:|---:|---:|---:|---:|
| Al azar por sesión | 749 | 7 | 64.62 | 80.27 | 68.07 | 59.92 |
| Gabriel reservado | 885 | 9 | 97.85 | 97.94 | 97.83 | 97.84 |
| Joaquín reservado | 712 | 13 | 65.59 | 46.79 | 55.67 | 49.30 |
| Oscar reservado | 856 | 19 | 85.75 | 87.06 | 86.00 | 85.54 |

**Media aritmética por sujeto:** accuracy 83.06 %, precision 77.26 %, recall 79.84 %, F1 77.56 %. Desviación de F1 entre los tres sujetos: 20.61 puntos (ddof=0).

**Predicciones LOSO consolidadas:** accuracy 84.26 %, precision 86.59 %, recall 83.85 %, F1 83.65 %. Cada ventana fue predicha una vez por un modelo que excluyó su sujeto. Esta consolidación no es la media de los F1 por sujeto ni un nuevo modelo.

## Trotar frente a Correr y S02

| Prueba | Trotar→Correr / Trotar real | Correr→Trotar / Correr real | Aciertos exactos en ambas clases % |
|---|---:|---:|---:|
| Al azar por sesión | 86/152 | 0/114 | 67.67 |
| Gabriel reservado | 0/179 | 14/174 | 96.03 |
| Joaquín reservado | 0/154 | 28/28 | 81.32 |
| Oscar reservado | 14/167 | 61/170 | 77.74 |
| LOSO consolidado | 14/500 | 103/372 | 85.89 |

- **Joaquín reservado: 0 de 28 ventanas de Correr correctas; las 28 se predijeron Trotar**. Precision, recall y F1 de Correr son 0 en esta partición. La medida conjunta de ambas clases (81,32 %) oculta este fallo si no se examinan los soportes y la matriz.
- En esa partición, las 28 ventanas pertenecen a prueba y Joaquín no aporta ejemplos al entrenamiento. Su baja cantidad limita la evaluación de su Correr; no demuestra que sea la causa única del fallo. Cuando se reserva a otra persona, S02 sí contribuye menos ventanas de Correr al entrenamiento que S01 y S03. Los pesos por clase no equilibran automáticamente la diversidad por persona.
- La exclusión por rango y la fragmentación de S02 Correr ya estaban documentadas. No se reconstruyeron valores ni se añadieron ventanas que atraviesen huecos para compensarlas.
- Al azar: 86/152 ventanas de Trotar se confundieron con Correr, y 170/173 de Quieto con Caminar. Con S02 reservado, las 181 ventanas de Caminar se confundieron con Quieto. No se presenta el buen resultado de S01 como una garantía de generalización.
- Correr a mayor velocidad sigue siendo el criterio de ejecución, pero estos resultados no garantizan su separación. No se midieron velocidades ni se atribuyó causalmente el comportamiento a velocidad, montaje o PAA sin una prueba específica.

## Consideraciones para C, sin sustituir la representación

Se guardan arquitectura, pesos float32 en modelo.pt y pesos_fp32.npz, y preprocesamiento.json por partición. La futura implementación deberá leer las mismas 400×3 muestras, promediar los mismos bloques, aplicar los límites de entrenamiento guardados, construir los tres GASF y respetar NCHW antes de las convoluciones. Conv2D se interpreta como correlación cruzada, pesos OIHW; las capas densas usan OI.

Las operaciones necesarias son promedios, recorte, sqrtf, productos GASF, Conv2D, ReLU, MaxPool, Dense y softmax. El softmax es una salida matemática, no una confianza calibrada. No se sustituirá GAF por una secuencia cruda, por características ML ni por una única imagen diferente para facilitar exportación. Si se cuantiza o modifica después, deberá documentarse y verificarse como una variante distinta.

**La exportación C y prueba_pc no están realizadas.** La coincidencia verificada aquí es entre la representación NumPy, los GAF guardados y el modelo PyTorch recargado. No demuestra equivalencia con C ni rendimiento en ESP32/Raspberry.

## Artefactos y verificación

- Cuatro modelos externos, ocho checkpoints internos, estados del optimizador/RNG, doce preprocesamientos con índices de ajuste, historias CSV, selección de épocas, predicciones y logits/probabilidades de prueba.
- Cuatro archivos GAF por partición, todos vinculados a índices del snapshot; pesos adicionales NumPy con orden explícito. Ejemplos PNG por eje y actividad provienen solo de entrenamiento.
- Matrices CSV/PNG individuales y resumen PNG/PDF; curvas de validación; configuración, código ejecutado, entorno fijado, semillas y hashes.
- Se recargaron los cuatro modelos y ocho checkpoints. Se reprodujeron exactamente las 3202 predicciones de prueba, sus logits/probabilidades y 9812 tensores GAF (2453 por partición). Se comprobó el origen exclusivamente de entrenamiento de cada escalado, la selección interna de épocas y la igualdad de pesos NumPy.
- Permanecen intactos los 346 archivos protegidos y todos los artefactos ML previos. Las cuatro pruebas matemáticas/de contrato iniciales pasaron. No hubo nuevas mediciones físicas ni acceso a hardware.

## Pendiente

LSTM y CNN+LSTM, comparación y cierre global de los seis modelos, exportación a C y prueba_pc. Los resultados proceden de una configuración y semilla prefijadas con solo tres personas y ventanas solapadas dentro de sesiones; no se consideran ventanas estadísticamente independientes ni se afirma superioridad concluyente por una media mayor. La Parte A completa y B1/B2 siguen pendientes.
