# Parte A — LSTM completada exclusivamente en PC

Se entrenó y evaluó solo LSTM. Se conservaron todos los resultados ML y CNN sobre GAF. CNN+LSTM no se entrenó; no hubo conexiones ni actualizaciones a Raspberry o ESP32.

## Entradas, normalización y arquitectura

- Se utilizaron las 2453 ventanas originales aprobadas de forma 400×3, en orden ax/ay/az, g, 200 Hz y ±8 g. La LSTM recorre las **400 muestras**, sin PAA, GAF, pooling temporal, interpolación o truncamiento. Persona, sesión y timestamps se usan solo como grupos/trazabilidad y nunca como predictores.
- Normalización por eje: media y desviación poblacional (ddof=0) calculadas únicamente sobre las ventanas de entrenamiento del ajuste. Cada ventana pesa igual; las muestras solapadas cuentan dentro de sus respectivas ventanas. No se normaliza cada ventana por separado. Si std≤1e-8 g, se usa escala 1 g. Se calcula (x−media)/escala en float64 y se entrega un tensor float32 N×400×3.
- Una capa LSTM unidireccional, con 16 o 32 unidades; último estado oculto después de los 400 pasos → Dense 16 → ReLU → Dense 5 logits. Se reinician h y c a cero en cada ventana, sin transportar estado entre sesiones, ventanas o llamadas.
- Ancho 16: 1701 parámetros; ancho 32: 5349 parámetros. Adam, weight decay 0,0001, lote 32, clipping de norma de gradiente a 1, sin dropout ni redes preentrenadas.

## Selección exclusivamente dentro del entrenamiento

- Cuatro particiones externas inmutables, iguales a las etapas anteriores: 1704/749 ventanas al azar agrupado por sesión; 1568/885 con S01 reservado; 1741/712 con S02; 1597/856 con S03.
- Rejilla fijada antes de observar prueba: unidades {16,32} × learning rate {0,001;0,003}. Dos folds internos por sesiones para azar y dos por sujeto en cada LOSO. Los índices y grupos se conservan en validacion_interna.json.
- Cada normalizador, entrenamiento y peso de clase n_fit/(5×conteo_clase_fit) se ajusta solo con el subconjunto interno de entrenamiento correspondiente. La validación interna nunca contiene sesiones del entrenamiento interno ni datos de la prueba externa.
- Máximo 30 épocas internas, paciencia 6 y mejora mínima de F1 macro 0,0001. Se elige el candidato con mayor media de los mejores F1 de ambos folds internos; empate: primero en la rejilla. Para el candidato seleccionado, el refit dura ceil(mediana de las dos mejores épocas), con todo el entrenamiento externo y un normalizador reajustado exclusivamente en ese entrenamiento.
- La prueba no controla arquitectura, learning rate, normalización ni early stopping. No se cambiaron esos parámetros después de observar las métricas externas. Las semillas por candidato, fold y refit, estados RNG, optimizador e historiales completos se guardan.
- CPU con cuatro hilos y un hilo interop; ajustes secuenciales, sin GPU ni procesos de DataLoader. Tiempo total del proceso de entrenamiento/evaluación/guardado: 238.47 s. Pico RSS medido en PC: 657.98 MiB. No son mediciones de memoria/latencia en equipos destino.

## Resultados reales de prueba

Precision, recall y F1 son promedios macro de las cinco clases; accuracy es global. También se guardan métricas por clase, soportes, F1 ponderado, matrices y logits/probabilidades. Softmax no implica una confianza calibrada.

| Prueba | Ventanas | Unidades | Learning rate | Épocas refit | Accuracy % | Precision % | Recall % | F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Al azar por sesión | 749 | 16 | 0.003 | 22 | 52.87 | 58.36 | 58.89 | 58.60 |
| Gabriel reservado | 885 | 32 | 0.001 | 14 | 43.84 | 61.61 | 44.22 | 35.37 |
| Joaquín reservado | 712 | 32 | 0.003 | 15 | 45.22 | 42.18 | 53.39 | 33.77 |
| Oscar reservado | 856 | 16 | 0.001 | 11 | 58.29 | 66.26 | 59.41 | 51.25 |

Media aritmética por sujeto: accuracy 49.12 %, precision 56.68 %, recall 52.34 %, F1 40.13 %. Desviación de F1 entre sujetos: 7.89 puntos (ddof=0).

LOSO consolidado (cada ventana predicha una vez por el modelo que excluyó a su sujeto): accuracy 49.29 %, precision 54.41 %, recall 49.96 %, F1 49.27 %. No es la media de las métricas por sujeto ni un quinto modelo.

## Trotar frente a Correr

La matriz sigue incluyendo las cinco actividades: confundir con una tercera actividad también cuenta como error. Las velocidades no se midieron ni se usan como entradas; correr más rápido no garantiza separación.

| Prueba | Trotar→Correr / Trotar real | Correr→Trotar / Correr real | Aciertos exactos en ambas clases % | Correr correcto / soporte |
|---|---:|---:|---:|---:|
| Al azar por sesión | 17/152 | 19/114 | 86.09 | 95/114 |
| Gabriel reservado | 150/179 | 0/174 | 51.27 | 174/174 |
| Joaquín reservado | 151/154 | 0/28 | 15.93 | 28/28 |
| Oscar reservado | 16/167 | 99/170 | 47.77 | 38/170 |
| LOSO consolidado | 317/500 | 99/372 | 42.55 | 240/372 |

S02 Correr mantiene solo 28 ventanas completas por exclusiones de rango y fragmentación ya registradas, aunque se aprobaron más de 180 s acumulados. No se añadieron ni reconstruyeron datos. Al reservar S02, estas 28 ventanas están en prueba y S02 no participa en entrenamiento: su baja cantidad limita la evaluación, pero no demuestra por sí sola la causa de errores. Cuando se reserva otra persona, S02 aporta menos ventanas de Correr al entrenamiento que S01/S03; pesos por clase no corrigen por sí solos la diversidad entre sujetos.

## Lectura de las confusiones reales

- Esta configuración compacta muestra generalización débil entre sujetos: el F1 medio por sujeto es 40,13 %. No se interpreta completar el entrenamiento como alcanzar un desempeño adecuado para inferencia real.
- En S02 reservado reconoce 28/28 ventanas de Correr, pero también predice Correr en 151/154 de Trotar y en 56 ventanas de Saltar. La precision de Correr es solo 28/235 = 11,91 %, aunque su recall sea 100 %. No demuestra separación Trotar/Correr.
- En S01 reservado, 150/179 ventanas de Trotar se predicen Correr. En S03 reservado, 99/170 de Correr se predicen Trotar y otras 33 se predicen Saltar.
- Al azar, todas las 173 ventanas de Quieto se predicen Caminar; en S02 reservado ocurre lo mismo con las 180 de Quieto. Esos fallos se conservan en las matrices y no se compensan cambiando particiones o etiquetas.
- No se retocó la arquitectura ni se amplió la búsqueda en respuesta a esos resultados de prueba. Las pruebas actuales no aíslan una causa única como orientación, velocidad, capacidad recurrente o longitud temporal.

## Quieto y lectura de precision/recall

| Prueba | Precision Quieto % | Recall Quieto % | F1 Quieto % | Soporte |
|---|---:|---:|---:|---:|
| Al azar por sesión | 0.00 | 0.00 | 0.00 | 173 |
| Gabriel reservado | 58.02 | 53.71 | 55.79 | 175 |
| Joaquín reservado | 0.00 | 0.00 | 0.00 | 180 |
| Oscar reservado | 51.49 | 95.05 | 66.80 | 182 |
| LOSO consolidado | 53.61 | 49.72 | 51.59 | 537 |

Precision mide cuántas predicciones Quieto son correctas; recall mide cuántas ventanas Quieto reales se reconocen. Una precision elevada puede coexistir con muchos Quieto reales confundidos con otra clase. Las matrices completas, disponibles como CSV/PNG/PDF, muestran todas las confusiones y no solo Trotar/Correr.

## Verificación y artefactos

- Cuatro modelos externos y 32 checkpoints internos; preprocesamientos, arquitectura elegida, pesos adicionales NumPy, optimizador, RNG, historiales, rejilla y reglas de selección conservados. Son modelos de evaluación, no un modelo final entrenado con todos los sujetos.
- Se recargaron todos los modelos internos y externos, y se recalcularon los estadísticos de normalización exclusivamente desde sus índices de entrenamiento. Se verificó que búsqueda, candidato seleccionado y épocas proceden de validación interna.
- Se reprodujeron exactamente las 3202 predicciones de prueba, logits y probabilidades; matrices y métricas se recalcularon. Los pesos NumPy coinciden con los modelos guardados. La recurrencia NumPy independiente recorrió 400 pasos de una ventana real por partición y coincidió con PyTorch dentro de la tolerancia numérica documentada.
- Los 346 archivos protegidos y los artefactos ML/GAF previos permanecen intactos. Las tres pruebas iniciales de normalización, contrato de entradas y ecuaciones de compuertas pasaron; no se hicieron nuevas mediciones físicas.

## C y siguientes etapas

La futura implementación C debe conservar las 400 muestras, normalización por eje, h0=c0=0 por ventana, compuertas en orden i/f/g/o, pesos recurrentes y ambos biases de PyTorch, Dense 16 y salida de cinco clases. Se guardan arquitectura, pesos FP32 y casos de comparación NumPy/PyTorch. Esto no es exportación C ni prueba_pc.

Solo hay tres sujetos y una semilla por ajuste; las ventanas solapadas no se tratan como observaciones independientes para afirmar significancia o construir intervalos de confianza. No se atribuyen diferencias a una causa no comprobada ni se reajusta usando los resultados de prueba.

Queda pendiente CNN+LSTM, comparación y cierre de los seis modelos, guardado global, exportación C y prueba_pc. Cinco modelos están completados; la Parte A completa y B1/B2 todavía no. Reproducción en entrenamiento/README_LSTM.md.
