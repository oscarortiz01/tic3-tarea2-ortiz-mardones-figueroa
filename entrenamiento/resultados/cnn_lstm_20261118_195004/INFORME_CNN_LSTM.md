# Parte A — CNN+LSTM completada exclusivamente en PC

Se entrenó el sexto modelo obligatorio, con cuatro evaluaciones externas. Los resultados anteriores se conservaron intactos. No se conectaron ni actualizaron Raspberry o ESP32. La comprobación global de 24/24 se publica separadamente en el cierre de los seis modelos.

## Arquitectura y entradas

- Dos ramas de la **misma ventana original 400×3 ax/ay/az**, g, 200 Hz y ±8 g. Los datos fuente, revisiones y particiones no se modifican. No se usan giroscopio, persona, sesión ni timestamps como predictores.
- Rama CNN: el GASF anterior, 32×32×3 lógico y NCHW real, PAA400→32 con los mismos bloques 13/12, límites min/max raw aprendidos solo en fit y tres canales ax/ay/az. CNN 3→8→16, ReLU y MaxPool, Flatten y Dense32/ReLU; se elimina su clasificador anterior para obtener un embedding de 32.
- Rama LSTM: las 400 muestras completas, media/std poblacional por eje aprendidas solo en fit, tensor N×400×3. Una LSTM unidireccional de 16 o 32 unidades, h0=c0=0 por ventana, último h → Dense16/ReLU. No recibe una secuencia reducida ni imágenes.
- Fusión: concatenación **CNN32 primero, LSTM16 después**, Dense48→16, ReLU, Dense16→5 logits. Es fusión de representaciones de dos ramas, no promedio de probabilidades ni una CNN1D que sustituya GAF.
- Se reutiliza código de arquitectura y utilidades, **no pesos aprendidos**. Ambas ramas y la cabeza se entrenan conjuntamente desde cero en CADA fit interno y refit externo. Usar como extractores internos modelos ajustados con todo train externo permitiría que hubieran visto la validación interna; se evitó esa fuga.
- Parámetros: 36677 con LSTM16 o 40325 con LSTM32. Pesos float32 de 143,27 o 157,52 KiB. El tamaño de pesos no equivale al consumo total de RAM o memoria de un dispositivo.

## Entrenamiento y selección

- Mismas cuatro particiones y grupos internos de los cinco modelos anteriores. Al azar se separan sesiones completas; en LOSO se reserva un sujeto externo y cada validación interna reserva uno de los dos sujetos restantes.
- Rejilla prefijada: unidades LSTM {16,32} × learning rate {0,001;0,003}. Máximo 30 épocas internas, paciencia 6 y min_delta F1 macro 0,0001. Selección por media de mejores F1 de los dos folds internos; empate por orden de la rejilla. Refit con todas las ventanas de train durante ceil(mediana de mejores épocas del candidato elegido).
- Adam, weight decay 0,0001, lote 32, norma de gradiente limitada a 1. Pesos de clase n_fit/(5×conteo_clase_fit), calculados solo con entrenamiento. Una única DataLoader mezcla las parejas GAF/secuencia y sus etiquetas, manteniendo alineación.
- Ambos preprocesamientos se ajustan otra vez en cada fit. Prueba excluida de normalización, elección de parámetros, épocas y early stopping. No se ajustan parámetros después de observar resultados externos.
- CPU con cuatro hilos, uno interop y sin GPU. Tiempo total del proceso 444.75 s; pico RSS del PC 713.97 MiB. Entorno fijado, código ejecutado y semillas por ajuste archivados. No son medidas de hardware destino.

## Resultados reales

Accuracy global; precision, recall y F1 macro de las cinco clases. Se conservan valores por clase, soportes, F1 ponderado, predicciones, logits/probabilidades y matrices completas.

| Prueba | Ventanas | Unidades LSTM | LR | Épocas refit | Accuracy % | Precision % | Recall % | F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Al azar por sesión | 749 | 16 | 0.001 | 15 | 47.13 | 55.70 | 54.38 | 52.63 |
| Gabriel reservado | 885 | 32 | 0.001 | 12 | 97.06 | 97.15 | 97.05 | 97.05 |
| Joaquín reservado | 712 | 16 | 0.003 | 6 | 67.98 | 48.10 | 58.30 | 51.33 |
| Oscar reservado | 856 | 16 | 0.003 | 19 | 81.78 | 86.09 | 82.41 | 81.34 |

Media aritmética por sujeto: accuracy 82.27 %, precision 77.11 %, recall 79.25 %, F1 76.57 %. Desviación de F1 entre sujetos 18.97 puntos (ddof=0).

LOSO consolidado: accuracy 83.29 %, precision 86.99 %, recall 83.04 %, F1 82.63 %. Cada ventana se predice una vez por un modelo que excluyó su sujeto. No es la media entre sujetos ni un quinto modelo.

## Trotar frente a Correr

| Prueba | Trotar→Correr / real Trotar | Correr→Trotar / real Correr | Correr correcto / soporte | Aciertos exactos entre ambas % |
|---|---:|---:|---:|---:|
| Al azar por sesión | 72/152 | 0/114 | 114/114 | 72.93 |
| Gabriel reservado | 0/179 | 13/174 | 161/174 | 96.32 |
| Joaquín reservado | 0/154 | 27/28 | 1/28 | 82.97 |
| Oscar reservado | 2/167 | 62/170 | 108/170 | 81.01 |
| LOSO consolidado | 2/500 | 102/372 | 270/372 | 87.61 |

No se garantiza separación por ejecutar Correr a mayor velocidad: no se midieron velocidades ni se usan como características. S02 Correr conserva solo 28 ventanas completas por rango/fragmentación; su menor soporte limita esa evaluación y no se compensa inventando o interpolando muestras. Cuando S02 está reservado, esas 28 ventanas son prueba y no entrenamiento. Las confusiones con otras clases también son errores y figuran en las matrices completas.

## Quieto

| Prueba | Precision % | Recall % | F1 % | Soporte |
|---|---:|---:|---:|---:|
| Al azar por sesión | 0.00 | 0.00 | 0.00 | 173 |
| Gabriel reservado | 100.00 | 100.00 | 100.00 | 175 |
| Joaquín reservado | 49.86 | 100.00 | 66.54 | 180 |
| Oscar reservado | 70.04 | 95.05 | 80.65 | 182 |
| LOSO consolidado | 67.43 | 98.32 | 80.00 | 537 |

## Lectura de los errores

- La fusión no mejora uniformemente a las redes individuales: F1 al azar 52,63 % y media entre sujetos 76,57 %, frente a 59,92 % y 77,56 % de la CNN GAF registrada. Son resultados de las configuraciones prefijadas, no prueba de superioridad general de una arquitectura.
- Al azar: 72/152 ventanas de Trotar se predicen Correr, 151/187 de Caminar se predicen Quieto y las 173 de Quieto se predicen Caminar. No se oculta el mal resultado tras el buen desempeño de S01.
- S02 reservado: solo 1/28 ventanas de Correr es correcta; 27 se confunden con Trotar. Las 181 de Caminar se predicen Quieto. El buen recall de Trotar no significa que ambas actividades se distingan en esa persona.
- S03 reservado: 62/170 ventanas de Correr se predicen Trotar y 74/183 de Caminar se predicen Quieto. No se reajustaron hiperparámetros o particiones tras observar estos fallos.

## Artefactos y verificación

- Cuatro modelos externos y 32 checkpoints internos con ambos preprocesamientos, pesos, optimizador, RNG, arquitectura, historial y candidato. Se guarda toda la búsqueda, incluidos candidatos descartados.
- Pesos FP32 adicionales NumPy; predicciones CSV y salidas NPZ, hashes de las parejas de prueba, matrices CSV/PNG/PDF, curvas, configuración, entorno y código archivados.
- Se recargaron todos los modelos, se verificaron ambos ajustes de normalización solo contra entrenamiento y se reconstruyó la selección interna. Se reprodujeron exactamente 3202 predicciones, logits y probabilidades; los pesos NumPy coinciden.
- Los GAF de prueba coinciden exactamente con la representación de la CNN anterior para las mismas ventanas/particiones. Esta comparación se hace después de entrenar, sin reutilizar pesos ni escalados externos dentro de validación interna.
- Los datos protegidos y todos los artefactos ML/GAF/LSTM previos permanecen intactos. Pasaron las dos pruebas iniciales de alineación y flujo de gradientes a ambas ramas. Son pruebas de software y lectura del dataset existente, no nuevas mediciones.

## Alcance de cierre y pendientes

Esta etapa completa el sexto modelo. El cierre global exige además la auditoría de las 24 evaluaciones, publicada en una carpeta separada: misma fuente, ventanas, índices, clases, soportes y definiciones de métricas; recarga y comparación de predicciones de todos los modelos. Un valor bajo de F1 es un resultado y no se oculta como fallo de ejecución.

Los resultados provienen de las configuraciones y semillas registradas con solo tres sujetos y ventanas solapadas dentro de cada sesión. No se afirma que concatenar redes mejore necesariamente los clasificadores individuales. Los modelos son instancias de evaluación, no un modelo de despliegue reajustado con todos los sujetos.

La futura C debe conservar las dos transformaciones, GASF32, los 400 pasos LSTM, orden de compuertas, concat CNN32/LSTM16 y capas densas. Exportación C, equivalencia prueba_pc y B1/B2 siguen pendientes. No se conectó hardware.
