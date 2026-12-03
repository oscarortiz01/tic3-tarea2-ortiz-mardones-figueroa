# LSTM — Parte A, únicamente PC

La ejecución está en
[`resultados/lstm_20261118_193911/INFORME_LSTM.md`](resultados/lstm_20261118_193911/INFORME_LSTM.md).
La LSTM utiliza las secuencias originales **400×3 ax/ay/az**, sin GAF, PAA,
truncamiento ni reducción temporal. No se entrenó CNN+LSTM ni se accedió a hardware.
Se preservan los resultados de los tres ML y de CNN sobre GAF.

## Entorno y reproducción

Se reutiliza `.venv_gaf`, que ya contiene PyTorch CPU, sin cambiar paquetes ni
el entorno `.venv_ml`. Para crear el mismo entorno desde cero, desde
`proyecto_captura`, con Python 3.14.4:

```sh
python3 -m venv .venv_gaf
.venv_gaf/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r entrenamiento/requirements_lstm.lock.txt
```

Para ejecutar las pruebas y un entrenamiento nuevo:

```sh
.venv_gaf/bin/python -m unittest discover -s entrenamiento -p test_lstm.py -v
.venv_gaf/bin/python entrenamiento/03_lstm.py --threads 4
```

El entrenamiento crea e imprime una carpeta nueva bajo `entrenamiento/resultados/`;
rechaza rutas existentes. No modifica el snapshot ni sus particiones y no usa
datos sintéticos como sustituto del dataset. Las pruebas unitarias usan señales
artificiales exclusivamente como fixtures de software identificados.

Para verificar la ejecución guardada y generar su informe, sin volver a entrenar:

```sh
.venv_gaf/bin/python entrenamiento/verificar_lstm.py entrenamiento/resultados/lstm_20261118_193911
.venv_gaf/bin/python entrenamiento/generar_informe_lstm.py entrenamiento/resultados/lstm_20261118_193911
```

Para otra ejecución, sustituir solo la ruta de resultados. Fechas y duraciones
pueden variar; se comprueban predicciones, métricas, salidas y configuración.

## Contrato y selección sin fuga

`lstm_secuencias.py` define la normalización por eje sobre entrenamiento y
SmallSequenceLSTM. Recibe float32 en orden N×400×3. Normaliza con media y std
poblacional por eje aprendidas en el entrenamiento correspondiente, sin
normalización por ventana. El orden temporal y las 400 muestras se conservan.
Los parámetros se guardan en `preprocesamiento.json` con los índices usados.

La arquitectura es una LSTM unidireccional de una capa, 16 o 32 unidades, último
estado oculto → Dense 16 → ReLU → Dense 5 logits. h0 y c0 son cero por ventana y
no se reutilizan entre ventanas, sesiones o llamadas. No se calculan imágenes
GAF. Se reutilizan funciones genéricas de métricas y predicción de los scripts
anteriores; no se entrena ni combina una CNN.

La rejilla es unidades {16,32} × learning rate {0,001;0,003}. Dos folds internos
agrupados por sesión para la evaluación al azar y por sujeto para LOSO. Cada
ajuste aprende su propio normalizador. Selección por media de F1 macro interno;
early stopping interno de máximo 30 épocas, paciencia 6 y min_delta 0,0001.
El refit externo usa todos los datos de entrenamiento durante ceil(mediana de
las mejores épocas del candidato elegido). La prueba externa no participa.

Cada directorio de evaluación conserva cuatro candidatos × dos checkpoints
internos, todos sus preprocesamientos e historiales, selección y refit final.
`modelo.pt` contiene pesos, optimizador, estados RNG, época, semilla y candidato.
`pesos_fp32.npz` conserva los pesos fuera de la serialización PyTorch.

## Verificación y exportación pendiente

El verificador recarga todos los checkpoints, comprueba los normalizadores
contra sus ventanas de entrenamiento y reconstruye la elección de parámetros
y épocas desde las validaciones internas. Reproduce las predicciones y salidas
guardadas y recalcula métricas. Una recurrencia independiente NumPy de 400 pasos
comprueba una ventana real por partición contra PyTorch.

La futura C debe respetar normalización, 400 pasos, reinicio de estados y orden
de compuertas i/f/g/o, ambos biases de PyTorch y capas densas. La referencia
NumPy y `caso_recurrencia_numpy.npz` facilitan esa comprobación; no constituyen
una exportación C ni `prueba_pc`. No hay mediciones en Raspberry/ESP32.

Quedan pendientes CNN+LSTM, cierre comparativo de los seis y exportación/prueba_pc.
