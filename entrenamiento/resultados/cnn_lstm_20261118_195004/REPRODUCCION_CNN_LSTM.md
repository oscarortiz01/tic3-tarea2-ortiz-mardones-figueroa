# CNN+LSTM — fusión GASF y secuencia, exclusivamente PC

Resultados en
[`resultados/cnn_lstm_20261118_195004/INFORME_CNN_LSTM.md`](resultados/cnn_lstm_20261118_195004/INFORME_CNN_LSTM.md).
El sexto modelo recibe dos representaciones de la **misma ventana 400×3**:
GASF32 por eje y secuencia original normalizada. Solo ax/ay/az son entradas.

## Reproducción

Se reutiliza el entorno CPU `.venv_gaf`. Para recrearlo desde `proyecto_captura`:

```sh
python3 -m venv .venv_gaf
.venv_gaf/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r entrenamiento/requirements_fusion.lock.txt
.venv_gaf/bin/python -m unittest discover -s entrenamiento -p test_fusion.py -v
.venv_gaf/bin/python entrenamiento/04_cnn_lstm.py --threads 4
```

El script imprime una carpeta nueva en `entrenamiento/resultados/` y no
sobrescribe ejecuciones anteriores. Para verificar sin volver a entrenar:

```sh
.venv_gaf/bin/python entrenamiento/verificar_fusion.py entrenamiento/resultados/cnn_lstm_20261118_195004
.venv_gaf/bin/python entrenamiento/generar_informe_fusion.py entrenamiento/resultados/cnn_lstm_20261118_195004
```

Para otra ejecución se sustituye la ruta. No se necesitan sensores, GPU ni
conexiones a Raspberry o ESP32. Los originales y resultados anteriores no se
modifican. Las fechas/duraciones pueden variar; se verifican las predicciones,
salidas y métricas con el entorno fijado.

## Modelo y ausencia de fuga

`cnn_lstm_fusion.py` contiene ambas ramas y sus preprocesamientos. La CNN utiliza
el mismo GASF 3×32×32 NCHW que la CNN individual, con PAA400→32. Su embedding
tiene 32 valores. La LSTM recibe 400×3 NTC, sin reducción temporal, y produce
un embedding de 16. La concatenación CNN32/LSTM16 se clasifica con Dense16/ReLU
y Dense5. Ambas ramas se entrenan conjuntamente desde cero en cada ajuste.

No se cargan pesos de los modelos individuales anteriores. Esos modelos
externos ya vieron todo el entrenamiento externo; usarlos como extractores
dentro de validación interna contaminaría dicha validación. Se reutiliza el
código de arquitectura y utilidades, conservando todos sus resultados anteriores.

Cada fit aprende mínimos/máximos GAF y media/std de secuencia exclusivamente
con su propio entrenamiento. Una única DataLoader mantiene juntas las dos
entradas de cada ventana. Los grupos internos de sesiones/sujetos y las cuatro
particiones externas son exactamente los de las etapas anteriores.

Rejilla prefijada de 16/32 unidades LSTM y learning rate 0,001/0,003. Se selecciona
por F1 macro interno y se fijan épocas antes de evaluar prueba. Se conservan
cuatro modelos externos y 32 checkpoints internos, optimizador/RNG, arquitectura,
preprocesamiento, pesos NumPy, historias, candidatos y resultados de prueba.

El verificador compara la representación GAF externa con la CNN anterior,
comprueba normalizadores y selección, recarga todos los checkpoints y reproduce
las predicciones y salidas de ambas ramas. Las pruebas incluyen alineación de
ventanas y gradientes no nulos en CNN y LSTM.

## Cierre comparativo separado

```sh
.venv_gaf/bin/python entrenamiento/auditar_seis_modelos.py --fusion-output entrenamiento/resultados/cnn_lstm_20261118_195004
```

Esta auditoría lee los resultados de los seis modelos y crea un cierre nuevo;
no escribe en sus carpetas. Comprueba sus 24 evaluaciones y publica comparación,
métricas, predicciones LOSO y evidencia de integridad. Los modelos guardados son
instancias de evaluación por partición; no se han reajustado aún modelos de
despliegue con todos los sujetos.

La futura exportación a C debe conservar ambas representaciones, normalizadores,
orden de compuertas y concatenación. Exportación, prueba_pc y B1/B2 siguen pendientes.
