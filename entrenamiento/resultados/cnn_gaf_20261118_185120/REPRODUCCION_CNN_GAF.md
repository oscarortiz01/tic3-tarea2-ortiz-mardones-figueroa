# CNN sobre GAF — Parte A, exclusivamente PC

La ejecución verificada está en
[`resultados/cnn_gaf_20261118_185120/INFORME_CNN_GAF.md`](resultados/cnn_gaf_20261118_185120/INFORME_CNN_GAF.md).
Solo se entrenó CNN GAF. Los modelos ML previos no se alteraron; LSTM y
CNN+LSTM permanecen pendientes. No se conectó ni actualizó hardware.

## Entorno y reproducción

Desde `proyecto_captura`, en PC con Python 3.14.4:

```sh
python3 -m venv .venv_gaf
.venv_gaf/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r entrenamiento/requirements_gaf.lock.txt
.venv_gaf/bin/python -m unittest discover -s entrenamiento -p test_gaf.py -v
.venv_gaf/bin/python entrenamiento/02_cnn_gaf.py --threads 4
```

El script crea una carpeta nueva bajo `entrenamiento/resultados/` e imprime su
ruta. Nunca sobrescribe un entrenamiento existente. No necesita sensores,
conexiones remotas ni GPU. Conserva el entorno previo `.venv_ml`.

Para verificar y publicar el informe de la ejecución guardada sin entrenar:

```sh
.venv_gaf/bin/python entrenamiento/verificar_cnn_gaf.py entrenamiento/resultados/cnn_gaf_20261118_185120
.venv_gaf/bin/python entrenamiento/generar_informe_gaf.py entrenamiento/resultados/cnn_gaf_20261118_185120
```

Para una nueva ejecución, sustituir la ruta por la que indique el entrenamiento.
Las duraciones y fechas pueden variar; las predicciones y sus métricas son el
contrato reproducible comprobado. El snapshot fuente y sus particiones no se
regeneran ni se modifican.

## Contrato de representación y modelo

`gaf_representacion.py` define GASF por eje con PAA 400→32. Una imagen lógica
32×32×3 equivale al tensor float32 3×32×32 en orden NCHW, canales ax, ay, az.
Los límites min/max raw se aprenden solo de entrenamiento de cada ajuste y se
guardan en su `preprocesamiento.json`. La transformación no usa metadatos,
giroscopio ni normalización independiente por ventana.

Cada archivo `gaf_todas_ventanas.npz` contiene `gaf` y `window_indices`. Tiene
una transformación distinta según el ajuste externo; no se deben intercambiar
los GAF o límites de dos modelos. Las ventanas originales siguen siendo 400×3.

`cnn_gaf_modelo.py` implementa la arquitectura fija SmallGafCNN_v1. Los checkpoints
`modelo.pt` contienen pesos, optimizador y estado RNG, además de época y semilla.
Para predecir se carga con `torch.load(..., map_location='cpu', weights_only=True)`,
se instancia SmallGafCNN, se cargan los pesos y se aplica el GafTransform del
mismo directorio. `verificar_cnn_gaf.py` ejecuta y comprueba todo ese recorrido.

Se usa validación interna agrupada para elegir épocas, con escalado ajustado
de nuevo dentro de cada entrenamiento interno. El refit externo utiliza solo el
entrenamiento durante un número fijo de épocas seleccionado antes de la prueba.
La prueba no determina early stopping, límites ni arquitectura.

## Exportación posterior

`pesos_fp32.npz` permite inspeccionar los pesos sin depender de la serialización
PyTorch. No es por sí mismo una exportación a C. El informe describe operadores,
órdenes, tamaños y fórmula GASF que deberá conservar la futura implementación.
Todavía faltan exportación C, verificación `prueba_pc` y mediciones en equipos
destino. No se ha sustituido la representación para facilitar esos pasos.
