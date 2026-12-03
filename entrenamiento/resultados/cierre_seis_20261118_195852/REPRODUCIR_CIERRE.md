# Reproducir el cierre de los seis modelos

Desde proyecto_captura, sin sensores ni conexiones remotas:

```sh
.venv_gaf/bin/python entrenamiento/auditar_seis_modelos.py --fusion-output entrenamiento/resultados/cnn_lstm_20261118_195004
.venv_gaf/bin/python entrenamiento/generar_cierre_seis.py RUTA_NUEVA_IMPRESA_POR_LA_AUDITORIA
```

La auditoría crea una carpeta nueva y no modifica las cuatro ejecuciones fuente.
Comprueba los 24 modelos, los manifiestos, los índices y sus preprocesamientos,
reproduce predicciones, y recalcula métricas y matrices. Para repetir entrenamiento
se siguen los README de cada etapa, usando nuevas carpetas; nunca se sobrescriben
resultados. Las semillas y requisitos exactos están archivados en cada ejecución.

Este cierre verifica entrenamiento/evaluación y guardado para el experimento.
Los modelos son instancias por partición. No sustituye exportación C, prueba_pc,
selección/reajuste de modelos de despliegue ni pruebas en Raspberry o ESP32.
