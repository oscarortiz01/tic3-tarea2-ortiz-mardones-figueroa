# Despliegue final y equivalencia C/Python — 19/11/2026

RF7 del enunciado corregido requiere exportar a C mediante script 05 y verificar equivalencia con `prueba_pc`. Se convirtieron los seis modelos completos solicitados: Naive Bayes, Random Forest, SVM, CNN sobre GAF, LSTM y CNN+LSTM. No exige entrenar variantes pequeñas diferentes para esta comprobación. No se conectó Raspberry ni ESP32. La limpieza y auditoría final de Parte A siguen pendientes.

## Procedencia y selección del paquete

Las 2453 ventanas válidas originales de S01/S02/S03, de 400×3, se utilizaron para seleccionar configuración dentro del entrenamiento total y reajustar los seis modelos. Se guardan en `nuevos/`, separados de los 24 modelos históricos de evaluación. `validacion_final_interna.json` conserva tres folds por sujeto: no comparten personas, sesiones ni ventanas solapadas entre fit y validación. Estos folds son selección interna, no nuevas pruebas externas. Todos los preprocesamientos finales se ajustaron con las 2453 ventanas.

Se reutilizaron las rejillas originales fijadas en código, sin elegirlas por las métricas de pruebas reservadas: NB seis valores de smoothing; RF ocho combinaciones, 200 árboles; SVM doce combinaciones C/gamma. CNN mantiene arquitectura y LR prefijados y selecciona épocas; LSTM/fusión usan cuatro candidatos de ancho16/32 × LR0,001/0,003. El criterio interno es F1 macro; DL refita desde cero durante ceil(mediana de mejores épocas del candidato). Se conservan búsquedas completas, historiales, checkpoints y semillas; no se retocaron tras comprobar C.

| Modelo | Configuración final seleccionada dentro de entrenamiento |
|---|---|
| Naive Bayes | var_smoothing=0,001 |
| Random Forest | 200 árboles, max_depth=None, min_samples_leaf=3, max_features=sqrt, balanced_subsample |
| SVM | RBF, C=0,1, gamma=0,01, class_weight=balanced, sin calibración |
| CNN GASF | LR=0,001; 16 épocas; 34357 parámetros |
| LSTM | 16 unidades; LR=0,003; 10 épocas |
| CNN+LSTM | 16 unidades recurrentes; LR=0,001; 14 épocas |

La política se fijó antes de observar resultados en `politica_previa.json`, SHA256 `49ddd6ba76065f57e833927093a4a86756fe33fd5d95608c5be0e36dff0a0394`. Indicador principal: media aritmética del F1 macro de seis algoritmos, peso 1/6. Ventaja suficiente: diferencia absoluta ≥0,03 y percentil pareado 95% de la diferencia excluyendo cero en el sentido del ganador; bootstrap de 2000 remuestreos de sesiones completas estratificados por clase, semilla 20261119. Soporte previo: ≥20 ventanas originales no solapadas por clase, ≥2 personas verificadas, ≥10 ventanas por persona/clase y ≥2 sesiones por clase. Se exige procedencia, etiquetas, calidad y ausencia de uso anterior en entrenamiento/selección/calibración de ambos paquetes.

**No hay un conjunto independiente adecuado entre los archivos disponibles.** Se inspeccionaron 49 sesiones fuente: 32 pertenecen al snapshot que ahora entrena los finales; las antiguas pruebas no pueden servir para compararlos. Las otras 17 son siete pilotos y diez comparaciones TCP/UDP, con revisiones pendientes. Trotar/Correr/Saltar/Quieto solo tienen S01 en esas capturas; no cumplen el soporte de dos personas. Incluso contando candidatos no aprobados, Quieto aporta 17 y Correr 16 ventanas no solapadas, por debajo de 20. Los pilotos tienen incidencias de cierre/identidad documentadas; no se inventó aprobación. Las comparaciones tuvieron uso previo para seleccionar transporte; no se confunde ese uso con un entrenamiento probado de clasificadores. `auditoria_conjunto_independiente.json` conserva hashes, correspondencias CSV/metadatos y calidad por sesión.

Por la regla solicitada se seleccionó **un único paquete: los seis nuevos**. No se mezclaron con los seis de azar, no se puntuó ningún paquete con los pilotos y no hay superioridad demostrada. La comparación independiente queda pendiente; no impide esta exportación. Si se utiliza un conjunto futuro para elegir paquete, será comparación/selección y no podrá presentarse después como prueba final adicional independiente del ganador.

Las métricas históricas de 24 instancias al azar/por sujeto evalúan el procedimiento en aquellas particiones y se conservan en el README central. No se atribuyen a los seis finales, cuyo ajuste ya incluye los antiguos tests. No se publican métricas de entrenamiento como estimaciones de generalización.

## Contrato C conservado

Entrada intercalada float32 `[ax0,ay0,az0,...,ax399,ay399,az399]`, **g**, 200 Hz, ±8 g. Clases 0 Caminar, 1 Trotar, 2 Correr, 3 Saltar, 4 Quieto. Avance externo 200 muestras/1 s. Las entradas no incorporan giroscopio, persona, sesión ni timestamps.

- ML: 35 características estadísticas/FFT400 por ax/ay/az y magnitud derivada; tres correlaciones, selección de varianza y escalador exactos. FFT centrada, DC retirado, resolución 0,5 Hz, energía rfft²/400. Estadísticos/ML float64. RF conserva todos sus 200 árboles y convierte las entradas a float32 antes de comparar umbrales, como sklearn. GaussianNB conserva varianzas regularizadas y priors; SVM conserva soportes, coeficientes y RBF exactos.
- SVM devuelve cinco márgenes OvR; la clase usa votos OvO con sus reglas de empate. No se trata argmax de los márgenes como sustituto de `predict`, ni se convierten en probabilidades.
- GASF32 conserva todos los 400 puntos de origen mediante PAA de 16 bloques de 13 y 16 de 12; límites raw finales por eje; escala [0,1], clip y eje constante→0,5; G=uᵢuⱼ−sqrt(1−uᵢ²)sqrt(1−uⱼ²). Orden NCHW 3×32×32. CNN completa, sin sustituir por señal cruda.
- LSTM conserva 400 pasos y tres ejes normalizados con media/std poblacional final; h/c cero por ventana; compuertas i/f/g/o, ambos biases y tanh/sigmoid. Fusión concatena CNN32 y LSTM16 en ese orden; ambas ramas exactas.
- Pesos neuronales y representaciones float32 conservados; acumulaciones C de convolución/densas en double con salida float32. FFT y ML en double. Constantes hexadecimales evitan pérdida al serializar pesos. No se cuantiza ni se cambia arquitectura/resolución.
- Salidas: clase 0..4, scores[5] y aux[10]. Aux contiene log-verosimilitudes NB, probabilidades RF, diez márgenes OvO SVM o cinco logits DL. Probabilidades/softmax no demuestran calibración. El runtime rechaza no finitos o cualquier |eje|≥7,84 g devolviendo −1; ID de modelo inválido devuelve −2. El llamante debe descartar sus salidas en esos casos. Continuidad, sesiones y origen de ventana deberán comprobarse antes de invocarlo; no son entradas predictoras.

API en `c_export/runtime_modelos.h`: `tic3_predict(model_id, raw1200, scores5, aux10)`. `aux` puede ser NULL; raw y scores deben ser buffers válidos de esos tamaños. IDs de modelo: NB0, RF1, SVM2, CNN3, LSTM4, fusión5. Constantes en `modelos_datos.h`; implementación sin Python, C11 y libm. OpenMP se usa únicamente en el ejecutable de prueba para repartir ventanas.

## prueba_pc: resultado numérico

Se compiló y ejecutó solo con GCC/CPU del PC. Entradas: **las mismas 2453 ventanas reales sin alterar**, con las cinco actividades y tres personas; todas las transformaciones C se compararon contra Python. Son datos de entrenamiento final usados como fixtures numéricos, no un test de clasificación independiente.

**14718/14718 clases coinciden; cero fallos numéricos.** Se recargaron los seis modelos y se reprodujeron exactamente las referencias Python guardadas, sin reentrenamiento. Características ML: máxima diferencia 3,98e−13; escalados ML: 1,15e−14; GASF y secuencias normalizadas: diferencia 0.

| Modelo | Máx. diferencia absoluta scores ML / logits DL | Máx. diferencia probabilidades DL | Clases iguales |
|---|---:|---:|---:|
| naive_bayes | 1.4210855e-14 | — | 2453/2453 |
| random_forest | 0 | — | 2453/2453 |
| svm | 2.6645353e-15 | — | 2453/2453 |
| cnn_gaf | 3.8146973e-05 | 2.5744502e-06 | 2453/2453 |
| lstm | 3.3259392e-05 | 9.7284225e-06 | 2453/2453 |
| cnn_lstm | 1.5258789e-05 | 2.0801631e-06 | 2453/2453 |

Criterio por valor fijado previamente: `abs(C−Python) ≤ atol+rtol*abs(Python)`, además de clases exactamente iguales en todas las ventanas. Features 1e−8/1e−8; escalado ML 1e−7/1e−8; scores ML 1e−8/1e−7; márgenes OvO SVM 1e−7/1e−7; preprocesamiento float32 2e−6/2e−6; logits DL 5e−4/5e−5; probabilidades DL 5e−5/5e−5 (atol/rtol). FFT/ML difieren por libm/orden de suma; las redes float32 acumulan redondeo de backend, especialmente en 400 recurrencias. Las tolerancias nunca excusan una clase distinta. No se cambiaron tras ver resultados.

No hubo fallos de compilación o equivalencia en esta ejecución. `prueba_pc_resultados/resultado_prueba_pc.json` contiene las 26 comprobaciones y tolerancias; `predicciones_y_diferencias.csv` conserva 14718 filas con ambas predicciones y diferencias; NPZ por algoritmo conserva scores; binarios guardan exactamente entradas/salidas de C. La etiqueta original se conserva para trazabilidad, no se usa para declarar una nueva accuracy o F1. `entorno_pc.json` conserva compilador/dependencias y tamaño del binario **de PC**, sin equipararlo a memoria o latencia de hardware.

## Rutas, hashes y reproducción

- Paquete seleccionado y no mezclado: `manifiesto_paquete_seleccionado.json`, con rutas/hashes de los seis modelos, transformaciones y configuraciones, snapshot, política, código, compilación y resultado de prueba_pc.
- `nuevos/<modelo>/`: modelo Python, preprocesamiento, configuración, selección interna y referencia numérica; los tres DL conservan pesos NPZ, arquitectura y ajustes/checkpoints.
- `c_export/`: header de constantes, runtime C/h, prueba_pc.c, ejecutable de PC, biblioteca compartida y log de compilación.
- `codigo/`: instantánea de scripts y módulos usados; `requirements.lock.txt`, `entorno_pc.json`; `documentacion_anterior/` conserva README/plan/estado previos a esta etapa.
- Inventarios previos: `datos_antes_sha256.json` y `evaluaciones_antes_sha256.json`. Se verificaron idénticos los **346 archivos de datos** y **843 artefactos históricos**, incluidos los 24 modelos y su consolidación. No se modificaron originales, revisiones ni particiones.

Desde `proyecto_captura`, repetir únicamente la verificación numérica sin entrenar:

```sh
.venv_gaf/bin/python entrenamiento/verificar_exportacion_pc.py entrenamiento/despliegue/paquete_20261119_203134
```

Ese comando ejecuta el binario C guardado, recarga Python y actualiza únicamente resultados numéricos/manifiesto de este paquete. Para recompilar sin cambiar pesos, desde `c_export/`:

```sh
gcc -std=c11 -O2 -ffp-contract=off -fPIC -shared runtime_modelos.c -lm -o libtic3_modelos.so
gcc -std=c11 -O2 -ffp-contract=off -fopenmp runtime_modelos.c prueba_pc.c -lm -o prueba_pc
./prueba_pc ../prueba_pc_resultados/entradas_reales_f32.bin salidas_nuevas.bin 2453 4
```

Los binarios de entradas/salidas usan float32/int32/float64 nativos little endian del PC documentado. La salida concatena clases int32[6,N], scores float64[6,N,5] y aux float64[6,N,10]. El verificador decodifica y compara cada bloque. Recompilar con otro compilador/flags requiere renovar hashes y volver a verificar, sin asumir equivalencia previa.

Para un reajuste futuro, crear una carpeta nueva con inventarios y política antes de ejecutar `preparar_despliegue.py`; después `05_exportar_a_c.py` y el verificador. Los scripts rechazan sobrescribir `nuevos/` y `c_export/`. No reejecutarlos sobre este paquete. Se conserva el paquete del azar original sin refit y sin alteraciones.

## Estado y límites

Quedan completados ajuste de seis versiones finales, selección íntegra por defecto, exportación C y equivalencia prueba_pc **en PC**. No hay comparación independiente válida ni superioridad demostrada; esa comparación sigue pendiente. La equivalencia comprobada se limita a estas entradas, dtypes, compilador y flags; no es una prueba matemática sobre toda señal posible.

La Parte A **no está cerrada**: faltan limpieza y auditoría final. No se borraron datos o respaldos. No se inició B1/B2. En hardware futuro habrá que comprobar compilación, RAM/flash/stack, latencia, continuidad y escala del sensor con estos modelos completos; no se han medido ni garantizado recursos o cadencia allí. Cualquier adaptación se identificará y volverá a verificarse sin sustituir silenciosamente modelos, GAF, FFT ni recurrencias.
