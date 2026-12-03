#!/usr/bin/env python3
"""Publica informe comparativo solo después de auditar 24/24 evaluaciones."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from protocolo_ml import CLASSES

PROTOCOLS={'azar_sesion':'Al azar por sesión','sujeto_S01':'S01 — Gabriel','sujeto_S02':'S02 — Joaquín','sujeto_S03':'S03 — Oscar'}
NAMES={'naive_bayes':'Naive Bayes','random_forest':'Random Forest','svm':'SVM',
       'cnn_gaf':'CNN sobre GAF','lstm':'LSTM','cnn_lstm':'CNN+LSTM'}


def read(path):return json.loads(path.read_text())


def generate(output):
    audit=read(output/'auditoria_cierre.json');assert audit['status']=='closed_verified_24_of_24'
    comparison=read(output/'comparacion_f1.json');rows=read(output/'evaluaciones_24.json')
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained');positions=np.arange(6);width=.19
    for i,(name,title) in enumerate(PROTOCOLS.items()):
        ax.bar(positions+(i-1.5)*width,[row[name] for row in comparison],width,label=title)
    ax.set(xticks=positions,xticklabels=[row['model'] for row in comparison],ylim=(0,1.05),ylabel='F1 macro',
           title='Seis modelos · Misma prueba por ventana, cinco clases y cuatro particiones')
    ax.grid(axis='y',alpha=.2);ax.legend(loc='upper center',ncols=4,fontsize=9)
    fig.savefig(output/'comparacion_f1.png',dpi=160);fig.savefig(output/'comparacion_f1.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,10),layout='constrained')
    for ax,(model,title) in zip(axes.flat,NAMES.items()):
        m=read(output/'loso_consolidado'/model/'metricas.json');matrix=np.asarray(m['confusion_matrix'])
        normalized=matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1)
        ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i in range(5):
            for j in range(5):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if normalized[i,j]>.5 else 'black')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=[c.capitalize() for c in CLASSES],
               yticklabels=[c.capitalize() for c in CLASSES],xlabel='Predicción',ylabel='Actividad real',
               title=f'{title} · F1 LOSO consolidado {m["f1_macro"]:.2%}')
        ax.tick_params(axis='x',rotation=45)
    fig.suptitle('Pruebas por sujeto consolidadas · Conteos; color normalizado por fila',fontsize=15)
    fig.savefig(output/'matrices_loso_seis.png',dpi=160);fig.savefig(output/'matrices_loso_seis.pdf');plt.close(fig)
    lines=['# Cierre de entrenamiento y evaluación de los seis modelos — Parte A','',
           '**Cerrados el entrenamiento de los seis modelos y sus evaluaciones al azar y por sujeto: 24/24 verificadas.** Seis modelos × una prueba al azar agrupada por sesión y tres pruebas reservando un sujeto completo. El guardado de estas instancias de evaluación también está cerrado.',
           '',
           'Trabajo realizado únicamente en PC y Tarea 2. Originales, revisiones, snapshot, particiones y todos los resultados anteriores permanecen intactos. No se conectaron ni actualizaron Raspberry o ESP32. C/prueba_pc y B1/B2 no se ejecutaron.',
           '', '## Qué se comprobó para declarar comparabilidad', '',
           '- Misma fuente verificada: 2453 ventanas de 400 muestras, ax/ay/az en g, 200 Hz y ±8 g. Ningún giroscopio, persona, sesión o timestamp como entrada predictora. Las etiquetas son objetivos supervisados, no características.',
           '- Exactamente los mismos índices de entrenamiento/prueba, personas reservadas, sesiones, orden de ventanas y soportes por clase en cada evaluación externa.',
           '- Mismas cinco clases y orden de matrices: Caminar, Trotar, Correr, Saltar y Quieto. Accuracy global y precision/recall/F1 macro con zero_division=0; F1 ponderado y métricas por clase también conservados.',
           '- Agrupaciones internas excluyen prueba y no mezclan sesiones. En LOSO tampoco mezclan sujetos. Los preprocesamientos finales fueron recalculados exclusivamente con entrenamiento y coinciden con los guardados.',
           '- ML usa características fijas y pipelines; CNN usa GASF32; LSTM usa secuencias 400×3; CNN+LSTM fusiona ambos. Estas diferencias de representación son explícitas y propias de cada modelo. Comparabilidad no significa idéntica arquitectura o presupuesto de búsqueda.',
           '- Se recargaron los 24 modelos guardados, se reprodujeron 19212 predicciones externas y se recalcularon matrices, accuracy, precision, recall, F1 y soportes. En DL también coinciden los logits y probabilidades archivados.',
           '- Se verificaron hashes de los modelos, preprocesamiento, código ejecutado, configuraciones y manifiestos. La auditoría no escribe en las carpetas fuente; los informes de cierre están separados.',
           '', '## F1 macro comparable (%)', '',
           '| Modelo | Al azar/sesión | S01 reservado | S02 reservado | S03 reservado | Media por sujeto | LOSO consolidado |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in comparison:
        lines.append('| '+row['model']+' | '+' | '.join(f'{100*row[key]:.2f}' for key in list(PROTOCOLS)+['mean_subject_f1','pooled_loso_f1'])+' |')
    lines+=['',
            'La media por sujeto da el mismo peso a cada persona. LOSO consolidado junta las 2453 predicciones, cada una obtenida con un modelo que excluyó a ese sujeto. No es la media de F1 entre personas ni un modelo adicional.',
            '', '## Las 24 evaluaciones: métricas de prueba (%)', '',
            '| Modelo | Prueba | Ventanas | Accuracy | Precision macro | Recall macro | F1 macro |',
            '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["model_name"]} | {PROTOCOLS[row["evaluation"]]} | {row["n_test"]} | '+
                     ' | '.join(f'{100*row[key]:.2f}' for key in ('accuracy','precision_macro','recall_macro','f1_macro'))+' |')
    lines+=['', '## Trotar frente a Correr: LOSO consolidado', '',
            '| Modelo | Trotar→Correr / real Trotar | Correr→Trotar / real Correr | Aciertos exactos entre ambas % |',
            '|---|---:|---:|---:|']
    for model,title in NAMES.items():
        m=read(output/'loso_consolidado'/model/'metricas.json');pair=m['trotar_correr']
        lines.append(f'| {title} | {pair["trotar_predicted_correr"]}/{pair["trotar_support"]} | {pair["correr_predicted_trotar"]}/{pair["correr_support"]} | {100*pair["accuracy_on_these_true_classes"]:.2f} |')
    lines+=['',
            'La medida de aciertos en ambas clases también penaliza predicciones de terceras actividades. Los resultados no garantizan separación por correr a mayor velocidad; no se midieron velocidades. S02 Correr tiene solo 28 ventanas completas por rango y fragmentación documentados: no se interpoló ni se cambió el conjunto para compensarlo.',
            '', '## Ejecuciones faltantes, fallos y conservación', '',
            'La comprobación no encontró ejecuciones externas faltantes ni fallos demostrados de recarga, índices, normalización o métricas. La ejecución faltante al comenzar era CNN+LSTM, que se completó en las cuatro particiones. No fue necesario repetir ni reemplazar resultados anteriores. Las configuraciones con rendimiento bajo permanecen registradas como resultados reales.',
            '',f'Permanecen intactos {audit["protected_files_unchanged"]} archivos de datos protegidos y {audit["model_artifact_files_unchanged"]} archivos de las ejecuciones fuente. Los manifiestos y rutas exactas están en auditoria_cierre.json y modelos_fuente_sha256.json.',
            '', '## Alcance del cierre y pendientes', '',
            'Se cierran entrenamiento, evaluación al azar, las tres evaluaciones por sujeto y guardado de los seis modelos para este experimento. Son 24 modelos ajustados en los entrenamientos de sus particiones; no se ha seleccionado ni reajustado un modelo de despliegue con todos los sujetos.',
            '',
            'Quedan pendientes preparación/exportación a C y equivalencia con prueba_pc; después se abordará inferencia en equipos destino. No se midieron aquí latencia o memoria de Raspberry/ESP32. No se inició B1/B2. La Parte A completa no está cerrada hasta resolver los entregables restantes.',
            '',
            'Solo hay tres sujetos y ventanas solapadas. No se afirma significancia estadística ni se consideran miles de ventanas como miles de personas. Las búsquedas y presupuestos prefijados varían entre modelos; las métricas describen esas configuraciones y no un óptimo universal. No se ocultaron errores ni se modificó prueba para elevar resultados.',
            '', '## Archivos de cierre', '',
            '- auditoria_cierre.json: condiciones y evidencia del cierre 24/24, rutas fuente y hashes.',
            '- evaluaciones_24.csv/json: accuracy, precision, recall, F1, soportes e índices de referencia por evaluación.',
            '- comparacion_f1.csv/json y comparacion_f1.png/pdf: comparación por los cuatro protocolos, media entre sujetos y consolidación.',
            '- loso_consolidado/: predicciones, métricas y matrices recalculadas por modelo. matrices_loso_seis.png/pdf reúne las seis.',
            '- modelos_fuente_sha256.json y entradas_sha256.json: integridad de todos los resultados y datos protegidos. Los informes individuales y sus artefactos permanecen en las carpetas fuente.', '']
    (output/'CIERRE_SEIS_MODELOS.md').write_text('\n'.join(lines))
    print('Informe comparativo y cierre de seis modelos guardados en',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    generate(parser.parse_args().output.resolve())
