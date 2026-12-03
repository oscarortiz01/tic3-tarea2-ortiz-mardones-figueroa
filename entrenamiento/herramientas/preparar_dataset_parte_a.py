#!/usr/bin/env python3
"""Exporta ventanas aprobadas ax/ay/az y planifica particiones; no entrena modelos."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'inferencia/raspberry_pi'))
from classification_inputs import INPUT_COLUMNS,acceleration_window
from sessions import ACTIVITIES
from cerrar_revision_dataset import iter_reviewed_windows


def partition_plan(subjects, sessions, labels, seed=20261118):
    subjects=np.asarray(subjects);sessions=np.asarray(sessions);labels=np.asarray(labels)
    if not (len(subjects)==len(sessions)==len(labels)) or not len(subjects):
        raise ValueError('Índices de ventanas incompatibles.')
    for sid in np.unique(sessions):
        mask=sessions==sid
        if len(np.unique(subjects[mask]))!=1 or len(np.unique(labels[mask]))!=1:
            raise ValueError('Una sesión mezcla personas o etiquetas.')
    rng=np.random.default_rng(seed);test_sessions=[]
    for label in np.unique(labels):
        groups=np.unique(sessions[labels==label]);groups=rng.permutation(groups)
        if len(groups)<2:raise ValueError('No hay sesiones suficientes para dividir una clase sin fuga.')
        goal=max(1,round(np.count_nonzero(labels==label)*.2));selected=0
        for sid in groups[:-1]:
            test_sessions.append(str(sid));selected+=np.count_nonzero(sessions==sid)
            if selected>=goal:break
    test=np.flatnonzero(np.isin(sessions,test_sessions));train=np.flatnonzero(~np.isin(sessions,test_sessions))
    def fold(train,test):
        assert not set(train)&set(test)
        assert not set(sessions[train])&set(sessions[test])
        return dict(train_indices=train.tolist(),test_indices=test.tolist(),
                    train_subjects=np.unique(subjects[train]).tolist(),test_subjects=np.unique(subjects[test]).tolist(),
                    train_sessions=np.unique(sessions[train]).tolist(),test_sessions=np.unique(sessions[test]).tolist(),
                    class_counts={str(label):dict(train=int(np.count_nonzero(labels[train]==label)),test=int(np.count_nonzero(labels[test]==label))) for label in np.unique(labels)})
    random=fold(train,test);loso=[]
    for subject in np.unique(subjects):
        test=np.flatnonzero(subjects==subject);train=np.flatnonzero(subjects!=subject)
        if not len(train):raise ValueError('Se requieren más personas para evaluar por sujeto.')
        item=fold(train,test);item['held_out_subject']=str(subject);loso.append(item)
    return dict(seed=seed,random_grouped_by_session=random,leave_one_subject_out=loso,
                overlap_policy='Toda sesión va a un único lado; nunca repartir ventanas solapadas entre entrenamiento y prueba.',
                preprocessing_policy='Ajustar normalización, selección de características y escalado de GAF solo con entrenamiento de cada partición. Validación de hiperparámetros dentro de entrenamiento, agrupada por sesión o por sujeto; prueba reservada.',
                model_training=False)


def prepare(reviewed_root, output):
    reviewed_root,output=Path(reviewed_root).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('La preparación existente no se sobrescribe.')
    if not output.is_relative_to(PROJECT) or output.is_relative_to(reviewed_root) or output.is_relative_to(PROJECT/'sensores'):
        raise ValueError('La salida debe estar en Tarea 2 y separada de originales/revisiones.')
    subjects=['S01','S02','S03'];review_hashes={}
    for subject in subjects:
        path=reviewed_root/subject/'revision.json';manifest=json.loads(path.read_text())
        if manifest.get('status')!='closed' or not manifest.get('dataset_complete'):
            raise ValueError('Dataset sin cierre completo: '+subject)
        review_hashes[subject]=hashlib.sha256(path.read_bytes()).hexdigest()
    inputs=[];index=[]
    for meta,rows in iter_reviewed_windows(reviewed_root,subjects):
        inputs.append(acceleration_window(rows))
        index.append(dict(index=len(index),subject=meta['sujeto'],label=meta['label'],session_id=meta['session_id'],
                          span_id=rows[0]['valid_span_id'],first_sample_id=rows[0]['sample_id'],last_sample_id=rows[-1]['sample_id'],
                          t_start_us=rows[0]['t_us'],t_end_us=rows[-1]['t_us']))
    if not inputs:raise ValueError('No hay ventanas aprobadas.')
    x=np.stack(inputs);labels=np.asarray([row['label'] for row in index]);people=np.asarray([row['subject'] for row in index]);sessions=np.asarray([row['session_id'] for row in index])
    plan=partition_plan(people,sessions,labels)
    output.mkdir(parents=True)
    np.savez_compressed(output/'ventanas_acelerometro.npz',X=x,labels=labels,subjects=people,sessions=sessions)
    with (output/'indice_ventanas.csv').open('w',newline='',encoding='utf8') as target:
        writer=csv.DictWriter(target,fieldnames=list(index[0]));writer.writeheader();writer.writerows(index)
    (output/'particiones.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    profile=dict(status='prepared_no_training',input_columns=list(INPUT_COLUMNS),unit_acc='g',fs_hz=200,range_g=8,
                 window_samples=400,step_samples=200,shape=list(x.shape),dtype=str(x.dtype),gyroscope_used=False,
                 class_map={label:i for i,label in enumerate(ACTIVITIES)},review_manifest_sha256=review_hashes,
                 models=['Naive Bayes','Random Forest','SVM','CNN sobre GAF','LSTM','CNN+LSTM'],
                 representations='Características ML, GAF y secuencias derivados exclusivamente de ax/ay/az; nunca columnas del giroscopio.',
                 model_training=False,normalizer_fitted=False,
                 files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()})
    (output/'perfil.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2)+'\n')
    with np.load(output/'ventanas_acelerometro.npz',allow_pickle=False) as stored:
        assert stored['X'].shape==(len(index),400,3)
        assert np.array_equal(stored['X'],x)
    return profile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviewed-root',type=Path,default=PROJECT/'dataset_revisado')
    parser.add_argument('--output',type=Path,default=PROJECT/'entrenamiento/dataset_preparado/parte_a_20261118')
    args=parser.parse_args()
    print(json.dumps(prepare(args.reviewed_root,args.output),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
