#!/usr/bin/env python3
"""Auditoría de SOLO LECTURA de las 24 evaluaciones; publica cierre separado."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import csv
from datetime import datetime
from importlib import import_module
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score,precision_score,recall_score,classification_report
from caracteristicas import AccelerationFeatures
from cnn_gaf_modelo import SmallGafCNN,predict,seed_all
from cnn_lstm_fusion import FusionCNNLSTM,FusionPreprocessor,predict_fusion
from gaf_representacion import GafTransform
from lstm_secuencias import SmallSequenceLSTM,SequenceNormalizer
from protocolo_ml import PROJECT,DATASET,CLASSES,hash_inventory,inner_folds,load_snapshot,protected_hashes,sha
utils=import_module('01_clasificadores_clasicos')
RESULTS=PROJECT/'entrenamiento/resultados'
ML=RESULTS/'ml_20261118_163828'
CNN=RESULTS/'cnn_gaf_20261118_185120'
LSTM=RESULTS/'lstm_20261118_193911'
NAMES={'naive_bayes':'Naive Bayes','random_forest':'Random Forest','svm':'SVM',
       'cnn_gaf':'CNN sobre GAF','lstm':'LSTM','cnn_lstm':'CNN+LSTM'}


def read(path):return json.loads(path.read_text())


def inventory(roots):
    return {(root.relative_to(PROJECT) / name).as_posix(): digest
            for root in roots for name, digest in hash_inventory(root).items()}


def check_scaler(state,expected):
    np.testing.assert_array_equal(state.mean,expected.mean)
    np.testing.assert_array_equal(state.std,expected.std)
    np.testing.assert_array_equal(state.scale,expected.scale)
    assert state.n_windows==expected.n_windows


def check_internal(root,name,train,test,y,subjects,sessions,fold,seed):
    saved=read(root/name/'validacion_interna.json')
    assert saved['train_indices']==train.tolist() and saved['test_indices']==test.tolist()
    expected=inner_folds(train,y,subjects,sessions,fold.get('held_out_subject'),seed)
    assert len(saved['folds'])==len(expected)
    for actual,(f,v) in zip(saved['folds'],expected):
        fit,val=train[f],train[v]
        assert actual['fit_indices']==fit.tolist() and actual['validation_indices']==val.tolist()
        assert not set(sessions[fit])&set(sessions[val])
        assert not (set(fit)|set(val))&set(test)
        if fold.get('held_out_subject'):assert not set(subjects[fit])&set(subjects[val])


def audit(fusion,output):
    if output.exists() or not output.resolve().is_relative_to(RESULTS):
        raise ValueError('Salida de cierre nueva bajo entrenamiento/resultados/.')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);seed_all(20261118)
    x,y,subjects,sessions,index,plan,folds=load_snapshot()
    roots=[ML,CNN,LSTM,fusion];before=protected_hashes();models_before=inventory(roots)
    evidence=[]
    for root in roots:
        config=read(root/'configuracion.json');assert config['status']=='completed'
        assert config['external_partitions_sha256']==sha(DATASET/'particiones.json')
        profile=config.get('profile_sha256',config.get('dataset_profile_sha256'))
        assert profile==sha(DATASET/'perfil.json')
        assert read(root/'verificacion_resultados.json')['status']=='verified'
        manifest=read(root/'artefactos_sha256.json')
        assert all(sha(root/name)==h for name,h in manifest.items())
        sources=config.get('source_sha256',config.get('code_sha256'))
        assert all(sha(root/'codigo'/name)==h for name,h in sources.items())
        evidence.append(dict(run=str(root.relative_to(PROJECT)),artifact_files=len(manifest),
                             manifest_sha256=sha(root/'artefactos_sha256.json'),configuration_sha256=sha(root/'configuracion.json')))
    features=AccelerationFeatures().transform(x)
    rows=[];pooled={name:np.full(len(y),-1,dtype=int) for name in NAMES};checked=0
    models=[(name,ML,name) for name in ('naive_bayes','random_forest','svm')]
    models += [('cnn_gaf',CNN,None),('lstm',LSTM,None),('cnn_lstm',fusion,None)]
    for name,fold in folds:
        train=np.asarray(fold['train_indices']);test=np.asarray(fold['test_indices'])
        for root in roots:check_internal(root,name,train,test,y,subjects,sessions,fold,plan['seed'])
        for model,root,subdirectory in models:
            folder=root/name if subdirectory is None else root/name/subdirectory
            metric=read(folder/'metricas.json')
            assert metric['class_order']==list(CLASSES) and metric['n_test']==len(test) and metric['n_train']==len(train)
            if root==ML:
                network=joblib.load(folder/'modelo.joblib')
                keep=network.named_steps['variance'].get_support();scaler=network.named_steps['scaler']
                np.testing.assert_array_equal(keep,features[train].var(axis=0)>0)
                np.testing.assert_allclose(scaler.mean_,features[train][:,keep].mean(axis=0),rtol=1e-11,atol=1e-10)
                np.testing.assert_allclose(scaler.var_,features[train][:,keep].var(axis=0),rtol=1e-10,atol=1e-10)
                assert int(scaler.n_samples_seen_)==len(train)
                pred=network.predict(x[test])
            else:
                state=read(folder/'preprocesamiento.json');assert state['fit_window_indices']==train.tolist()
                checkpoint=torch.load(folder/'modelo.pt',map_location='cpu',weights_only=True)
                if root==CNN:
                    norm=GafTransform.from_state(state);expected=GafTransform().fit(x[train])
                    np.testing.assert_array_equal(norm.minimum,expected.minimum);np.testing.assert_array_equal(norm.maximum,expected.maximum)
                    network=SmallGafCNN();network.load_state_dict(checkpoint['model_state'])
                    logits,prob,pred=predict(network,norm.transform(x)[test])
                elif root==LSTM:
                    norm=SequenceNormalizer.from_state(state);check_scaler(norm,SequenceNormalizer().fit(x[train]))
                    network=SmallSequenceLSTM(metric['selected_candidate']['hidden']);network.load_state_dict(checkpoint['model_state'])
                    logits,prob,pred=predict(network,norm.transform(x[test]))
                else:
                    norm=FusionPreprocessor.from_state(state);expected=FusionPreprocessor().fit(x[train])
                    np.testing.assert_array_equal(norm.gaf.minimum,expected.gaf.minimum)
                    np.testing.assert_array_equal(norm.gaf.maximum,expected.gaf.maximum);check_scaler(norm.sequence,expected.sequence)
                    network=FusionCNNLSTM(metric['selected_candidate']['hidden']);network.load_state_dict(checkpoint['model_state'])
                    logits,prob,pred=predict_fusion(network,*norm.transform(x[test]))
                with np.load(folder/'salidas_prueba.npz',allow_pickle=False) as stored:
                    np.testing.assert_array_equal(stored['test_indices'],test)
                    np.testing.assert_array_equal(stored['predictions'],pred)
                    np.testing.assert_array_equal(stored['logits'],logits)
                    np.testing.assert_array_equal(stored['probabilities'],prob)
            with (folder/'predicciones_prueba.csv').open() as handle:predictions=list(csv.DictReader(handle))
            assert [int(r['window_index']) for r in predictions]==test.tolist()
            assert [r['real'] for r in predictions]==[CLASSES[t] for t in y[test]]
            assert [r['predicho'] for r in predictions]==[CLASSES[t] for t in pred]
            for pos,r in zip(test,predictions):
                assert r['subject']==subjects[pos] and r['session_id']==sessions[pos]
                assert r['first_sample_id']==index[pos]['first_sample_id'] and r['last_sample_id']==index[pos]['last_sample_id']
            matrix=confusion_matrix(y[test],pred,labels=range(5));np.testing.assert_array_equal(matrix,metric['confusion_matrix'])
            with (folder/'matriz_confusion.csv').open() as handle:csv_matrix=list(csv.DictReader(handle))
            np.testing.assert_array_equal(matrix,[[int(row[label]) for label in CLASSES] for row in csv_matrix])
            recomputed=utils.metrics(y[test],pred)
            for key in ('accuracy','precision_macro','recall_macro','f1_macro','f1_weighted'):
                assert np.isclose(recomputed[key],metric[key],rtol=0,atol=1e-14)
            for label in CLASSES:
                for key in ('precision','recall','f1-score','support'):
                    assert np.isclose(recomputed['per_class'][label][key],metric['per_class'][label][key],rtol=0,atol=1e-14)
            rows.append(dict(model=model,model_name=NAMES[model],evaluation=name,n_train=len(train),n_test=len(test),
                             **{key:recomputed[key] for key in ('accuracy','precision_macro','recall_macro','f1_macro','f1_weighted')},
                             test_class_support=np.bincount(y[test],minlength=5).tolist(),source=str(folder.relative_to(PROJECT))))
            if fold.get('held_out_subject'):assert np.all(pooled[model][test]<0);pooled[model][test]=pred
            checked+=len(test)
            print(f'Verificado {model} / {name}: {len(test)} predicciones',flush=True)
    assert len(rows)==24 and checked==19212
    for model in NAMES:assert len([r for r in rows if r['model']==model])==4 and np.all(pooled[model]>=0)
    assert before==protected_hashes() and models_before==inventory(roots)
    output.mkdir(parents=True)
    utils.write_json(output/'modelos_fuente_sha256.json',models_before);utils.write_json(output/'entradas_sha256.json',before)
    utils.write_json(output/'evaluaciones_24.json',rows)
    csvrows=[r|dict(test_class_support=';'.join(map(str,r['test_class_support']))) for r in rows]
    utils.write_csv(output/'evaluaciones_24.csv',csvrows)
    comparison=[]
    for model,label in NAMES.items():
        selected=[r for r in rows if r['model']==model];per_subject=[r for r in selected if r['evaluation'].startswith('sujeto_')]
        combined=utils.metrics(y,pooled[model])
        if model in ('naive_bayes','random_forest','svm'):source=ML/'loso_consolidado'/model
        else:source={'cnn_gaf':CNN,'lstm':LSTM,'cnn_lstm':fusion}[model]/'loso_consolidado'
        original=read(source/'metricas.json');np.testing.assert_array_equal(combined['confusion_matrix'],original['confusion_matrix'])
        means={key:float(np.mean([r[key] for r in per_subject])) for key in ('accuracy','precision_macro','recall_macro','f1_macro')}
        for key,value in means.items():assert np.isclose(value,original['subject_macro_mean'][key],rtol=0,atol=1e-14)
        dest=output/'loso_consolidado'/model;dest.mkdir(parents=True)
        utils.write_json(dest/'metricas.json',combined|dict(subject_macro_mean=means))
        utils.save_predictions(dest/'predicciones_prueba.csv',np.arange(len(y)),pooled[model],y,index)
        utils.save_confusion(dest,combined,label+' · LOSO consolidado')
        comparison.append(dict(model=label,**{r['evaluation']:r['f1_macro'] for r in selected},
                               mean_subject_f1=means['f1_macro'],pooled_loso_f1=combined['f1_macro']))
    utils.write_json(output/'comparacion_f1.json',comparison);utils.write_csv(output/'comparacion_f1.csv',comparison)
    report=dict(status='closed_verified_24_of_24',six_model_training_closed=True,
                random_grouped_session_evaluation_closed=True,three_held_out_subject_evaluations_closed=True,
                six_model_saving_closed=True,models=list(NAMES.values()),evaluations_verified=24,
                predictions_reproduced=checked,protected_files_unchanged=len(before),model_artifact_files_unchanged=len(models_before),
                same_raw_snapshot=True,same_windows=True,same_400x3_acceleration_inputs=True,same_outer_indices=True,
                same_class_order=list(CLASSES),same_test_support=True,same_metric_definitions=True,
                inner_groups_and_training_scalers_verified=True,source_runs=evidence,missing_runs=[],demonstrated_failures=[],
                results_overwritten=False,scope='Evaluaciones de las configuraciones registradas; no implica desempeño mínimo ni cierre de exportación.',
                C_export_prueba_pc_closed=False,hardware_access=False,B1_B2_started=False)
    utils.write_json(output/'auditoria_cierre.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fusion-output',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=RESULTS/datetime.now().strftime('cierre_seis_%Y%m%d_%H%M%S'))
    args=parser.parse_args();audit(args.fusion_output.resolve(),args.output.resolve())
