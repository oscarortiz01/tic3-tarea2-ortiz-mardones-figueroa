#!/usr/bin/env python3
"""Fusión CNN-GASF + LSTM400, entrenamiento conjunto con validación interna."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import copy
import hashlib
from datetime import datetime
from importlib import import_module
import math
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from cnn_lstm_fusion import FusionPreprocessor,FusionCNNLSTM,architecture,predict_fusion
from cnn_gaf_modelo import seed_all
from protocolo_ml import PROJECT,DATASET,hash_inventory,inner_folds,load_snapshot,protected_hashes,sha

utils=import_module('01_clasificadores_clasicos')
write_json,write_csv=utils.write_json,utils.write_csv
GRID=[dict(id=f'h{h}_lr{lr:g}',hidden=h,learning_rate=lr) for h in (16,32) for lr in (.001,.003)]
MAX_EPOCHS=30
PATIENCE=6
MIN_DELTA=1e-4
BATCH=32
WEIGHT_DECAY=1e-4
GRAD_CLIP=1.
PREVIOUS=('ml_20261118_163828','cnn_gaf_20261118_185120','lstm_20261118_193911')


def previous_hashes():
    return {f'entrenamiento/resultados/{run}/{name}': digest for run in PREVIOUS
            for name, digest in hash_inventory(PROJECT/'entrenamiento/resultados'/run).items()}


def fit_fusion(x,y,folder,candidate,seed,epochs,validation=None):
    seed_all(seed);folder.mkdir(parents=True,exist_ok=True)
    model=FusionCNNLSTM(candidate['hidden'])
    optimizer=torch.optim.Adam(model.parameters(),lr=candidate['learning_rate'],weight_decay=WEIGHT_DECAY)
    counts=np.bincount(y,minlength=5)
    if np.any(counts==0):raise ValueError('Falta una clase en entrenamiento.')
    weights=(len(y)/(5*counts)).astype('float32')
    loss_fn=nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    generator=torch.Generator().manual_seed(seed+1337)
    loader=DataLoader(TensorDataset(torch.from_numpy(x[0]),torch.from_numpy(x[1]),torch.from_numpy(y.astype(np.int64))),
                      batch_size=BATCH,shuffle=True,generator=generator,num_workers=0,drop_last=False)
    history=[];best=-1.;best_epoch=0;best_state=None;stale=0;start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0.;seen=0
        for gaf,batch,target in loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(gaf,batch);loss=loss_fn(logits,target)
            if not torch.isfinite(loss):raise ValueError('Pérdida no finita.')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP);optimizer.step()
            loss_sum+=float(loss.detach())*len(batch);seen+=len(batch)
        row=dict(epoch=epoch,train_minibatch_loss=loss_sum/seen)
        if validation is not None:
            val_x,val_y=validation
            logits,_,pred=predict_fusion(model,*val_x)
            score=float(f1_score(val_y,pred,labels=range(5),average='macro',zero_division=0))
            with torch.no_grad():val_loss=float(loss_fn(torch.from_numpy(logits),torch.from_numpy(val_y.astype(np.int64))))
            row.update(validation_loss=val_loss,validation_accuracy=float(accuracy_score(val_y,pred)),validation_f1_macro=score)
            if score>best+MIN_DELTA:
                best=score;best_epoch=epoch;stale=0
                best_state=dict(model_state=copy.deepcopy(model.state_dict()),optimizer_state=copy.deepcopy(optimizer.state_dict()),
                                candidate=candidate,completed_epochs=epoch,seed=seed,class_weights=weights.tolist(),
                                torch_rng_state=torch.get_rng_state(),shuffle_rng_state=generator.get_state(),architecture='PairedGASFSequenceFusion_v1')
            else:stale+=1
        history.append(row)
        if epoch==1 or epoch%10==0:
            suffix=f'; val F1={row["validation_f1_macro"]:.4f}' if validation is not None else ''
            print(f'    {candidate["id"]}/{folder.name} época {epoch}: pérdida={row["train_minibatch_loss"]:.4f}{suffix}',flush=True)
        if validation is not None and stale>=PATIENCE:break
    if validation is not None:
        model.load_state_dict(best_state['model_state']);saved=best_state
    else:
        best_epoch=epochs
        saved=dict(model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),candidate=candidate,
                   completed_epochs=epochs,seed=seed,class_weights=weights.tolist(),torch_rng_state=torch.get_rng_state(),
                   shuffle_rng_state=generator.get_state(),architecture='PairedGASFSequenceFusion_v1')
    torch.save(saved,folder/'modelo.pt');write_csv(folder/'historia.csv',history)
    result=dict(candidate=candidate,seed=seed,best_epoch=best_epoch,epochs_executed=len(history),
                best_validation_f1=best if validation is not None else None,uses_validation=validation is not None,
                class_weights=weights.tolist(),train_windows=len(y),seconds=time.perf_counter()-start)
    write_json(folder/'ajuste.json',result)
    return model,result


def run(output,threads):
    if output.exists() or not output.resolve().is_relative_to(PROJECT/'entrenamiento/resultados'):
        raise ValueError('La salida debe ser nueva y estar en entrenamiento/resultados/.')
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    before=protected_hashes();previous=previous_hashes()
    x,y,subjects,sessions,index,plan,folds=load_snapshot();seed=int(plan['seed'])
    output.mkdir(parents=True);code=output/'codigo';code.mkdir()
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,code/path.name)
    shutil.copy2(Path(__file__).with_name('requirements_fusion.lock.txt'),output/'requirements_fusion.lock.txt')
    write_json(output/'entradas_sha256.json',before);write_json(output/'resultados_anteriores_sha256.json',previous)
    config=dict(status='running',started_at=datetime.now().astimezone().isoformat(),model='CNN+LSTM',input_shape=list(x.shape),
                input_columns=['ax','ay','az'],unit='g',fs_hz=200,range_g=8,tensor_order=dict(gaf='NCHW',sequence='NTC'),window_samples=400,
                sequence_temporal_reduction=False,gaf_paa_points=32,gaf_type='GASF',gaf_channels=['ax','ay','az'],grid=GRID,max_inner_epochs=MAX_EPOCHS,early_stopping_patience=PATIENCE,
                early_stopping_min_delta=MIN_DELTA,batch_size=BATCH,optimizer='Adam',weight_decay=WEIGHT_DECAY,
                gradient_clip_norm=GRAD_CLIP,class_weights='n_fit/(5*conteo_clase_fit)',
                normalization='Rama GASF con min/max raw por eje de fit; rama secuencia con media/std por eje de fit; sin ajuste global ni por ventana.',
                candidate_selection='Mayor media de mejores F1 macro de los dos folds internos; empate: primer candidato en rejilla.',
                epoch_selection='ceil(median(best_epoch de los dos folds internos del candidato seleccionado)); refit en todo train externo.',
                test_policy='Prueba excluida de normalización, early stopping y elección de arquitectura/learning rate.',
                inner_groups='Sesiones estratificadas para azar; sujetos para LOSO; mismos folds internos que etapas previas.',
                seed=seed,seed_policy='base+10000*particion+100*candidato+fold; refit base+10000*particion+9999',
                cpu_threads=threads,interop_threads=1,loader_workers=0,device='cpu',deterministic_algorithms=True,
                python=sys.version,torch_version=str(torch.__version__),numpy_version=np.__version__,
                available_cpus=os.cpu_count(),cpu_ram_bytes=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES'),
                external_partitions_sha256=sha(DATASET/'particiones.json'),profile_sha256=sha(DATASET/'perfil.json'),
                readonly_reference_sha256=sha(PROJECT.parent/'ML_TIC3/1_raspberry/entrenamiento/02_clasificadores_deep.py'),
                corrected_assignment_sha256=sha(PROJECT.parent/'TIC3_Tarea2_6_modelos_corregido (1).pdf'),
                source_sha256={p.name:sha(p) for p in code.glob('*.py')},
                forbidden_predictors=['gyroscope','subject','session','timestamps'],CNN_LSTM_trained=True,previous_weights_loaded=False,
                hardware_access=False,C_export_completed=False,prueba_pc_completed=False)
    write_json(output/'configuracion.json',config)
    summary=[];oof=np.full(len(y),-1,dtype=int);start=time.perf_counter()
    for outer,(name,fold) in enumerate(folds):
        folder=output/name;folder.mkdir()
        train=np.asarray(fold['train_indices']);test=np.asarray(fold['test_indices'])
        cv=inner_folds(train,y,subjects,sessions,fold.get('held_out_subject'),seed)
        audit=[]
        for n,(f,v) in enumerate(cv):
            fit,val=train[f],train[v]
            assert not (set(fit)|set(val))&set(test)
            audit.append(dict(fold=n,fit_indices=fit.tolist(),validation_indices=val.tolist(),
                              fit_sessions=np.unique(sessions[fit]).tolist(),validation_sessions=np.unique(sessions[val]).tolist(),
                              fit_subjects=np.unique(subjects[fit]).tolist(),validation_subjects=np.unique(subjects[val]).tolist()))
        write_json(folder/'validacion_interna.json',dict(train_indices=train.tolist(),test_indices=test.tolist(),folds=audit))
        print(f'{name}: train={len(train)}; prueba={len(test)}; {len(GRID)} candidatos × {len(cv)} folds internos',flush=True)
        candidates=[]
        for candidate_index,candidate in enumerate(GRID):
            fits=[]
            for inner,(f,v) in enumerate(cv):
                fitting,validation=train[f],train[v]
                dest=folder/'busqueda'/candidate['id']/f'fold_{inner}'
                dest.mkdir(parents=True)
                normalizer=FusionPreprocessor().fit(x[fitting])
                state=normalizer.state();state['fit_window_indices']=fitting.tolist();write_json(dest/'preprocesamiento.json',state)
                xf,xv=normalizer.transform(x[fitting]),normalizer.transform(x[validation])
                model,result=fit_fusion(xf,y[fitting],dest,candidate,seed+10000*outer+100*candidate_index+inner,MAX_EPOCHS,(xv,y[validation]))
                fits.append(result);del model,xf,xv
            record=dict(candidate=candidate,mean_validation_f1=float(np.mean([f['best_validation_f1'] for f in fits])),
                        std_validation_f1=float(np.std([f['best_validation_f1'] for f in fits])),
                        fold_scores=[f['best_validation_f1'] for f in fits],best_epochs=[f['best_epoch'] for f in fits])
            candidates.append(record)
            print(f'  {candidate["id"]}: F1 interno medio={record["mean_validation_f1"]:.4f}; épocas={record["best_epochs"]}',flush=True)
        chosen=max(candidates,key=lambda record:record['mean_validation_f1'])
        epochs=int(math.ceil(float(np.median(chosen['best_epochs']))));candidate=chosen['candidate']
        write_json(folder/'busqueda_interna.json',dict(candidates=candidates,selected_candidate=candidate,selected_epochs=epochs,
                   selection_metric='mean inner validation F1 macro; no outer test'))
        normalizer=FusionPreprocessor().fit(x[train]);state=normalizer.state();state['fit_window_indices']=train.tolist()
        write_json(folder/'preprocesamiento.json',state);write_json(folder/'arquitectura.json',architecture(candidate['hidden']))
        train_x=normalizer.transform(x[train])
        model,result_fit=fit_fusion(train_x,y[train],folder/'ajuste_final',candidate,seed+10000*outer+9999,epochs)
        shutil.copy2(folder/'ajuste_final/modelo.pt',folder/'modelo.pt')
        np.savez_compressed(folder/'pesos_fp32.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
        # Primer acceso a prueba para evaluar, después de selección y refit.
        test_x=normalizer.transform(x[test]);logits,probabilities,pred=predict_fusion(model,*test_x)
        np.savez_compressed(folder/'salidas_prueba.npz',logits=logits,probabilities=probabilities,predictions=pred,test_indices=test)
        write_json(folder/'entradas_prueba_sha256.json',dict(gaf_shape=list(test_x[0].shape),sequence_shape=list(test_x[1].shape),gaf_sha256=hashlib.sha256(test_x[0].tobytes()).hexdigest(),sequence_sha256=hashlib.sha256(test_x[1].tobytes()).hexdigest(),alignment='same window_indices for both branches'))
        result=utils.metrics(y[test],pred);result.update(model='CNN+LSTM',evaluation=name,n_train=len(train),
                selected_candidate=candidate,selected_epochs=epochs,best_inner_f1=chosen['mean_validation_f1'],seed=seed+10000*outer+9999,
                training_seconds=result_fit['seconds'])
        write_json(folder/'metricas.json',result);utils.save_predictions(folder/'predicciones_prueba.csv',test,pred,y,index)
        utils.save_confusion(folder,result,'CNN+LSTM · '+name)
        summary.append({k:result[k] for k in ('evaluation','n_test','accuracy','precision_macro','recall_macro','f1_macro','f1_weighted','selected_epochs','best_inner_f1')}
                       |dict(hidden=candidate['hidden'],learning_rate=candidate['learning_rate']))
        if fold.get('held_out_subject'):assert np.all(oof[test]<0);oof[test]=pred
        print(f'  PRUEBA {name}: F1={result["f1_macro"]:.4f}; accuracy={result["accuracy"]:.4f}; {candidate["id"]}; {epochs} épocas',flush=True)
        del model,train_x,test_x
    assert np.all(oof>=0)
    dest=output/'loso_consolidado';dest.mkdir()
    result=utils.metrics(y,oof);result.update(model='CNN+LSTM',evaluation='loso_consolidado',aggregation='Una predicción por ventana, reservando su sujeto.')
    result['subject_macro_mean']={k:float(np.mean([r[k] for r in summary[1:]])) for k in ('accuracy','precision_macro','recall_macro','f1_macro')}
    result['subject_macro_std_ddof0']={k:float(np.std([r[k] for r in summary[1:]])) for k in ('accuracy','precision_macro','recall_macro','f1_macro')}
    write_json(dest/'metricas.json',result);utils.save_predictions(dest/'predicciones_prueba.csv',np.arange(len(y)),oof,y,index)
    utils.save_confusion(dest,result,'CNN+LSTM · LOSO consolidado')
    write_json(output/'resumen_metricas.json',dict(folds=summary,loso=result));write_csv(output/'resumen_metricas.csv',summary)
    assert before==protected_hashes(),'Datos protegidos alterados'
    assert previous==previous_hashes(),'Resultados ML/GAF/LSTM previos alterados'
    write_json(output/'integridad_datos.json',dict(status='unchanged',protected_files=len(before),previous_model_files=len(previous),hardware_access=False))
    config.update(status='completed',completed_at=datetime.now().astimezone().isoformat(),wall_seconds=time.perf_counter()-start,
                  peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,external_models=4,inner_checkpoints=32)
    write_json(output/'configuracion.json',config)
    print('CNN+LSTM completada con ambas ramas entrenadas desde cero por ajuste.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'entrenamiento/resultados'/datetime.now().strftime('cnn_lstm_%Y%m%d_%H%M%S'))
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.threads<=4:parser.error('--threads debe estar entre 1 y 4.')
    run(args.output.resolve(),args.threads)
