#!/usr/bin/env python3
"""CNN GASF en CPU, cuatro particiones congeladas y validación interna agrupada."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import copy
from datetime import datetime
from importlib import import_module
import json
import math
import platform
from pathlib import Path
import resource
import shutil
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from cnn_gaf_modelo import SmallGafCNN,architecture,predict,seed_all
from gaf_representacion import GafTransform
from protocolo_ml import PROJECT,DATASET,CLASSES,hash_inventory,inner_folds,load_snapshot,protected_hashes,sha

# Se reutilizan solo funciones de publicación/métricas, no el entrenamiento ML.
utils=import_module('01_clasificadores_clasicos')
write_json,write_csv=utils.write_json,utils.write_csv
MAX_EPOCHS=40
PATIENCE=7
MIN_DELTA=1e-4
BATCH=32
LR=1e-3
WEIGHT_DECAY=1e-4


def class_weights(y):
    counts=np.bincount(y,minlength=5)
    if np.any(counts==0):raise ValueError('Entrenamiento sin alguna clase.')
    return (len(y)/(5*counts)).astype(np.float32)


def fit_network(images,y,folder,seed,epochs,validation=None):
    """Con validación: early stopping interno. Sin ella: refit fijo sin prueba."""
    seed_all(seed);folder.mkdir(parents=True,exist_ok=True)
    model=SmallGafCNN();optimizer=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    weights=class_weights(y);loss_fn=nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    generator=torch.Generator().manual_seed(seed+1337)
    loader=DataLoader(TensorDataset(torch.from_numpy(images),torch.from_numpy(y.astype(np.int64))),
                      batch_size=BATCH,shuffle=True,generator=generator,num_workers=0,drop_last=False)
    history=[];best=-1.;best_epoch=0;best_state=None;stale=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();total_loss=0.;seen=0
        for batch,target in loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(batch);loss=loss_fn(logits,target)
            if not torch.isfinite(loss):raise ValueError('Pérdida no finita.')
            loss.backward();optimizer.step()
            total_loss+=float(loss.detach())*len(batch);seen+=len(batch)
        row=dict(epoch=epoch,train_minibatch_loss=total_loss/seen)
        if validation is not None:
            val_images,val_y=validation
            logits,_,pred=predict(model,val_images)
            val_f1=float(f1_score(val_y,pred,labels=range(5),average='macro',zero_division=0))
            with torch.no_grad():
                val_loss=float(loss_fn(torch.from_numpy(logits),torch.from_numpy(val_y.astype(np.int64))))
            row.update(validation_loss=val_loss,validation_accuracy=float(accuracy_score(val_y,pred)),validation_f1_macro=val_f1)
            if val_f1>best+MIN_DELTA:
                best=val_f1;best_epoch=epoch;stale=0
                best_state=dict(model_state=copy.deepcopy(model.state_dict()),optimizer_state=copy.deepcopy(optimizer.state_dict()),
                                completed_epochs=epoch,seed=seed,class_weights=weights.tolist(),
                                torch_rng_state=torch.get_rng_state(),shuffle_rng_state=generator.get_state(),architecture='SmallGafCNN_v1')
            else:stale+=1
        history.append(row)
        if epoch==1 or epoch%5==0:
            suffix=f'; val F1={row["validation_f1_macro"]:.4f}' if validation is not None else ''
            print(f'    {folder.parent.name}/{folder.name} época {epoch}: pérdida={row["train_minibatch_loss"]:.4f}{suffix}',flush=True)
        if validation is not None and stale>=PATIENCE:break
    if validation is not None:
        model.load_state_dict(best_state['model_state']);checkpoint=best_state
    else:
        best_epoch=epochs
        checkpoint=dict(model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),completed_epochs=epochs,
                        seed=seed,class_weights=weights.tolist(),torch_rng_state=torch.get_rng_state(),
                        shuffle_rng_state=generator.get_state(),architecture='SmallGafCNN_v1')
    torch.save(checkpoint,folder/'modelo.pt')
    write_csv(folder/'historia.csv',history)
    result=dict(seed=seed,best_epoch=best_epoch,epochs_executed=len(history),max_epochs_requested=epochs,
                best_validation_f1=best if validation is not None else None,class_weights=weights.tolist(),
                seconds=time.perf_counter()-start,uses_validation=validation is not None,
                checkpoint='modelo.pt',train_windows=len(y))
    write_json(folder/'ajuste.json',result)
    return model,result


def plot_examples(folder,images,y,train):
    fig,axes=plt.subplots(3,5,figsize=(12,7),layout='constrained')
    for c,label in enumerate(CLASSES):
        idx=int(train[np.flatnonzero(y[train]==c)[0]])
        for axis in range(3):
            axes[axis,c].imshow(images[idx,axis],vmin=-1,vmax=1,cmap='coolwarm')
            axes[axis,c].set_title(f'{label.capitalize()} · {("ax","ay","az")[axis]}',fontsize=9)
            axes[axis,c].set_xticks([]);axes[axis,c].set_yticks([])
    fig.suptitle('GASF 32×32 por eje · Ejemplos de entrenamiento · color [−1,1]')
    fig.savefig(folder/'ejemplos_gaf.png',dpi=150);plt.close(fig)


def run(output,threads):
    if output.exists() or not output.resolve().is_relative_to(PROJECT/'entrenamiento/resultados'):
        raise ValueError('La salida debe ser nueva y estar en entrenamiento/resultados/.')
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    before=protected_hashes()
    old=PROJECT/'entrenamiento/resultados/ml_20261118_163828'
    ml_before=hash_inventory(old)
    x,y,subjects,sessions,index,plan,folds=load_snapshot();base_seed=int(plan['seed'])
    output.mkdir(parents=True);code=output/'codigo';code.mkdir()
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,code/p.name)
    shutil.copy2(Path(__file__).with_name('requirements_gaf.lock.txt'),output/'requirements_gaf.lock.txt')
    write_json(output/'entradas_sha256.json',before);write_json(output/'ml_previo_sha256.json',ml_before)
    schema=GafTransform().fit(x[folds[0][1]['train_indices']]).state()
    schema.pop('minimum_g');schema.pop('maximum_g')
    config=dict(status='running',started_at=datetime.now().astimezone().isoformat(),model='CNN sobre GASF',
                original_input_shape=list(x.shape),original_input_columns=['ax','ay','az'],fs_hz=200,range_g=8,
                representation=schema,
                representation_note='La estructura se fija aquí; cada fit guarda límites propios aprendidos solo de su entrenamiento.',
                architecture=architecture(),batch_size=BATCH,learning_rate=LR,optimizer='Adam',weight_decay=WEIGHT_DECAY,
                max_inner_epochs=MAX_EPOCHS,early_stopping_patience=PATIENCE,early_stopping_min_delta=MIN_DELTA,
                epoch_selection='ceil(median(best_epoch de los dos folds internos)); refit con todo train, sin validación externa',
                selection_metric='F1 macro de validación interna',class_weight_policy='n_train/(5*conteo_clase_train)',
                inner_groups='Sesiones estratificadas para azar; sujetos para LOSO, igual que etapa ML',
                seed=base_seed,fit_seeds='base+100*particion+fold_interno; refit base+100*particion+99',
                cpu_threads=threads,interop_threads=1,loader_workers=0,folds_parallel=False,
                device='cpu',deterministic_algorithms=True,torch_version=str(torch.__version__),
                python=sys.version,numpy=np.__version__,platform=platform.platform(),available_cpu_count=os.cpu_count(),
                total_ram_bytes=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES'),
                external_partitions_sha256=sha(DATASET/'particiones.json'),profile_sha256=sha(DATASET/'perfil.json'),
                corrected_assignment_sha256=sha(PROJECT.parent/'TIC3_Tarea2_6_modelos_corregido (1).pdf'),
                readonly_reference_sha256=sha(PROJECT.parent/'ML_TIC3/1_raspberry/entrenamiento/02_clasificadores_deep.py'),
                source_sha256={p.name:sha(p) for p in code.glob('*.py')},
                forbidden_predictors=['gyroscope','subject','session','timestamp'],LSTM_trained=False,CNN_LSTM_trained=False,
                hardware_access=False,C_export_completed=False,prueba_pc_completed=False)
    write_json(output/'configuracion.json',config)
    start=time.perf_counter();summary=[];oof=np.full(len(y),-1,dtype=int)
    for outer,(name,fold) in enumerate(folds):
        folder=output/name;folder.mkdir()
        train=np.asarray(fold['train_indices']);test=np.asarray(fold['test_indices'])
        cv=inner_folds(train,y,subjects,sessions,fold.get('held_out_subject'),base_seed)
        audit=[];selected=[]
        print(f'{name}: train={len(train)}; prueba={len(test)}; validación interna={len(cv)} folds',flush=True)
        for inner,(fit_ids,val_ids) in enumerate(cv):
            fitting,validation=train[fit_ids],train[val_ids]
            assert not (set(fitting)|set(validation))&set(test)
            dest=folder/'validacion_interna'/f'fold_{inner}';dest.mkdir(parents=True)
            transform=GafTransform().fit(x[fitting])
            state=transform.state();state['fit_window_indices']=fitting.tolist();write_json(dest/'preprocesamiento.json',state)
            images_fit,images_val=transform.transform(x[fitting]),transform.transform(x[validation])
            model,result=fit_network(images_fit,y[fitting],dest,base_seed+100*outer+inner,MAX_EPOCHS,(images_val,y[validation]))
            selected.append(result['best_epoch'])
            audit.append(dict(fold=inner,fit_indices=fitting.tolist(),validation_indices=validation.tolist(),
                              fit_sessions=np.unique(sessions[fitting]).tolist(),validation_sessions=np.unique(sessions[validation]).tolist(),
                              fit_subjects=np.unique(subjects[fitting]).tolist(),validation_subjects=np.unique(subjects[validation]).tolist(),
                              best_epoch=result['best_epoch'],best_f1=result['best_validation_f1']))
            print(f'  fold {inner}: mejor época={result["best_epoch"]}; F1 interno={result["best_validation_f1"]:.4f}',flush=True)
            del model,images_fit,images_val
        epochs=int(math.ceil(float(np.median(selected))))
        write_json(folder/'validacion_interna.json',dict(train_indices=train.tolist(),test_indices=test.tolist(),folds=audit,
                   selected_refit_epochs=epochs,selection='ceil(median(best_epoch)); antes de evaluar prueba'))
        transform=GafTransform().fit(x[train]);state=transform.state();state['fit_window_indices']=train.tolist()
        write_json(folder/'preprocesamiento.json',state)
        # Se transforma la prueba solo tras fijar representación y número de épocas.
        all_images=transform.transform(x)
        model,fit_result=fit_network(all_images[train],y[train],folder/'ajuste_final',base_seed+100*outer+99,epochs)
        checkpoint=folder/'ajuste_final/modelo.pt'
        shutil.copy2(checkpoint,folder/'modelo.pt')
        np.savez_compressed(folder/'pesos_fp32.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
        logits,probabilities,pred= predict(model,all_images[test])
        # Guarda GAF por partición: límites distintos; no existe un GAF ajustado globalmente.
        np.savez_compressed(folder/'gaf_todas_ventanas.npz',gaf=all_images,window_indices=np.arange(len(x)))
        np.savez_compressed(folder/'salidas_prueba.npz',logits=logits,probabilities=probabilities,test_indices=test,predictions=pred)
        result=utils.metrics(y[test],pred)
        result.update(model='CNN_GASF',evaluation=name,n_train=len(train),selected_epochs=epochs,
                      seed=base_seed+100*outer+99,training_seconds=fit_result['seconds'],
                      inner_best_epochs=selected,test_clipped_paa_points_per_axis=transform.scale(x[test])[1])
        write_json(folder/'metricas.json',result)
        utils.save_predictions(folder/'predicciones_prueba.csv',test,pred,y,index)
        utils.save_confusion(folder,result,'CNN GASF · '+name)
        plot_examples(folder,all_images,y,train)
        summary.append({k:result[k] for k in ('evaluation','n_test','accuracy','precision_macro','recall_macro','f1_macro','f1_weighted','selected_epochs')})
        if fold.get('held_out_subject'):
            assert np.all(oof[test]<0);oof[test]=pred
        print(f'  PRUEBA {name}: accuracy={result["accuracy"]:.4f}; F1={result["f1_macro"]:.4f}; refit={epochs} épocas',flush=True)
        del model,all_images
    assert np.all(oof>=0)
    combined=output/'loso_consolidado';combined.mkdir()
    result=utils.metrics(y,oof);result.update(model='CNN_GASF',evaluation='loso_consolidado',
            aggregation='Cada ventana predicha una vez por el modelo que reservó su sujeto.')
    result['subject_macro_mean']={k:float(np.mean([s[k] for s in summary[1:]])) for k in ('accuracy','precision_macro','recall_macro','f1_macro')}
    result['subject_macro_std_ddof0']={k:float(np.std([s[k] for s in summary[1:]])) for k in ('accuracy','precision_macro','recall_macro','f1_macro')}
    write_json(combined/'metricas.json',result);utils.save_predictions(combined/'predicciones_prueba.csv',np.arange(len(y)),oof,y,index)
    utils.save_confusion(combined,result,'CNN GASF · LOSO consolidado')
    write_json(output/'resumen_metricas.json',dict(folds=summary,loso=result));write_csv(output/'resumen_metricas.csv',summary)
    assert before==protected_hashes(),'Datos protegidos alterados'
    assert ml_before==hash_inventory(old),'Artefactos ML previos alterados'
    write_json(output/'integridad_datos.json',dict(status='unchanged',protected_files=len(before),previous_ml_files=len(ml_before),hardware_access=False))
    config.update(status='completed',completed_at=datetime.now().astimezone().isoformat(),wall_seconds=time.perf_counter()-start,
                  process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,outer_models=4,inner_checkpoints=8)
    write_json(output/'configuracion.json',config)
    print('CNN GAF completada. No se entrenaron LSTM ni CNN+LSTM.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'entrenamiento/resultados'/datetime.now().strftime('cnn_gaf_%Y%m%d_%H%M%S'))
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.threads<=4:parser.error('--threads debe estar entre 1 y 4.')
    run(args.output.resolve(),args.threads)
