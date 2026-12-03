#!/usr/bin/env python3
"""Entrena únicamente NB, RF y SVM sobre el snapshot y particiones inmutables."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
import csv
from datetime import datetime
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from caracteristicas import AccelerationFeatures, FEATURE_NAMES
from protocolo_ml import PROJECT, DATASET, CLASSES, inner_folds, load_snapshot, protected_hashes, sha

LABELS = list(range(5))
MODELS = ('naive_bayes','random_forest','svm')
GRIDS = {
    'naive_bayes': {'model__var_smoothing':[1e-11,1e-9,1e-7,1e-5,1e-3,.1]},
    'random_forest': {'model__max_depth':[None,12], 'model__min_samples_leaf':[1,3],
                      'model__max_features':['sqrt',.5]},
    'svm': {'model__C':[.1,1.,10.,100.], 'model__gamma':['scale',.01,.1]},
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                         default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Tabla vacía: '+str(path))
    with Path(path).open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def pipeline(name, seed):
    models = {
        'naive_bayes':GaussianNB(),
        'random_forest':RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample',
                                              random_state=seed, n_jobs=1),
        'svm':SVC(kernel='rbf', class_weight='balanced', probability=False, random_state=seed),
    }
    return Pipeline([('features',AccelerationFeatures()), ('variance',VarianceThreshold()),
                     ('scaler',StandardScaler()), ('model',models[name])])


def metrics(y, prediction):
    matrix = confusion_matrix(y,prediction,labels=LABELS)
    pair = np.isin(y,[1,2])
    return dict(accuracy=float(accuracy_score(y,prediction)),
                precision_macro=float(precision_score(y,prediction,labels=LABELS,average='macro',zero_division=0)),
                recall_macro=float(recall_score(y,prediction,labels=LABELS,average='macro',zero_division=0)),
                f1_macro=float(f1_score(y,prediction,labels=LABELS,average='macro',zero_division=0)),
                f1_weighted=float(f1_score(y,prediction,labels=LABELS,average='weighted',zero_division=0)),
                class_order=list(CLASSES), n_test=len(y), confusion_matrix=matrix.tolist(),
                per_class=classification_report(y,prediction,labels=LABELS,target_names=CLASSES,
                                               zero_division=0,output_dict=True),
                trotar_correr=dict(trotar_support=int(matrix[1].sum()),correr_support=int(matrix[2].sum()),
                                  trotar_predicted_correr=int(matrix[1,2]),correr_predicted_trotar=int(matrix[2,1]),
                                  accuracy_on_these_true_classes=float(accuracy_score(y[pair],prediction[pair]))))


def save_confusion(folder, result, title):
    matrix = np.asarray(result['confusion_matrix'])
    write_csv(folder/'matriz_confusion.csv', [dict(real=CLASSES[i], **dict(zip(CLASSES,map(int,row)))) for i,row in enumerate(matrix)])
    normalized = matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1)
    fig,ax = plt.subplots(figsize=(7,6),layout='constrained')
    ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f'{matrix[i,j]}\n{normalized[i,j]:.0%}',ha='center',va='center',
                    color='white' if normalized[i,j]>.5 else 'black',fontsize=9)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=[c.capitalize() for c in CLASSES],
           yticklabels=[c.capitalize() for c in CLASSES],xlabel='Predicción',ylabel='Actividad real',title=title)
    fig.savefig(folder/'matriz_confusion.png',dpi=160);plt.close(fig)


def save_predictions(path, test, prediction, y, index):
    rows=[]
    for position,label in zip(test,prediction):
        item=index[position]
        rows.append(dict(window_index=int(position), subject=item['subject'],session_id=item['session_id'],
                         span_id=item['span_id'],first_sample_id=item['first_sample_id'],last_sample_id=item['last_sample_id'],
                         real=CLASSES[y[position]],predicho=CLASSES[label],correcto=bool(label==y[position])))
    write_csv(path,rows)


def train(output, jobs):
    if output.exists() or not output.resolve().is_relative_to(PROJECT/'entrenamiento/resultados'):
        raise ValueError('La salida debe ser nueva y estar en entrenamiento/resultados/.')
    before = protected_hashes()
    x,y,subjects,sessions,index,plan,folds = load_snapshot()
    seed = int(plan['seed'])
    output.mkdir(parents=True)
    write_json(output/'entradas_sha256.json',before)
    source = output/'codigo';source.mkdir()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        shutil.copy2(path,source/path.name)
    shutil.copy2(Path(__file__).with_name('requirements.lock.txt'),output/'requirements.lock.txt')
    config = dict(started_at=datetime.now().astimezone().isoformat(),status='running',seed=seed,
                  dataset=str(DATASET),input_shape=list(x.shape),input_columns=['ax','ay','az'],unit='g',fs_hz=200,
                  excluded_predictors=['gyroscope','subject','session','timestamps','labels'],
                  class_order=list(CLASSES),features=list(FEATURE_NAMES),selection_metric='inner_f1_macro',
                  grids=GRIDS,forest_trees=200,forest_class_weight='balanced_subsample',svm_class_weight='balanced',
                  cv_jobs=jobs,estimator_threads=1,external_partitions_sha256=sha(DATASET/'particiones.json'),
                  dataset_profile_sha256=sha(DATASET/'perfil.json'),
                  inner_policy='Azar: asignación estratificada de sesiones completas a 2 folds; LOSO: un sujeto interno reservado por fold.',
                  test_policy='Prueba excluida de selección y preprocesamiento; sin ajustes tras observar resultados.',
                  reference_script_sha256=sha(PROJECT.parent/'ML_TIC3/1_raspberry/entrenamiento/01_clasificadores_clasicos.py'),
                  corrected_assignment_sha256=sha(PROJECT.parent/'TIC3_Tarea2_6_modelos_corregido (1).pdf'),
                  versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                                sklearn=sklearn.__version__,joblib=joblib.__version__,matplotlib=matplotlib.__version__),
                  platform=platform.platform(),code_sha256={p.name:sha(p) for p in source.glob('*.py')},
                  dl_training=False,hardware_access=False)
    write_json(output/'configuracion.json',config)
    summary=[];oof={name:np.full(len(y),-1,dtype=int) for name in MODELS}
    scorer=make_scorer(f1_score,labels=LABELS,average='macro',zero_division=0)
    for evaluation,fold in folds:
        start=time.perf_counter()
        train_ids=np.asarray(fold['train_indices']);test_ids=np.asarray(fold['test_indices'])
        cv=inner_folds(train_ids,y,subjects,sessions,fold.get('held_out_subject'),seed)
        folder=output/evaluation;folder.mkdir()
        audit=[]
        for i,(fit,val) in enumerate(cv):
            fitting,validation=train_ids[fit],train_ids[val]
            assert not (set(fitting)|set(validation))&set(test_ids)
            audit.append(dict(fold=i,fit_indices=fitting.tolist(),validation_indices=validation.tolist(),
                              fit_sessions=np.unique(sessions[fitting]).tolist(),validation_sessions=np.unique(sessions[validation]).tolist(),
                              fit_subjects=np.unique(subjects[fitting]).tolist(),validation_subjects=np.unique(subjects[validation]).tolist(),
                              fit_class_counts=np.bincount(y[fitting],minlength=5).tolist(),
                              validation_class_counts=np.bincount(y[validation],minlength=5).tolist()))
        write_json(folder/'validacion_interna.json',dict(train_indices=train_ids.tolist(),test_indices=test_ids.tolist(),folds=audit))
        print(f'{evaluation}: {len(train_ids)} entrenamiento, {len(test_ids)} prueba, {len(cv)} folds internos',flush=True)
        for name in MODELS:
            dest=folder/name;dest.mkdir();t0=time.perf_counter()
            search=GridSearchCV(pipeline(name,seed),GRIDS[name],scoring=scorer,cv=cv,refit=True,
                                n_jobs=jobs,pre_dispatch=jobs,error_score='raise',return_train_score=False)
            with threadpool_limits(limits=1):
                search.fit(x[train_ids],y[train_ids])
            elapsed=time.perf_counter()-t0
            best=search.best_estimator_
            # Se evalúa una vez, después de completar búsqueda y refit sobre train.
            predicted=best.predict(x[test_ids])
            result=metrics(y[test_ids],predicted)
            result.update(model=name,evaluation=evaluation,n_train=len(train_ids),
                          inner_folds=len(cv),best_inner_f1=float(search.best_score_),
                          best_params=search.best_params_,search_and_refit_seconds=elapsed,seed=seed)
            write_json(dest/'metricas.json',result)
            joblib.dump(best,dest/'modelo.joblib',compress=3)
            loaded=joblib.load(dest/'modelo.joblib')
            if not np.array_equal(loaded.predict(x[test_ids]),predicted):
                raise ValueError('El modelo guardado no reproduce las predicciones.')
            variance,scaler=best.named_steps['variance'],best.named_steps['scaler']
            write_json(dest/'preprocesamiento.json',dict(input_columns=['ax','ay','az'],unit='g',fs_hz=200,
                       window_samples=400,all_feature_names=list(FEATURE_NAMES),
                       retained_feature_names=np.asarray(FEATURE_NAMES)[variance.get_support()].tolist(),
                       variance_support=variance.get_support().tolist(),variance_threshold=0,
                       scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),scaler_var=scaler.var_.tolist(),
                       scaler_samples_seen=int(scaler.n_samples_seen_),fit_window_indices=train_ids.tolist(),
                       fitted_on='outer training only after inner grouped search',class_order=list(CLASSES)))
            if int(scaler.n_samples_seen_)!=len(train_ids):
                raise ValueError('El escalador no coincide con entrenamiento.')
            save_predictions(dest/'predicciones_prueba.csv',test_ids,predicted,y,index)
            save_confusion(dest,result,f'{name} · {evaluation}')
            cvrows=[]
            for i,params in enumerate(search.cv_results_['params']):
                row=dict(candidate=i,params=json.dumps(params,sort_keys=True),
                         rank=int(search.cv_results_['rank_test_score'][i]),
                         mean_validation_f1=float(search.cv_results_['mean_test_score'][i]),
                         std_validation_f1=float(search.cv_results_['std_test_score'][i]),
                         mean_fit_seconds=float(search.cv_results_['mean_fit_time'][i]))
                row.update({f'fold_{j}_f1':float(search.cv_results_[f'split{j}_test_score'][i]) for j in range(len(cv))})
                cvrows.append(row)
            write_csv(dest/'busqueda_cv.csv',cvrows)
            summary.append({k:result[k] for k in ('evaluation','model','n_test','accuracy','precision_macro','recall_macro','f1_macro','f1_weighted','best_inner_f1')})
            if fold.get('held_out_subject'):
                assert np.all(oof[name][test_ids]<0)
                oof[name][test_ids]=predicted
            print(f'  {name}: F1 macro={result["f1_macro"]:.4f}; accuracy={result["accuracy"]:.4f}; {elapsed:.1f} s',flush=True)
        print(f'  Partición terminada en {time.perf_counter()-start:.1f} s',flush=True)
    aggregated={}
    for name,predicted in oof.items():
        if np.any(predicted<0):
            raise ValueError('Predicciones LOSO incompletas.')
        dest=output/'loso_consolidado'/name;dest.mkdir(parents=True)
        result=metrics(y,predicted);result.update(model=name,evaluation='loso_consolidado',aggregation='Cada ventana predicha una vez por un modelo que excluyó su sujeto.')
        per_subject=[row for row in summary if row['model']==name and row['evaluation'].startswith('sujeto_')]
        result['subject_macro_mean']={key:float(np.mean([row[key] for row in per_subject])) for key in ('accuracy','precision_macro','recall_macro','f1_macro')}
        result['subject_macro_std_ddof0']={key:float(np.std([row[key] for row in per_subject])) for key in ('accuracy','precision_macro','recall_macro','f1_macro')}
        write_json(dest/'metricas.json',result);save_predictions(dest/'predicciones_prueba.csv',np.arange(len(y)),predicted,y,index)
        save_confusion(dest,result,f'{name} · LOSO consolidado')
        aggregated[name]=result
    write_csv(output/'resumen_metricas.csv',summary)
    write_json(output/'resumen_metricas.json',dict(folds=summary,loso=aggregated))
    if protected_hashes()!=before:
        raise ValueError('Se modificaron datos protegidos durante el entrenamiento.')
    write_json(output/'integridad_datos.json',dict(status='unchanged',files_verified=len(before),
               dataset_partitions_reviews_originals_unchanged=True,no_hardware_access=True))
    config.update(status='completed',completed_at=datetime.now().astimezone().isoformat(),trained_models=12)
    write_json(output/'configuracion.json',config)
    print('Etapa ML completada. Originales, revisiones y particiones intactos.',flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'entrenamiento/resultados'/datetime.now().strftime('ml_%Y%m%d_%H%M%S'))
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    if args.jobs<1 or args.jobs>4:
        parser.error('--jobs debe estar entre 1 y 4 para limitar memoria.')
    train(args.output.resolve(),args.jobs)


if __name__=='__main__':
    main()
