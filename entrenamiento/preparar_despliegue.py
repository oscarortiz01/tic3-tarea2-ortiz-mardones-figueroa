#!/usr/bin/env python3
"""Ajuste final de seis modelos en todas las ventanas; CV interna por sujeto."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,math,shutil,sys,time
from pathlib import Path
from importlib import import_module
import joblib,numpy as np,torch
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer,f1_score
from threadpoolctl import threadpool_limits
from protocolo_ml import PROJECT,load_snapshot,protected_hashes,sha
from gaf_representacion import GafTransform
from lstm_secuencias import SequenceNormalizer
from cnn_lstm_fusion import FusionPreprocessor,predict_fusion,architecture as fusion_arch
from cnn_gaf_modelo import predict,architecture as cnn_arch
from lstm_secuencias import architecture as lstm_arch
ml=import_module('01_clasificadores_clasicos');cnn=import_module('02_cnn_gaf');ls=import_module('03_lstm');fu=import_module('04_cnn_lstm')


def run(out):
    assert not (out/'nuevos').exists()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    x,y,subjects,sessions,index,plan,folds=load_snapshot();seed=20261119
    assert len(x)==2453
    cv=[(np.flatnonzero(subjects!=s),np.flatnonzero(subjects==s)) for s in np.unique(subjects)]
    assert all(not set(sessions[a])&set(sessions[b]) for a,b in cv)
    ml.write_json(out/'validacion_final_interna.json',dict(role='SELECCIÓN dentro de todo el conjunto de entrenamiento; NO prueba externa',
        folds=[dict(train_indices=a.tolist(),validation_indices=b.tolist(),validation_subject=str(subjects[b][0])) for a,b in cv]))
    dest=out/'nuevos';dest.mkdir()
    ml.write_json(out/'configuracion_ajuste_final.json',dict(seed=seed,windows=len(x),subjects=np.unique(subjects).tolist(),
        cv='Tres folds por sujeto dentro de entrenamiento total',previous_test_metrics_used=False,
        configurations='Rejillas originales de cada tipo de modelo; no lectura de métricas antiguas para seleccionar.',
        status='running',input_shape=[400,3],unit='g',fs_hz=200,range_g=8))
    registry=[]
    scorer=make_scorer(f1_score,labels=list(range(5)),average='macro',zero_division=0)
    for model in ml.MODELS:
        d=dest/model;d.mkdir();print('Ajuste final ML',model,flush=True)
        search=GridSearchCV(ml.pipeline(model,seed),ml.GRIDS[model],scoring=scorer,cv=cv,refit=True,n_jobs=3,pre_dispatch=3,error_score='raise')
        with threadpool_limits(limits=1):search.fit(x,y)
        joblib.dump(search.best_estimator_,d/'modelo.joblib',compress=3)
        joblib.dump(search.best_estimator_[:-1],d/'preprocesamiento.joblib',compress=3)
        p=search.best_estimator_;v,s=p.named_steps['variance'],p.named_steps['scaler']
        ml.write_json(d/'preprocesamiento.json',dict(input_columns=['ax','ay','az'],unit='g',fs_hz=200,window_samples=400,
            variance_support=v.get_support().tolist(),scaler_mean=s.mean_.tolist(),scaler_scale=s.scale_.tolist(),fit_window_indices=list(range(len(x)))))
        ml.write_json(d/'configuracion.json',dict(role='deployment_refit_all_subjects',best_params=search.best_params_,seed=seed,
            windows=len(x),internal_cv_best_f1=search.best_score_,independent_test_performed=False))
        ml.write_csv(d/'seleccion_interna.csv',[dict(params=json.dumps(params,sort_keys=True),mean_f1=float(search.cv_results_['mean_test_score'][i]),
            fold0=float(search.cv_results_['split0_test_score'][i]),fold1=float(search.cv_results_['split1_test_score'][i]),fold2=float(search.cv_results_['split2_test_score'][i])) for i,params in enumerate(search.cv_results_['params'])])
        pred=p.predict(x);np.savez_compressed(d/'referencia_python.npz',predictions=pred,scores=p.predict_proba(x) if model!='svm' else p.decision_function(x))
        assert np.array_equal(pred,joblib.load(d/'modelo.joblib').predict(x));registry.append(model)
    for number,kind in enumerate(('cnn_gaf','lstm','cnn_lstm')):
        d=dest/kind;d.mkdir();print('Ajuste final DL',kind,flush=True)
        grid=[dict(id='cnn_fixed',hidden=None,learning_rate=.001)] if kind=='cnn_gaf' else ls.GRID
        results=[]
        for ci,candidate in enumerate(grid):
            scores=[];epochs=[]
            for fold,(a,b) in enumerate(cv):
                f=d/'seleccion'/candidate['id']/f'fold_{fold}';f.mkdir(parents=True)
                transform=(GafTransform() if kind=='cnn_gaf' else SequenceNormalizer() if kind=='lstm' else FusionPreprocessor()).fit(x[a])
                state=transform.state();state['fit_window_indices']=a.tolist();ml.write_json(f/'preprocesamiento.json',state)
                xa,xb=transform.transform(x[a]),transform.transform(x[b])
                seed_fit=seed+100000*(number+1)+100*ci+fold
                if kind=='cnn_gaf':net,result=cnn.fit_network(xa,y[a],f,seed_fit,cnn.MAX_EPOCHS,(xb,y[b]))
                elif kind=='lstm':net,result=ls.fit_lstm(xa,y[a],f,candidate,seed_fit,ls.MAX_EPOCHS,(xb,y[b]))
                else:net,result=fu.fit_fusion(xa,y[a],f,candidate,seed_fit,fu.MAX_EPOCHS,(xb,y[b]))
                scores.append(result['best_validation_f1']);epochs.append(result['best_epoch']);del net,xa,xb
            results.append(dict(candidate=candidate,fold_f1=scores,mean_f1=float(np.mean(scores)),best_epochs=epochs))
        chosen=max(results,key=lambda z:z['mean_f1']);candidate=chosen['candidate'];epochs=int(math.ceil(float(np.median(chosen['best_epochs']))))
        ml.write_json(d/'seleccion_interna.json',dict(candidates=results,selected=candidate,epochs=epochs,role='internal selection only'))
        transform=(GafTransform() if kind=='cnn_gaf' else SequenceNormalizer() if kind=='lstm' else FusionPreprocessor()).fit(x)
        state=transform.state();state['fit_window_indices']=list(range(len(x)));ml.write_json(d/'preprocesamiento.json',state)
        data=transform.transform(x);final_seed=seed+100000*(number+1)+9999
        if kind=='cnn_gaf':net,result=cnn.fit_network(data,y,d/'ajuste_final',final_seed,epochs);arch=cnn_arch()
        elif kind=='lstm':net,result=ls.fit_lstm(data,y,d/'ajuste_final',candidate,final_seed,epochs);arch=lstm_arch(candidate['hidden'])
        else:net,result=fu.fit_fusion(data,y,d/'ajuste_final',candidate,final_seed,epochs);arch=fusion_arch(candidate['hidden'])
        shutil.copy2(d/'ajuste_final/modelo.pt',d/'modelo.pt');ml.write_json(d/'arquitectura.json',arch)
        np.savez_compressed(d/'pesos_fp32.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
        logits,probs,pred=predict(net,data) if kind!='cnn_lstm' else predict_fusion(net,*data)
        np.savez_compressed(d/'referencia_python.npz',logits=logits,scores=probs,predictions=pred)
        ml.write_json(d/'configuracion.json',dict(role='deployment_refit_all_subjects',candidate=candidate,epochs=epochs,seed=final_seed,
            windows=len(x),independent_test_performed=False,old_metrics_not_transferred=True))
        registry.append(kind);del net,data
    config=json.loads((out/'configuracion_ajuste_final.json').read_text());config['status']='completed';config['models']=registry
    ml.write_json(out/'configuracion_ajuste_final.json',config)
    assert json.loads((out/'datos_antes_sha256.json').read_text())==protected_hashes()
    old=json.loads((out/'evaluaciones_antes_sha256.json').read_text());assert all(sha(PROJECT/k)==h for k,h in old.items())
    print('Seis modelos de despliegue ajustados con todas las ventanas, sin tocar evaluaciones.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);run(p.parse_args().output.resolve())
