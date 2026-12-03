#!/usr/bin/env python3
"""Verificación NUMÉRICA Python/C, no estimación independiente de clasificación."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,ctypes,json,pathlib,subprocess,time
import joblib,numpy as np,torch
from protocolo_ml import PROJECT,load_snapshot,protected_hashes,sha,CLASSES
from gaf_representacion import GafTransform
from lstm_secuencias import SequenceNormalizer,SmallSequenceLSTM
from cnn_gaf_modelo import SmallGafCNN,predict,seed_all
from cnn_lstm_fusion import FusionPreprocessor,FusionCNNLSTM,predict_fusion

MODELS=('naive_bayes','random_forest','svm','cnn_gaf','lstm','cnn_lstm')


def read(p):return json.loads(p.read_text())


def verify(out,output=None):
    policy=read(out/'politica_previa.json');tol=policy['numerical_equivalence']['tolerances']
    assert sha(out/'politica_previa.json')==(out/'politica_previa.sha256').read_text().strip()
    manifest=read(out/'manifiesto_paquete_seleccionado.json');assert len(manifest['models'])==6 and not manifest['package_mixed']
    for model in manifest['models']:
        for f in model['files'].values():assert sha(PROJECT/f['path'])==f['sha256']
    for name,digest in manifest['c_files'].items():assert sha(out/'c_export'/name)==digest
    torch.set_num_threads(4);torch.set_num_interop_threads(1);seed_all(20261119)
    x,y,subjects,sessions,index,plan,folds=load_snapshot();assert np.isfinite(x).all() and abs(x).max()<7.84
    if output is not None and output.is_relative_to(out):
        raise ValueError('La nueva verificación debe quedar fuera del paquete protegido.')
    test=output if output is not None else out/'prueba_pc_resultados'
    test.mkdir(parents=True,exist_ok=output is None);x.tofile(test/'entradas_reales_f32.bin')
    start=time.perf_counter()
    command=[str(out/'c_export/prueba_pc'),str(test/'entradas_reales_f32.bin'),str(test/'salidas_c.bin'),str(len(x)),'4']
    result=subprocess.run(command,capture_output=True,text=True)
    (test/'ejecucion_c.log').write_text(result.stdout+result.stderr)
    assert result.returncode==0,result.stderr
    raw=(test/'salidas_c.bin').read_bytes();n=len(x);total=6*n
    assert len(raw)==total*(4+15*8)
    cpred=np.frombuffer(raw,dtype='<i4',count=total).reshape(6,n)
    cscores=np.frombuffer(raw,dtype='<f8',count=total*5,offset=total*4).reshape(6,n,5)
    caux=np.frombuffer(raw,dtype='<f8',count=total*10,offset=total*(4+5*8)).reshape(6,n,10)
    lib=ctypes.CDLL(str(out/'c_export/libtic3_modelos.so'))
    F=ctypes.POINTER(ctypes.c_float);D=ctypes.POINTER(ctypes.c_double)
    lib.tic3_features.argtypes=[F,D];lib.tic3_features.restype=None
    lib.tic3_scaled.argtypes=[ctypes.c_int,F,D];lib.tic3_scaled.restype=ctypes.c_int
    for name in ['tic3_gaf','tic3_sequence']:getattr(lib,name).argtypes=[ctypes.c_int,F,F];getattr(lib,name).restype=None
    checks=[];failures=[];prediction_rows=[]
    def compare(name,actual,expected,rule):
        actual=np.asarray(actual,dtype='float64');expected=np.asarray(expected,dtype='float64')
        diff=abs(actual-expected);limits=tol[rule]['atol']+tol[rule]['rtol']*abs(expected)
        passed=bool(np.isfinite(actual).all() and np.isfinite(expected).all() and np.all(diff<=limits))
        entry=dict(check=name,rule=rule,atol=tol[rule]['atol'],rtol=tol[rule]['rtol'],max_abs=float(diff.max()),
                   mismatching_values=int(np.count_nonzero(diff>limits)),passed=passed)
        checks.append(entry)
        if not passed:failures.append(entry)
        return float(diff.max())
    def ctransform(name,model,width,dtype):
        values=np.empty((n,width),dtype=dtype)
        for i,row in enumerate(x):
            if name=='tic3_features':lib.tic3_features(row.ctypes.data_as(F),values[i].ctypes.data_as(D))
            elif name=='tic3_scaled':lib.tic3_scaled(model,row.ctypes.data_as(F),values[i].ctypes.data_as(D))
            else:getattr(lib,name)(model,row.ctypes.data_as(F),values[i].ctypes.data_as(F))
        return values
    # Una referencia cruda por ventana, antes de selección de columnas y escalado.
    first=joblib.load(out/'nuevos/naive_bayes/modelo.joblib')
    compare('35 características completas',ctransform('tic3_features',0,35,'float64'),first.named_steps['features'].transform(x),'features')
    for number,kind in enumerate(MODELS):
        d=out/'nuevos'/kind;state=read(d/'preprocesamiento.json');cfg=read(d/'configuracion.json')
        assert state['fit_window_indices']==list(range(n))
        if number<3:
            model=joblib.load(d/'modelo.joblib');z=model[:-1].transform(x)
            scaled=ctransform('tic3_scaled',number,35,'float64')[:,:z.shape[1]]
            compare(kind+' preprocesamiento',scaled,z,'ml_scaled')
            prediction=model.predict(x)
            scores=model.predict_proba(x) if number<2 else model.decision_function(x)
            aux=model.named_steps['model']._joint_log_likelihood(z) if number==0 else scores if number==1 else model.named_steps['model']._decision_function(z)
            compare(kind+' scores',cscores[number],scores,'ml_scores')
            compare(kind+' internos',caux[number,:,:aux.shape[1]],aux,'svm_pairwise' if number==2 else 'ml_scores')
        else:
            checkpoint=torch.load(d/'modelo.pt',map_location='cpu',weights_only=True)
            if number==3:
                normalizer=GafTransform.from_state(state);expected=GafTransform().fit(x)
                np.testing.assert_array_equal(normalizer.minimum,expected.minimum);np.testing.assert_array_equal(normalizer.maximum,expected.maximum)
                images=normalizer.transform(x);compare(kind+' GASF completo',ctransform('tic3_gaf',number,3072,'float32').reshape(images.shape),images,'float32_preprocessing')
                model=SmallGafCNN();model.load_state_dict(checkpoint['model_state']);logits,scores,prediction=predict(model,images)
            elif number==4:
                normalizer=SequenceNormalizer.from_state(state);expected=SequenceNormalizer().fit(x)
                np.testing.assert_array_equal(normalizer.mean,expected.mean);np.testing.assert_array_equal(normalizer.scale,expected.scale)
                sequence=normalizer.transform(x);compare(kind+' secuencia completa',ctransform('tic3_sequence',number,1200,'float32').reshape(sequence.shape),sequence,'float32_preprocessing')
                model=SmallSequenceLSTM(cfg['candidate']['hidden']);model.load_state_dict(checkpoint['model_state']);logits,scores,prediction=predict(model,sequence)
            else:
                normalizer=FusionPreprocessor.from_state(state);expected=FusionPreprocessor().fit(x)
                np.testing.assert_array_equal(normalizer.gaf.minimum,expected.gaf.minimum);np.testing.assert_array_equal(normalizer.gaf.maximum,expected.gaf.maximum)
                np.testing.assert_array_equal(normalizer.sequence.mean,expected.sequence.mean);np.testing.assert_array_equal(normalizer.sequence.scale,expected.sequence.scale)
                images,sequence=normalizer.transform(x)
                compare(kind+' GASF completo',ctransform('tic3_gaf',number,3072,'float32').reshape(images.shape),images,'float32_preprocessing')
                compare(kind+' secuencia completa',ctransform('tic3_sequence',number,1200,'float32').reshape(sequence.shape),sequence,'float32_preprocessing')
                model=FusionCNNLSTM(cfg['candidate']['hidden']);model.load_state_dict(checkpoint['model_state']);logits,scores,prediction=predict_fusion(model,images,sequence)
            compare(kind+' logits',caux[number,:,:5],logits,'neural_logits');compare(kind+' probabilidades',cscores[number],scores,'neural_probabilities')
        with np.load(d/'referencia_python.npz',allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['predictions'],prediction);np.testing.assert_array_equal(saved['scores'],scores)
        mismatches=np.flatnonzero(cpred[number]!=prediction)
        checks.append(dict(check=kind+' clases idénticas',mismatching_windows=len(mismatches),passed=len(mismatches)==0))
        if len(mismatches):failures.append(dict(model=kind,class_mismatches=mismatches.tolist()))
        np.savez_compressed(test/(kind+'_python_y_c.npz'),python_prediction=prediction,c_prediction=cpred[number],python_scores=scores,c_scores=cscores[number])
        for i in range(n):prediction_rows.append(dict(model=kind,window_index=i,subject=str(subjects[i]),session_id=str(sessions[i]),
            etiqueta_original=CLASSES[y[i]],python_prediction=CLASSES[int(prediction[i])],c_prediction=CLASSES[int(cpred[number,i])] if 0<=cpred[number,i]<5 else str(cpred[number,i]),
            max_abs_score_difference=float(abs(scores[i]-cscores[number,i]).max()),class_equal=bool(cpred[number,i]==prediction[i])))
        print(kind,'diferencias de clase:',len(mismatches),flush=True)
    with (test/'predicciones_y_diferencias.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(prediction_rows[0]));writer.writeheader();writer.writerows(prediction_rows)
    assert read(out/'datos_antes_sha256.json')==protected_hashes()
    old=read(out/'evaluaciones_antes_sha256.json');assert all(sha(PROJECT/k)==h for k,h in old.items())
    report=dict(status='verified' if not failures else 'failed',scope='EQUIVALENCIA NUMÉRICA; NO evaluación independiente de clasificación',
        real_windows=n,models=6,model_window_comparisons=6*n,all_classes_identical=not any('class_mismatches' in f for f in failures),
        checks=checks,failures=failures,seconds=time.perf_counter()-start,compiled_and_executed_on='PC only',
        raw_input_sha256=sha(test/'entradas_reales_f32.bin'),policy_sha256=sha(out/'politica_previa.json'),
        independent_package_comparison_performed=False,superiority_demonstrated=False,
        protected_data_unchanged=True,historical_artifacts_unchanged=True,hardware_contacted=False,
        selected_package_read_only=output is not None)
    (test/'resultado_prueba_pc.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    if output is None:
        manifest['C_equivalence_verified']=not failures;manifest['prueba_pc_report']=dict(path=str((test/'resultado_prueba_pc.json').relative_to(PROJECT)),sha256=sha(test/'resultado_prueba_pc.json'))
        (out/'manifiesto_paquete_seleccionado.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=pathlib.Path)
    p.add_argument('--output',type=pathlib.Path,help='Salida nueva fuera del paquete; conserva intactos paquete, manifiesto y pruebas anteriores.')
    args=p.parse_args();verify(args.package.resolve(),args.output.resolve() if args.output else None)
