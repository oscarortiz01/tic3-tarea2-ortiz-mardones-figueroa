#!/usr/bin/env python3
"""RF7: exporta un paquete completo sin alterar modelos ni representaciones."""
import argparse,json,pathlib,shutil,subprocess,sys
import joblib,numpy as np,torch
from protocolo_ml import PROJECT,CLASSES,sha

MODELS=('naive_bayes','random_forest','svm','cnn_gaf','lstm','cnn_lstm')


class Header:
    def __init__(self):self.lines=['/* Pesos y preprocesamientos exactos; generado por 05_exportar_a_c.py. */','#include "runtime_modelos.h"']
    def array(self,name,values,kind='double'):
        values=np.asarray(values).ravel()
        if kind=='int':strings=[str(int(v)) for v in values]
        else:
            assert np.isfinite(values).all()
            strings=[float(v).hex()+('f' if kind=='float' else '') for v in values]
        self.lines.append(f'static const {kind} {name}[{len(values)}]={{')
        self.lines.extend(','.join(strings[i:i+8])+',' for i in range(0,len(strings),8));self.lines.append('};')
        return name
    def structure(self,ctype,name,values):self.lines.append('static const '+ctype+' '+name+'={'+','.join(map(str,values))+'};')
    def prep(self,prefix,pipe):
        v=pipe.named_steps['variance'];s=pipe.named_steps['scaler'];indices=np.flatnonzero(v.get_support())
        return '{'+','.join([str(len(indices)),self.array(prefix+'_indices',indices,'int'),self.array(prefix+'_mean',s.mean_),self.array(prefix+'_scale',s.scale_)])+'}'
    def floats(self,prefix,state,keys):
        return [self.array(prefix+'_'+str(i),state[key].numpy(),'float') if key else 'NULL' for i,key in enumerate(keys)]


def export(out):
    selection=json.loads((out/'auditoria_conjunto_independiente.json').read_text())
    assert selection['selection']=='new_deployment_package_default','Esta ejecución solo admite la decisión realmente documentada.'
    assert json.loads((out/'configuracion_ajuste_final.json').read_text())['status']=='completed'
    dest=out/'c_export';assert not dest.exists();dest.mkdir()
    h=Header();records=[]
    for kind in MODELS:
        d=out/'nuevos'/kind;pre=json.loads((d/'preprocesamiento.json').read_text());cfg=json.loads((d/'configuracion.json').read_text())
        assert cfg['role']=='deployment_refit_all_subjects' and cfg['windows']==2453
        assert pre['fit_window_indices']==list(range(2453))
        files={f.name:dict(path=str(f.relative_to(PROJECT)),sha256=sha(f)) for f in d.iterdir() if f.is_file()}
        records.append(dict(algorithm=kind,provenance='new_deployment_refit_S01_S02_S03_all_2453_windows',files=files,
                            configuration=cfg,preprocessing=pre,score_semantics='OvR margins, NOT probabilities; class from OvO votes' if kind=='svm' else 'Uncalibrated probabilities',
                            historical_metrics_not_assigned_to_this_model=True))
        if kind in MODELS[:3]:
            pipe=joblib.load(d/'modelo.joblib');m=pipe.named_steps['model'];assert np.array_equal(m.classes_,np.arange(5))
            prep=h.prep(kind,pipe)
            if kind=='naive_bayes':h.structure('NBModel','M_NB',[prep,h.array('NB_theta',m.theta_),h.array('NB_var',m.var_),h.array('NB_prior',m.class_prior_)])
            elif kind=='random_forest':
                roots=[];left=[];right=[];features=[];threshold=[];values=[];offset=0
                for tree in m.estimators_:
                    t=tree.tree_;assert t.value.shape[1:]==(1,5)
                    roots.append(offset);left.extend(np.where(t.children_left>=0,t.children_left+offset,-1));right.extend(np.where(t.children_right>=0,t.children_right+offset,-1))
                    features.extend(t.feature);threshold.extend(t.threshold);values.extend(t.value[:,0,:].ravel());offset+=t.node_count
                h.structure('RFModel','M_RF',[prep,len(roots),h.array('RF_roots',roots,'int'),h.array('RF_left',left,'int'),h.array('RF_right',right,'int'),h.array('RF_feature',features,'int'),h.array('RF_threshold',threshold),h.array('RF_values',values)])
            else:
                assert m.kernel=='rbf' and not m.break_ties
                np.testing.assert_array_equal(m.dual_coef_,m._dual_coef_);np.testing.assert_array_equal(m.intercept_,m._intercept_)
                h.structure('SVMModel','M_SVM',[prep,len(m.support_vectors_),h.array('SVM_nsupport',m.n_support_,'int'),h.array('SVM_sv',m.support_vectors_),h.array('SVM_dual',m.dual_coef_),h.array('SVM_intercept',m.intercept_),float(m._gamma).hex()])
            continue
        saved=torch.load(d/'modelo.pt',map_location='cpu',weights_only=True);state=saved['model_state']
        with np.load(d/'pesos_fp32.npz',allow_pickle=False) as weights:
            assert sorted(weights.files)==sorted(state)
            for key,v in state.items():np.testing.assert_array_equal(weights[key],v.numpy())
        if kind in ('cnn_gaf','cnn_lstm'):
            prefix='layers.' if kind=='cnn_gaf' else 'cnn.';modelid=3 if kind=='cnn_gaf' else 5
            keys=[prefix+n for n in ('0.weight','0.bias','3.weight','3.bias','7.weight','7.bias')]
            keys+=['layers.9.weight','layers.9.bias'] if kind=='cnn_gaf' else [None,None]
            h.structure('CNNModel','M_CNN'+str(modelid),h.floats('CNN'+str(modelid),state,keys))
            gf=pre if kind=='cnn_gaf' else pre['gaf'];assert gf['paa_edges']==[0]+np.cumsum([13]*16+[12]*16).tolist()
            h.structure('GAFPrep','P_GAF'+str(modelid),[h.array('GAF'+str(modelid)+'_min',np.asarray(gf['minimum_g'],dtype='float32'),'float'),h.array('GAF'+str(modelid)+'_max',np.asarray(gf['maximum_g'],dtype='float32'),'float')])
        if kind in ('lstm','cnn_lstm'):
            modelid=4 if kind=='lstm' else 5;s=pre if kind=='lstm' else pre['sequence'];hidden=int(state['rnn.weight_hh_l0'].shape[1]);assert hidden in (16,32)
            keys=['rnn.weight_ih_l0','rnn.weight_hh_l0','rnn.bias_ih_l0','rnn.bias_hh_l0']
            keys+=['dense.weight','dense.bias','output.weight','output.bias'] if kind=='lstm' else ['sequence_dense.weight','sequence_dense.bias',None,None]
            h.structure('SeqModel','M_SEQ'+str(modelid),[hidden,h.array('SEQ'+str(modelid)+'_mean',s['mean_g']),h.array('SEQ'+str(modelid)+'_scale',s['scale_g'])]+h.floats('SEQ'+str(modelid),state,keys))
        if kind=='cnn_lstm':
            for name,key in [('W1','fusion.0.weight'),('B1','fusion.0.bias'),('W2','fusion.2.weight'),('B2','fusion.2.bias')]:h.array('FUSION_'+name,state[key].numpy(),'float')
    (dest/'modelos_datos.h').write_text('\n'.join(h.lines)+'\n')
    for name in ['runtime_modelos.c','runtime_modelos.h','prueba_pc.c']:shutil.copy2(pathlib.Path(__file__).with_name(name),dest/name)
    commands=[['gcc','-std=c11','-O2','-ffp-contract=off','-fPIC','-shared','runtime_modelos.c','-lm','-o','libtic3_modelos.so'],
              ['gcc','-std=c11','-O2','-ffp-contract=off','-fopenmp','runtime_modelos.c','prueba_pc.c','-lm','-o','prueba_pc']]
    for command in commands:
        result=subprocess.run(command,cwd=dest,capture_output=True,text=True)
        with (dest/'compilacion.log').open('a') as f:f.write(' '.join(command)+'\n'+result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stderr)
    manifest=dict(package='new_deployment_package',selection_rule='default_without_adequate_independent_comparison',selection_policy_sha256=sha(out/'politica_previa.json'),
        independent_comparison_performed=False,independent_comparison_pending=True,superiority_demonstrated=False,
        package_mixed=False,original_random_package_unchanged=True,input_columns=['ax','ay','az'],unit='g',fs_hz=200,range_g=8,window_samples=400,
        class_order=list(CLASSES),model_id_order=list(MODELS),models=records,compile_commands=commands,
        historical_evaluation='Procedimiento evaluado previamente en azar/sujeto; estas seis versiones se reajustaron con todo el conjunto y NO heredan esas métricas.',
        c_files={f.name:sha(f) for f in dest.iterdir() if f.is_file()},C_equivalence_verified=False,hardware_contacted=False)
    (out/'manifiesto_paquete_seleccionado.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Paquete completo exportado y compilado en PC. Equivalencia pendiente de prueba_pc.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=pathlib.Path);export(p.parse_args().package.resolve())
