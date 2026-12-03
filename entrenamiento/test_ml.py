"""Comprobaciones de señales conocidas y límites de evaluación, sin hardware."""
import unittest
import numpy as np
from caracteristicas import AccelerationFeatures, FEATURE_NAMES
from protocolo_ml import inner_folds, load_snapshot, validate_split


class MLContractTests(unittest.TestCase):
    def test_known_frequency_constant_signal_and_correlations(self):
        t=np.arange(400)/200
        signal=np.sin(2*np.pi*3*t)
        x=np.stack((signal,2*signal,np.ones(400)),axis=1)[None]
        values=dict(zip(FEATURE_NAMES,AccelerationFeatures().fit_transform(x)[0]))
        self.assertAlmostEqual(values['ax_frecuencia_dominante_hz'],3)
        self.assertAlmostEqual(values['ax_std'],np.sqrt(.5))
        self.assertAlmostEqual(values['ax_energia_fft'],100)
        self.assertAlmostEqual(values['corr_xy'],1)
        self.assertEqual(values['corr_xz'],0)
        self.assertEqual(values['az_frecuencia_dominante_hz'],0)
        self.assertTrue(np.isfinite(list(values.values())).all())

    def test_only_three_finite_acceleration_channels_accepted(self):
        for x in (np.zeros((1,400,6)),np.zeros((1,399,3)),np.full((1,400,3),np.nan)):
            with self.assertRaises(ValueError):AccelerationFeatures().fit_transform(x)

    def test_all_fixed_outer_and_inner_partitions_exclude_test_groups(self):
        x,y,subjects,sessions,index,plan,folds=load_snapshot()
        for _,fold in folds:
            train=np.asarray(fold['train_indices']);test=np.asarray(fold['test_indices'])
            for fit,val in inner_folds(train,y,subjects,sessions,fold.get('held_out_subject'),plan['seed']):
                fitting,validation=train[fit],train[val]
                self.assertFalse(set(fitting)&set(test))
                self.assertFalse(set(validation)&set(test))
                self.assertFalse(set(sessions[fitting])&set(sessions[validation]))
                if fold.get('held_out_subject'):
                    self.assertFalse(set(subjects[fitting])&set(subjects[validation]))
                    self.assertNotIn(fold['held_out_subject'],subjects[fitting])
                    self.assertNotIn(fold['held_out_subject'],subjects[validation])
        fold=folds[0][1];train=list(fold['train_indices']);test=list(fold['test_indices'])
        train.append(test.pop())
        with self.assertRaisesRegex(ValueError,'sesión'):
            validate_split(train,test,subjects,sessions,y)


if __name__=='__main__':unittest.main()
