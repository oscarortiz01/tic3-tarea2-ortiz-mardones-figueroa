"""Pruebas matemáticas de GAF, límites de entrenamiento y CNN CPU."""
import unittest
import numpy as np
import torch
from gaf_representacion import GafTransform,PAA_EDGES,paa32
from cnn_gaf_modelo import SmallGafCNN,architecture,seed_all,predict


class GafTests(unittest.TestCase):
    def test_paa_uses_every_original_sample_exactly_once(self):
        x=np.repeat(np.arange(400,dtype=np.float32)[None,:,None],3,axis=2)
        p=paa32(x)
        self.assertEqual(PAA_EDGES.tolist(),[0]+list(np.cumsum([13]*16+[12]*16)))
        self.assertAlmostEqual(float(p[0,0,0]),6)
        self.assertAlmostEqual(float(p[0,-1,0]),393.5)
        self.assertAlmostEqual(float(np.sum(p[0,:,0]*np.diff(PAA_EDGES))),float(x[0,:,0].sum()))

    def test_gasf_matches_angular_definition_and_saved_state(self):
        x=np.random.default_rng(4).normal(size=(2,400,3)).astype('float32')
        before=x.copy();g=GafTransform().fit(x);u,_=g.scale(x)
        phi=np.arccos(u.astype('float64').transpose(0,2,1))
        reference=np.cos(phi[:,:,:,None]+phi[:,:,None,:])
        np.testing.assert_allclose(g.transform(x),reference,atol=1e-6)
        np.testing.assert_array_equal(g.transform(x),GafTransform.from_state(g.state()).transform(x))
        np.testing.assert_array_equal(x,before)
        self.assertEqual(g.transform(x).shape,(2,3,32,32))

    def test_test_extremes_do_not_change_training_limits(self):
        train=np.linspace(-1,1,1200,dtype='float32').reshape(1,400,3)
        g=GafTransform().fit(train);state=g.state()
        held=np.full((1,400,3),100,dtype='float32')
        images=g.transform(held)
        self.assertEqual(g.state(),state)
        np.testing.assert_allclose(images,1)
        const=GafTransform().fit(np.zeros((1,400,3),dtype='float32'))
        np.testing.assert_allclose(const.transform(held),-.5,atol=1e-6)
        with self.assertRaises(ValueError):g.transform(np.zeros((1,400,6)))

    def test_cnn_parameter_contract_and_reload(self):
        torch.set_num_threads(2);seed_all(10);model=SmallGafCNN()
        self.assertEqual(sum(p.numel() for p in model.parameters()),architecture()['parameters'])
        image=np.zeros((2,3,32,32),dtype='float32')
        first=predict(model,image)
        other=SmallGafCNN();other.load_state_dict(model.state_dict())
        for left,right in zip(first,predict(other,image)):np.testing.assert_array_equal(left,right)


if __name__=='__main__':unittest.main()
