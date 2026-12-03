"""Pruebas de parejas de entradas, gradientes y contrato de fusión."""
import unittest
import numpy as np
import torch
from cnn_lstm_fusion import FusionCNNLSTM,FusionPreprocessor,architecture


class FusionTests(unittest.TestCase):
    def test_preprocessing_preserves_pair_order_and_training_only_statistics(self):
        x=np.random.default_rng(5).normal(size=(4,400,3)).astype('float32');copy=x.copy()
        p=FusionPreprocessor().fit(x[:3]);state=p.state();g,s=p.transform(x)
        self.assertEqual(g.shape,(4,3,32,32));self.assertEqual(s.shape,(4,400,3))
        for i in range(4):
            gi,si=p.transform(x[i:i+1]);np.testing.assert_array_equal(g[i],gi[0]);np.testing.assert_array_equal(s[i],si[0])
        p.transform(np.full((1,400,3),1e6,dtype='float32'));self.assertEqual(state,p.state())
        q=FusionPreprocessor.from_state(state)
        for a,b in zip(p.transform(x),q.transform(x)):np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(x,copy)

    def test_both_branches_receive_gradients_and_have_declared_parameters(self):
        torch.set_num_threads(2);torch.manual_seed(4)
        for hidden in (16,32):
            m=FusionCNNLSTM(hidden)
            self.assertEqual(sum(p.numel() for p in m.parameters()),architecture(hidden)['parameter_count'])
            g=torch.randn(2,3,32,32);s=torch.randn(2,400,3)
            loss=torch.nn.functional.cross_entropy(m(g,s),torch.tensor([0,1]));loss.backward()
            self.assertGreater(float(m.cnn[0].weight.grad.abs().sum()),0)
            self.assertGreater(float(m.rnn.weight_ih_l0.grad.abs().sum()),0)
            with self.assertRaises(ValueError):m(g[:1],s)
            with self.assertRaises(ValueError):m(g,s[:,:200])


if __name__=='__main__':unittest.main()
