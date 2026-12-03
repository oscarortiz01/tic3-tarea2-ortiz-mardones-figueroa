"""Pruebas de normalización y recurrencia LSTM, sin datos físicos nuevos."""
import unittest
import numpy as np
import torch
from lstm_secuencias import SequenceNormalizer,SmallSequenceLSTM,architecture


class LSTMTests(unittest.TestCase):
    def test_training_statistics_only_and_original_sequence_preserved(self):
        x=np.random.default_rng(3).normal(size=(4,400,3)).astype('float32');before=x.copy()
        normalizer=SequenceNormalizer().fit(x);normalized=normalizer.transform(x)
        self.assertEqual(normalized.shape,(4,400,3))
        np.testing.assert_allclose(normalized.mean(axis=(0,1)),0,atol=1e-6)
        np.testing.assert_allclose(normalized.std(axis=(0,1)),1,atol=1e-6)
        state=normalizer.state();normalizer.transform(np.full((2,400,3),1e6,dtype='float32'))
        self.assertEqual(normalizer.state(),state)
        np.testing.assert_array_equal(normalized,SequenceNormalizer.from_state(state).transform(x))
        np.testing.assert_array_equal(x,before)

    def test_constant_axis_and_invalid_channels(self):
        x=np.ones((2,400,3),dtype='float32');g=SequenceNormalizer().fit(x)
        np.testing.assert_array_equal(g.transform(x),0)
        for shape in [(2,400,6),(2,200,3),(2,3,400)]:
            with self.assertRaises(ValueError):g.transform(np.zeros(shape))

    def test_gate_equations_match_independent_numpy_400_step_recurrence(self):
        torch.set_num_threads(2);torch.manual_seed(2)
        for hidden in (16,32):
            model=SmallSequenceLSTM(hidden);model.eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()),architecture(hidden)['parameter_count'])
            x=np.random.default_rng(4).normal(size=(1,400,3)).astype('float32')
            p={k:v.detach().numpy().astype('float64') for k,v in model.state_dict().items()}
            h=np.zeros(hidden);c=np.zeros(hidden)
            for sample in x[0]:
                gates=p['rnn.weight_ih_l0']@sample+p['rnn.bias_ih_l0']+p['rnn.weight_hh_l0']@h+p['rnn.bias_hh_l0']
                i,f,g,o=np.split(gates,4)
                i=1/(1+np.exp(-i));f=1/(1+np.exp(-f));g=np.tanh(g);o=1/(1+np.exp(-o))
                c=f*c+i*g;h=o*np.tanh(c)
            embedding=np.maximum(p['dense.weight']@h+p['dense.bias'],0)
            reference=p['output.weight']@embedding+p['output.bias']
            with torch.no_grad():actual=model(torch.from_numpy(x)).numpy()[0]
            np.testing.assert_allclose(actual,reference,atol=2e-6)
            # Ningún estado de una llamada anterior altera la siguiente ventana.
            with torch.no_grad():again=model(torch.from_numpy(x)).numpy()[0]
            np.testing.assert_array_equal(again,actual)


if __name__=='__main__':unittest.main()
