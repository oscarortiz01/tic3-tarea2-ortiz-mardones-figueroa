"""Secuencias 400x3 normalizadas por entrenamiento y LSTM CPU compacta."""
import numpy as np
import torch
from torch import nn


def windows(x):
    x=np.asarray(x)
    if x.ndim!=3 or x.shape[1:]!=(400,3) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Se requieren secuencias finitas (N,400,3), ax/ay/az en g.')
    return x


class SequenceNormalizer:
    def fit(self,x):
        x=windows(x).astype(np.float64)
        self.mean=x.mean(axis=(0,1));self.std=x.std(axis=(0,1))
        self.scale=np.where(self.std>1e-8,self.std,1.)
        self.n_windows=len(x)
        return self

    def transform(self,x):
        x=windows(x)
        return np.ascontiguousarray((x.astype(np.float64)-self.mean)/self.scale,dtype=np.float32)

    def state(self):
        return dict(type='global_training_axis_zscore_v1',input_columns=['ax','ay','az'],unit='g',fs_hz=200,
                    range_g=8,original_window_samples=400,output_shape=[400,3],tensor_order='NTC',dtype='float32',
                    mean_g=self.mean.tolist(),std_g=self.std.tolist(),scale_g=self.scale.tolist(),std_ddof=0,
                    n_fit_windows=self.n_windows,n_fit_sample_instances=self.n_windows*400,
                    constant_std_threshold_g=1e-8,constant_axis_scale_g=1.,per_window_normalization=False,
                    transform='(ax/ay/az - mean_train_axis) / scale_train_axis; float64 arithmetic then float32 tensor',
                    pooling=False,downsampling=False,interpolation=False,window_modified_on_disk=False,
                    overlapping_samples='Cada ventana de entrenamiento pesa igual; muestras solapadas cuentan en sus respectivas ventanas.')

    @classmethod
    def from_state(cls,state):
        if state['type']!='global_training_axis_zscore_v1' or state['input_columns']!=['ax','ay','az'] or state['output_shape']!=[400,3]:
            raise ValueError('Normalización de secuencias incompatible.')
        obj=cls();obj.mean=np.asarray(state['mean_g'],dtype=np.float64)
        obj.std=np.asarray(state['std_g'],dtype=np.float64);obj.scale=np.asarray(state['scale_g'],dtype=np.float64)
        obj.n_windows=int(state['n_fit_windows'])
        if any(a.shape!=(3,) or not np.isfinite(a).all() for a in (obj.mean,obj.std,obj.scale)) or np.any(obj.scale<=0):
            raise ValueError('Estadísticos de normalización inválidos.')
        return obj


class SmallSequenceLSTM(nn.Module):
    def __init__(self,hidden=32):
        super().__init__()
        if hidden not in (16,32):raise ValueError('Ancho fuera de la rejilla prevista.')
        self.hidden=hidden
        self.rnn=nn.LSTM(3,hidden,num_layers=1,batch_first=True,bidirectional=False,dropout=0)
        self.dense=nn.Linear(hidden,16)
        self.output=nn.Linear(16,5)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(400,3):raise ValueError('La LSTM recibe las 400 muestras y tres canales.')
        _,(h,_) = self.rnn(x)  # h0/c0 cero en CADA ventana, sin estado entre llamadas.
        return self.output(torch.relu(self.dense(h[-1])))


def architecture(hidden):
    count=4*hidden*(3+hidden)+8*hidden+16*(hidden+1)+5*17
    return dict(name='SmallSequenceLSTM_v1',input_shape=[400,3],tensor_order='NTC',hidden_size=hidden,
                layers=1,bidirectional=False,dropout=0,initial_h_c='zeros for every window; never carried between batches/sessions',
                summary='Último estado h después de 400 pasos -> Dense 16 -> ReLU -> Dense 5 logits',
                parameter_count=count,weights_fp32_bytes=count*4,gate_order=['i','f','g','o'],
                gate_activations=['sigmoid','sigmoid','tanh','sigmoid'],
                gate_equations='gates=W_ih*x+b_ih+W_hh*h+b_hh; c=f*c+i*g; h=o*tanh(c)',
                weight_ih_shape=[4*hidden,3],weight_hh_shape=[4*hidden,hidden],bias='Dos biases PyTorch, b_ih y b_hh; sumar ambos en C.',
                class_order=['caminar','trotar','correr','saltar','quieto'],
                future_c='Conservar normalización por eje, 400 pasos, orden i/f/g/o, h0=c0=0 y capas densas; C/prueba_pc pendientes.')
