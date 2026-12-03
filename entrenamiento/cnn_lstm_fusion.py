"""Fusión GASF-CNN + LSTM de la misma ventana, sin pesos preentrenados."""
import numpy as np
import torch
from torch import nn
from cnn_gaf_modelo import SmallGafCNN
from gaf_representacion import GafTransform
from lstm_secuencias import SequenceNormalizer


class FusionPreprocessor:
    def fit(self,x):
        self.gaf=GafTransform().fit(x)
        self.sequence=SequenceNormalizer().fit(x)
        return self

    def transform(self,x):
        return self.gaf.transform(x),self.sequence.transform(x)

    def state(self):
        return dict(type='paired_GASF32_sequence400_v1',input_columns=['ax','ay','az'],
                    source_shape=[400,3],gaf=self.gaf.state(),sequence=self.sequence.state(),
                    alignment='Ambas ramas derivan de exactamente la misma ventana e índice.',
                    gyro_or_metadata_predictors=False,scaling_fitted_on='training subset only')

    @classmethod
    def from_state(cls,state):
        if state['type']!='paired_GASF32_sequence400_v1' or state['input_columns']!=['ax','ay','az']:
            raise ValueError('Contrato de fusión incompatible.')
        obj=cls();obj.gaf=GafTransform.from_state(state['gaf'])
        obj.sequence=SequenceNormalizer.from_state(state['sequence'])
        return obj


class FusionCNNLSTM(nn.Module):
    def __init__(self,hidden=32):
        super().__init__()
        if hidden not in (16,32):raise ValueError('Ancho fuera de la rejilla.')
        self.hidden=hidden
        # Solo se reutiliza el código de arquitectura; estos pesos nacen nuevos.
        self.cnn=nn.Sequential(*list(SmallGafCNN().layers.children())[:-1])
        self.rnn=nn.LSTM(3,hidden,num_layers=1,batch_first=True,bidirectional=False,dropout=0)
        self.sequence_dense=nn.Linear(hidden,16)
        self.fusion=nn.Sequential(nn.Linear(48,16),nn.ReLU(),nn.Linear(16,5))

    def forward(self,gaf,sequence):
        if (gaf.ndim!=4 or gaf.shape[1:]!=(3,32,32) or sequence.ndim!=3
                or sequence.shape[1:]!=(400,3) or len(gaf)!=len(sequence)):
            raise ValueError('Se requieren parejas GAF 3x32x32 y secuencia 400x3.')
        image_features=self.cnn(gaf)
        _,(h,_) = self.rnn(sequence)  # h0/c0 cero por ventana.
        sequence_features=torch.relu(self.sequence_dense(h[-1]))
        return self.fusion(torch.cat((image_features,sequence_features),dim=1))


def architecture(hidden):
    count=34192+(4*hidden*(3+hidden)+8*hidden)+(hidden*16+16)+869
    return dict(name='PairedGASFSequenceFusion_v1',inputs=dict(gaf=[3,32,32],sequence=[400,3]),
                input_orders=dict(gaf='NCHW',sequence='NTC'),same_window_required=True,
                cnn='CNN GASF anterior sin clasificador final: embedding ReLU de 32',
                recurrent=dict(input_size=3,hidden_size=hidden,layers=1,bidirectional=False,
                               initial_state='h=c=0 per window',gate_order=['i','f','g','o'],
                               projection='Último h -> Dense 16 -> ReLU'),
                fusion='Concat CNN32 + LSTM16 -> Dense 48x16 -> ReLU -> Dense 16x5 logits',
                training='Joint end-to-end from scratch for EVERY fit; no previous learned weights loaded',
                parameter_count=count,weights_fp32_bytes=count*4,
                class_order=['caminar','trotar','correr','saltar','quieto'],
                future_c='Mantener PAA32, GASF, normalización de secuencia, 400 pasos y concatenación CNN32-LSTM16. Exportación y prueba_pc pendientes.')


def predict_fusion(model,gaf,sequence,batch=64):
    if len(gaf)!=len(sequence):raise ValueError('Ramas desalineadas.')
    model.eval();outputs=[]
    with torch.inference_mode():
        for start in range(0,len(sequence),batch):
            outputs.append(model(torch.from_numpy(gaf[start:start+batch]),
                                 torch.from_numpy(sequence[start:start+batch])).numpy())
    logits=np.concatenate(outputs);probabilities=torch.softmax(torch.from_numpy(logits),dim=1).numpy()
    return logits,probabilities,logits.argmax(axis=1)
