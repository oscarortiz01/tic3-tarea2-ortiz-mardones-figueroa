"""CNN CPU pequeña; operadores básicos y pesos explícitos para futura C."""
import numpy as np
import torch
from torch import nn


class SmallGafCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv2d(3,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(16*8*8,32),nn.ReLU(),nn.Linear(32,5))

    def forward(self,x):
        return self.layers(x)


def architecture():
    return dict(name='SmallGafCNN_v1',input=[3,32,32],class_order=['caminar','trotar','correr','saltar','quieto'],
                layers=['Conv2d 3->8 k3 s1 padding1 bias','ReLU','MaxPool2d k2 s2',
                        'Conv2d 8->16 k3 s1 padding1 bias','ReLU','MaxPool2d k2 s2',
                        'Flatten NCHW 16x8x8=1024','Linear 1024->32 bias','ReLU','Linear 32->5 bias'],
                output='5 logits; softmax solo al informar probabilidades, sin calibración',
                conv_weights_order='OIHW',conv_is_cross_correlation=True,dense_weights_order='OI',parameters=34357,
                weights_fp32_bytes=137428,input_fp32_bytes=12288,
                largest_single_activation_batch1_fp32_bytes=32768,
                memory_numbers='Conteos de tensores; no representan consumo total del runtime ni mediciones de hardware destino.',
                future_c='Debe conservar PAA32, escalado entrenado, GASF y orden NCHW. Requiere Conv2D, ReLU, MaxPool, Dense y softmax; verificar equivalencia con prueba_pc. No se ha exportado ni validado C.')


def seed_all(seed):
    np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def predict(model,images,batch=64):
    model.eval();outputs=[]
    with torch.inference_mode():
        for start in range(0,len(images),batch):
            outputs.append(model(torch.from_numpy(images[start:start+batch])).numpy())
    logits=np.concatenate(outputs)
    probabilities=torch.softmax(torch.from_numpy(logits),dim=1).numpy()
    return logits,probabilities,logits.argmax(axis=1)
