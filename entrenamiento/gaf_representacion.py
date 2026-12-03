"""GASF por eje: ventanas originales 400x3 -> PAA32 -> 3x32x32."""
import numpy as np

SIZE = 32
PAA_EDGES = np.cumsum([0]+[13]*16+[12]*16).astype(int)


def windows(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(400,3) or not len(x) or not np.isfinite(x).all():
        raise ValueError('GAF requiere (N,400,3) finito, ax/ay/az en g.')
    return x


def paa32(x):
    x=windows(x)
    return np.stack([x[:,a:b,:].mean(axis=1,dtype=np.float32)
                     for a,b in zip(PAA_EDGES[:-1],PAA_EDGES[1:])],axis=1)


class GafTransform:
    def fit(self,x):
        x=windows(x)
        self.minimum=x.min(axis=(0,1));self.maximum=x.max(axis=(0,1))
        return self

    def scale(self,x):
        reduced=paa32(x)
        width=self.maximum-self.minimum
        constant=width<=np.float32(1e-8)
        u=(reduced-self.minimum)/np.where(constant,np.float32(1),width)
        u[:,:,constant]=np.float32(.5)
        clipped=((u<0)|(u>1)).sum(axis=(0,1)).tolist()
        return np.clip(u,0,1),clipped

    def transform(self,x):
        u,_=self.scale(x)
        u=u.transpose(0,2,1)  # N,ax/ay/az,tiempo PAA
        sine=np.sqrt(np.maximum(np.float32(0),np.float32(1)-u*u))
        gaf=u[:,:,:,None]*u[:,:,None,:]-sine[:,:,:,None]*sine[:,:,None,:]
        return np.ascontiguousarray(gaf,dtype=np.float32)

    def state(self):
        return dict(type='GASF',formula='cos(phi_i+phi_j), phi=acos(u); equivalente u_i*u_j-sqrt(1-u_i^2)*sqrt(1-u_j^2)',
                    input_columns=['ax','ay','az'],input_shape=[400,3],fs_hz=200,range_g=8,unit='g',
                    paa_points=32,paa_edges=PAA_EDGES.tolist(),paa_blocks='16 bloques de 13 muestras, luego 16 de 12; sin solapar',
                    scaling='min/max por eje sobre muestras RAW de entrenamiento exclusivamente; u en [0,1], recorte al aplicar',
                    minimum_g=self.minimum.tolist(),maximum_g=self.maximum.tolist(),constant_axis_threshold_g=1e-8,
                    constant_axis_value=.5,output_logical_shape=[32,32,3],tensor_order='NCHW',
                    tensor_shape=[3,32,32],channel_order=['ax','ay','az'],dtype='float32',gaf_range=[-1,1],
                    original_windows_modified=False,per_window_minmax=False,gyroscope_used=False,
                    paa_time_support_s='0.065 s en los primeros 16 bloques; 0.060 s en los últimos 16; ventana completa de 2 s')

    @classmethod
    def from_state(cls,state):
        if (state['type']!='GASF' or state['input_columns']!=['ax','ay','az']
                or state['paa_edges']!=PAA_EDGES.tolist() or state['tensor_shape']!=[3,32,32]
                or state['tensor_order']!='NCHW'):
            raise ValueError('Representación GAF incompatible.')
        obj=cls();obj.minimum=np.asarray(state['minimum_g'],dtype=np.float32)
        obj.maximum=np.asarray(state['maximum_g'],dtype=np.float32)
        if (obj.minimum.shape!=(3,) or obj.maximum.shape!=(3,) or not np.isfinite(obj.minimum).all()
                or not np.isfinite(obj.maximum).all() or np.any(obj.maximum<obj.minimum)):
            raise ValueError('Límites GAF inválidos.')
        return obj
