"""Representación ML fija de ventanas ax/ay/az; no utiliza metadatos."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

CHANNELS = ('ax', 'ay', 'az', 'magnitud')
STATS = ('media', 'std', 'min', 'max', 'rango', 'rms', 'frecuencia_dominante_hz', 'energia_fft')
FEATURE_NAMES = tuple(f'{channel}_{stat}' for channel in CHANNELS for stat in STATS) + ('corr_xy', 'corr_xz', 'corr_yz')


def validate_windows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (400, 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Se requieren ventanas finitas (N,400,3) en orden ax,ay,az, en g.')
    return x


class AccelerationFeatures(TransformerMixin, BaseEstimator):
    """Adaptación de las 35 características del ejemplo docente a 200 Hz.

    Transformación por ventana, sin estadísticos aprendidos de otras ventanas.
    FFT de señal centrada, rectangular; resolución 0,5 Hz. Energía igual a
    sum(abs(rfft(s-media))**2)/400, como en la referencia. No estima velocidad.
    """
    def fit(self, X, y=None):
        validate_windows(X)
        self.n_features_in_ = 3
        return self

    def transform(self, X):
        x = validate_windows(X)
        signals = np.concatenate((x, np.linalg.norm(x, axis=2)[..., None]), axis=2)
        mean = signals.mean(axis=1)
        centered = signals - mean[:, None, :]
        power = np.abs(np.fft.rfft(centered, axis=1))**2
        power[:, 0, :] = 0  # Elimina el componente DC, incluido su error numérico.
        energy = power.sum(axis=1)
        frequencies = np.fft.rfftfreq(400, d=1/200)
        dominant = np.where(energy > 1e-20, frequencies[power.argmax(axis=1)], 0.)
        features = np.stack((mean, signals.std(axis=1), signals.min(axis=1),
                             signals.max(axis=1), np.ptp(signals, axis=1),
                             np.sqrt(np.mean(signals**2, axis=1)), dominant, energy/400), axis=2)
        centered_axes = x - x.mean(axis=1, keepdims=True)
        correlations = []
        for a,b in ((0,1), (0,2), (1,2)):
            numerator = np.sum(centered_axes[:,:,a]*centered_axes[:,:,b], axis=1)
            denominator = np.sqrt(np.sum(centered_axes[:,:,a]**2, axis=1)*np.sum(centered_axes[:,:,b]**2, axis=1))
            correlations.append(np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator>0), -1, 1))
        result = np.column_stack((features.reshape(len(x), -1), *correlations))
        if not np.isfinite(result).all():
            raise ValueError('Características no finitas.')
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)
