"""Contrato de entradas de clasificación; el giroscopio nunca forma parte de X."""
import numpy as np

INPUT_COLUMNS = ('ax','ay','az')
WINDOW_SAMPLES = 400


def acceleration_window(rows):
    if len(rows) != WINDOW_SAMPLES:
        raise ValueError('La entrada debe tener 400 muestras.')
    try:
        values=np.asarray([[float(row[key]) for key in INPUT_COLUMNS] for row in rows],dtype=np.float32)
    except (KeyError,TypeError,ValueError) as error:
        raise ValueError('Ventana sin aceleraciones válidas.') from error
    if values.shape != (WINDOW_SAMPLES,3) or not np.isfinite(values).all():
        raise ValueError('Ventana de acelerómetro inválida.')
    return values
