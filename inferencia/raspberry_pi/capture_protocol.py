"""Validación pura del protocolo v2; sin sockets, archivos, GUI ni temporizadores."""
import math

from settings import SAMPLES_PER_MESSAGE
from timing_diagnostics import valid_timing_diagnostics


def session_end_error(message, metadata):
    """Conserva las comprobaciones y mensajes del servidor anterior."""
    required = ('attempted', 'acquired', 'queue_dropped', 'sensor_errors', 'not_ready',
                'missed_deadlines', 'samples_sent', 'packets_sent', 'start_us', 'end_us')
    if any(type(message.get(key)) is not int or message[key] < 0 for key in required):
        return 'Resumen de cierre inválido.'
    optional = ('ready_retries', 'not_ready_checks', 'omitted_samples', 'acquisition_revision')
    if any(key in message and (type(message[key]) is not int or message[key] < 0) for key in optional):
        return 'Contadores de reintento inválidos.'
    if 'omitted_samples' in message and message['omitted_samples'] != message['attempted'] - message['acquired']:
        return 'Contador de muestras omitidas inconsistente.'
    if not (message['samples_sent'] <= message['acquired'] <= message['attempted'] <= metadata['target_samples']
            and message['end_us'] >= message['start_us']):
        return 'Contadores inconsistentes.'
    if 'timing_diagnostics' in message and not valid_timing_diagnostics(
            message['timing_diagnostics'], metadata['fs_hz'], metadata['target_samples'], message):
        return 'Diagnóstico temporal inválido.'
    return None


def valid_block(message, metadata, transport):
    if message.get('type') != 'block' or message.get('sid') != metadata['session_id'] or transport != metadata['protocol']:
        return False
    if message.get('protocol') != transport or message.get('unit') != 'm/s2':
        return False
    samples = message.get('samples')
    if not isinstance(samples, list) or not 1 <= len(samples) <= 10:
        return False
    if any(type(message.get(key)) is not int or message[key] < 0 for key in ('block', 'part', 'total_parts')):
        return False
    max_parts = math.ceil(metadata['fs_hz'] / SAMPLES_PER_MESSAGE)
    if not 1 <= message['part'] <= message['total_parts'] <= max_parts:
        return False
    for sample in samples:
        if not isinstance(sample, list) or len(sample) != 8 or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in sample):
            return False
        if sample[0] != int(sample[0]) or not 0 <= sample[0] < metadata['target_samples'] or sample[1] != int(sample[1]) or sample[1] < 0:
            return False
    return True
