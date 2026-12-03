"""Elegibilidad explícita de copias con recuperación parcial, nunca del original."""
import re


def verified_partial_recovery(meta):
    proof = meta.get('partial_recovery') or {}
    summary = meta.get('device_summary') or {}
    provenance = meta.get('provenance') or {}
    review = meta.get('review') or {}
    if not (proof.get('status') == 'verified_received_samples'
            and proof.get('version') == 1
            and review.get('scope') == 'technical_review_authorized_by_user'
            and meta.get('state') == 'closed' and meta.get('completed') is True
            and meta.get('source') == 'sensor_real' and meta.get('tipo_prueba') == 'dataset'
            and (meta.get('protocol'), meta.get('fs_hz'), meta.get('range_g'), meta.get('mode')) == ('UDP',200,8,'parallel')
            and summary.get('transport_ok') is False
            and proof.get('original_transport_ok') is False
            and proof.get('session_id') == meta.get('session_id')):
        return False
    digest = proof.get('raw_sha256', '')
    if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest):
        return False
    if digest != provenance.get('original_sha256', {}).get('raw.csv'):
        return False
    keys = ('received_samples','first_sample_id','last_sample_id','first_received_us','last_received_us')
    if any(type(proof.get(key)) is not int or proof[key] < 0 for key in keys):
        return False
    return (proof['received_samples'] > 0
            and proof['first_sample_id'] <= proof['last_sample_id'] < meta.get('target_samples',0)
            and summary.get('start_us',-1) <= proof['first_received_us'] < proof['last_received_us'] <= summary.get('end_us',-1)
            and isinstance(proof.get('evidence'),dict) and bool(proof['evidence']))


def review_eligible_closure(meta):
    return ((meta.get('completed') is True and (meta.get('device_summary') or {}).get('transport_ok') is True)
            or verified_partial_recovery(meta))
