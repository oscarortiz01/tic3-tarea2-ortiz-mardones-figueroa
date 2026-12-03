"""Avance del dataset por persona y actividad, independiente de Qt y del socket."""
from dataclasses import dataclass, field
from pathlib import Path
import math

from dataset_reviews import DatasetReadError, ReviewReader, file_stamp, read_object
from sessions import ACTIVITIES, PEOPLE
from settings import CAPTURE_HZ
from review_evidence import review_eligible_closure

APPROVED_MINIMUM_S = 180.0
CAPTURE_TARGET_S = 183.0  # Total por actividad y persona, nunca por segmento.
IDENTITY = ('sujeto', 'label', 'tipo_prueba', 'session_id', 'fs_hz', 'range_g', 'protocol', 'mode', 'source')


@dataclass
class ActivityProgress:
    subject: str
    activity: str
    recorded_s: float = 0.0
    approved_s: float = 0.0
    segments: int = 0
    pending: int = 0

    @property
    def missing_s(self):
        return max(0.0, APPROVED_MINIMUM_S - self.approved_s)

    @property
    def completed(self):
        return self.approved_s >= APPROVED_MINIMUM_S


@dataclass
class DatasetProgress:
    activities: list = field(default_factory=lambda: [
        ActivityProgress(subject, activity) for subject in PEOPLE for activity in ACTIVITIES])
    issues: list = field(default_factory=list)


def seconds_metric(meta, name):
    value = meta.get('metrics', {}).get(name, 0.0 if name == 'recorded_s' else None)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise DatasetReadError(f"Tiempo inválido: {meta.get('session_id')}/{name}")
    return float(value)


def is_approved(meta):
    return (meta.get('review', {}).get('status') == 'approved'
            and meta.get('source') == 'sensor_real' and meta.get('state') == 'closed'
            and meta.get('completed') is True
            and review_eligible_closure(meta))


class DatasetTracker:
    def __init__(self, capture_root, reviewed_root=None, fs_hz=CAPTURE_HZ):
        self.capture_root = Path(capture_root)
        self.reviewed_root = Path(reviewed_root) if reviewed_root is not None else self.capture_root.parent / 'dataset_revisado'
        self.fs_hz = fs_hz
        self.reader = ReviewReader()
        self._signature = None

    def signature(self):
        # Incluye CSV revisados y raw originales: detecta revisiones nuevas,
        # sustituciones atómicas, borrados y daños sin releerlos cada segundo.
        paths = set((self.capture_root / 'dataset').glob('*/metadata.json'))
        paths.update((self.capture_root / 'dataset').glob('*/raw.csv'))
        paths.update(p for p in self.reviewed_root.rglob('*') if p.is_file())
        return tuple((str(p), file_stamp(p)) for p in sorted(paths))

    def refresh(self, force=False):
        signature = self.signature()
        if not force and signature == self._signature:
            return None
        report = DatasetProgress()
        records = {}
        for path in sorted((self.capture_root / 'dataset').glob('*/metadata.json')):
            try:
                meta = read_object(path)
                sid = meta.get('session_id')
                if not isinstance(sid, str) or sid != path.parent.name or sid in records:
                    raise DatasetReadError(f'Identificador repetido o inconsistente: {path}')
                records[sid] = (meta, path.parent)
            except DatasetReadError as error:
                report.issues.append(str(error))
        reviewed, issues = self.reader.read(self.reviewed_root)
        report.issues.extend(issues)
        grouped = {(row.subject, row.activity): row for row in report.activities}
        for sid in sorted(records.keys() | reviewed.keys()):
            row = None
            original, folder = records.get(sid, (reviewed[sid] if sid in reviewed else {}, None))
            try:
                subject, activity = original.get('sujeto'), original.get('label')
                if original.get('tipo_prueba') != 'dataset' or original.get('source') != 'sensor_real':
                    continue
                if (subject, activity) not in grouped:
                    raise DatasetReadError(f'Persona o actividad desconocida: {sid}')
                if original.get('fs_hz') != self.fs_hz:
                    report.issues.append(f'{sid}: {original.get("fs_hz")} Hz, fuera del acumulado de {self.fs_hz} Hz')
                    continue
                row = grouped[subject, activity]
                row.segments += 1
                row.recorded_s += seconds_metric(original, 'recorded_s')
                chosen = original
                # El original pendiente NO oculta la aprobación independiente.
                # Una revisión explícita posterior del original sí prevalece.
                candidate = reviewed.get(sid)
                if candidate and folder is not None:
                    if any(original.get(key) != candidate.get(key) for key in IDENTITY):
                        raise DatasetReadError(f'Etiquetas distintas entre original y revisión: {sid}')
                    expected = candidate.get('provenance', {}).get('original_sha256', {}).get('raw.csv')
                    if expected is None or self.reader.digest(folder / 'raw.csv') != expected:
                        raise DatasetReadError(f'El original no coincide con la revisión: {sid}')
                    source_review = original.get('review', {})
                    copy_review = candidate.get('review', {})
                    newer_explicit = (source_review.get('status') in ('approved', 'rejected')
                                      and source_review.get('reviewed_at', '') > copy_review.get('reviewed_at', ''))
                    if not newer_explicit:
                        chosen = candidate
                if is_approved(chosen):
                    useful = seconds_metric(chosen, 'useful_s')
                    if useful > seconds_metric(original, 'recorded_s'):
                        raise DatasetReadError(f'Tiempo aprobado mayor que el registrado: {sid}')
                    row.approved_s += useful
                elif chosen.get('review', {}).get('status') != 'rejected':
                    row.pending += 1
            except (DatasetReadError, OSError, TypeError, AttributeError) as error:
                report.issues.append(str(error))
                # Una captura que no puede acreditarse continúa pendiente.
                if row is not None:
                    row.pending += 1
        self._signature = signature
        return report
