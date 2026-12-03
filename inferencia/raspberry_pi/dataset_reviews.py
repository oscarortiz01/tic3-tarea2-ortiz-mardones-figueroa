"""Lectura verificada y de solo lectura de las revisiones independientes.

No importa herramientas de cierre ni escribe CSV o metadatos. Los hashes se
reutilizan mientras no cambien tamaño, inode o tiempos del archivo.
"""
import hashlib
import json
from pathlib import Path

from sessions import PEOPLE


class DatasetReadError(ValueError):
    """Un archivo no permite acreditar una revisión consistente."""


def read_object(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf8'))
        if not isinstance(value, dict):
            raise ValueError('se esperaba un objeto JSON')
        return value
    except (OSError, ValueError) as error:
        raise DatasetReadError(f'{path}: {error}') from error


def file_stamp(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class ReviewReader:
    def __init__(self):
        self._hashes = {}

    def digest(self, path):
        path = Path(path)
        before = file_stamp(path)
        previous = self._hashes.get(path)
        if previous and previous[0] == before:
            return previous[1]
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        if file_stamp(path) != before:
            raise DatasetReadError(f'Archivo en escritura: {path}')
        result = digest.hexdigest()
        self._hashes[path] = before, result
        return result

    def read(self, root):
        """Devuelve sesiones por ID y problemas; una copia dañada no acredita tiempo."""
        records, issues = {}, []
        root = Path(root)
        for subject in PEOPLE:
            folder = root / subject
            manifest_path = folder / 'revision.json'
            if not manifest_path.exists():
                continue
            try:
                manifest = read_object(manifest_path)
                if manifest.get('status') != 'closed' or manifest.get('subject') != subject:
                    raise DatasetReadError(f'Revisión sin cierre compatible: {subject}')
                hashes = manifest.get('reviewed_sha256')
                if not isinstance(hashes, dict) or not hashes:
                    raise DatasetReadError(f'Revisión sin hashes: {subject}')
                for name, expected in hashes.items():
                    path = folder / name
                    if not path.resolve().is_relative_to(folder.resolve()):
                        raise DatasetReadError(f'Ruta fuera de la revisión: {name}')
                    if self.digest(path) != expected:
                        raise DatasetReadError(f'Hash distinto en revisión: {subject}/{name}')
                subject_records = {}
                for name in hashes:
                    relative = Path(name)
                    if len(relative.parts) != 3 or relative.parts[0] != 'dataset' or relative.name != 'metadata.json':
                        continue
                    meta = read_object(folder / relative)
                    sid = relative.parts[1]
                    if meta.get('session_id') != sid or meta.get('sujeto') != subject or meta.get('tipo_prueba') != 'dataset':
                        raise DatasetReadError(f'Identidad inconsistente: {subject}/{sid}')
                    if f'dataset/{sid}/raw.csv' not in hashes or f'dataset/{sid}/data.csv' not in hashes:
                        raise DatasetReadError(f'Revisión sin CSV acreditados: {subject}/{sid}')
                    if sid in subject_records or sid in records:
                        raise DatasetReadError(f'Sesión repetida en revisiones: {sid}')
                    subject_records[sid] = meta
                records.update(subject_records)
            except (DatasetReadError, OSError, TypeError) as error:
                issues.append(str(error))
        return records, issues
