#!/usr/bin/env python3
"""Comprueba los inventarios permanentes de Parte A sin modificar sus fuentes."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'entrenamiento'))
from protocolo_ml import load_snapshot, protected_hashes, sha

PACKAGE = PROJECT / 'entrenamiento/despliegue/paquete_20261119_203134'


def read(path):
    return json.loads(path.read_text())


def verify():
    failures = []
    counts = {}
    for title, inventory, base in (
        ('datos', PACKAGE / 'datos_antes_sha256.json', PROJECT),
        ('evaluaciones_historicas', PACKAGE / 'evaluaciones_antes_sha256.json', PROJECT),
        ('paquete_seleccionado', PACKAGE / 'SHA256SUMS.json', PACKAGE),
    ):
        files = read(inventory)
        counts[title] = len(files)
        for name, expected in files.items():
            file = base / name
            try:
                actual = sha(file)
            except FileNotFoundError:
                actual = None
            if actual != expected:
                failures.append(str(file.relative_to(PROJECT)))
    expected_data = read(PACKAGE / 'datos_antes_sha256.json')
    if expected_data != protected_hashes():
        failures.append('inventario_de_datos_difiere_o_tiene_archivos_nuevos')
    if failures:
        return dict(status='failed',counts=counts,failures=failures)
    x, y, people, sessions, index, plan, folds = load_snapshot()
    manifest = read(PACKAGE / 'manifiesto_paquete_seleccionado.json')
    assert len(manifest['models']) == 6 and not manifest['package_mixed']
    assert manifest['C_equivalence_verified']
    return dict(status='verified', counts=counts, real_windows=len(x),
                selected_models=6, historical_models=24, partition_files_unchanged=True,
                selected_package_unchanged=True, failures=[],
                scope='Integridad y contrato del snapshot; no ejecuta predicciones ni demuestra clasificación.',
                hardware_contacted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,help='JSON nuevo dentro de verificacion/; nunca sobrescribe.')
    args = parser.parse_args()
    if args.report:
        destination = args.report.resolve()
        if not destination.is_relative_to(PROJECT / 'verificacion') or destination.exists():
            parser.error('--report debe ser un archivo nuevo dentro de verificacion/.')
    result = verify()
    text = json.dumps(result,ensure_ascii=False,indent=2) + '\n'
    if args.report:
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(text)
    print(text,end='')
    raise SystemExit(result['status'] != 'verified')
