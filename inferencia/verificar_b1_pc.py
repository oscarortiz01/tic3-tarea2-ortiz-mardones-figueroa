#!/usr/bin/env python3
"""Comprobación en PC de la carga e inferencia B1 (RF8) sobre las 2.453 ventanas guardadas.

Verifica, sin reentrenar y sin modificar artefactos de la Parte A:
1. Carga íntegra de los seis modelos finales desde `entrenamiento/despliegue/` con su preprocesamiento guardado.
2. Reproducción exacta de las clases y scores de `referencia_python.npz` en modo lote.
3. Reproducción exacta de las clases en modo ventana-a-ventana (simulando 1 predicción/s en B1)
   y medición de tiempos de inferencia por ventana en PC.
"""
from __future__ import annotations

import os

for _env_key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_env_key, '1')

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'entrenamiento') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'entrenamiento'))

from inferencia.modelos_b1 import (  # noqa: E402
    CLASS_NAMES,
    MODEL_NAMES,
    discover_selected_package,
    load_model,
)
from protocolo_ml import load_snapshot  # noqa: E402


def verify_b1_on_pc(
    *,
    package_dir: Path | None = None,
    single_window_count: int | None = None,
    torch_threads: int = 1,
    verify_hashes: bool = True,
) -> dict:
    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)

    pkg = discover_selected_package(package_dir)
    windows, true_labels, subjects, sessions, _, _, _ = load_snapshot()
    total_windows = len(windows)
    n_stream = total_windows if single_window_count is None else min(single_window_count, total_windows)

    summary_models = []
    all_passed = True

    for model_name in MODEL_NAMES:
        t_load0 = time.perf_counter()
        loaded = load_model(model_name, package_dir=pkg, verify_hashes=verify_hashes)
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        ref_path = pkg / 'nuevos' / model_name / 'referencia_python.npz'
        with np.load(ref_path, allow_pickle=False) as ref:
            ref_preds = ref['predictions'].copy()
            ref_scores = ref['scores'].copy()
            ref_logits = ref['logits'].copy() if 'logits' in ref.files else None

        # 1. Inferencia en lote sobre todas las ventanas guardadas
        batch_out = loaded.predict_batch(windows, batch_size=64, check_saturation=True)
        batch_preds = batch_out['predictions']
        batch_scores = batch_out['scores']
        batch_logits = batch_out['logits']

        batch_mismatches = int(np.count_nonzero(batch_preds != ref_preds))
        batch_score_max_diff = float(
            np.abs(batch_scores.astype(np.float64) - ref_scores.astype(np.float64)).max()
        )
        batch_logits_max_diff = (
            float(np.abs(batch_logits.astype(np.float64) - ref_logits.astype(np.float64)).max())
            if ref_logits is not None and batch_logits is not None
            else None
        )

        # 2. Inferencia ventana a ventana (contrato en tiempo real B1)
        stream_preds = np.empty(n_stream, dtype=np.int64)
        stream_scores = np.empty((n_stream, len(CLASS_NAMES)), dtype=np.float64)
        times_ms = np.empty(n_stream, dtype=np.float64)

        for idx in range(n_stream):
            res = loaded.predict_window(windows[idx], check_saturation=True)
            stream_preds[idx] = res.class_id
            stream_scores[idx] = res.scores
            times_ms[idx] = res.inference_time_ms

        stream_mismatches = int(np.count_nonzero(stream_preds != ref_preds[:n_stream]))
        stream_score_max_diff = float(
            np.abs(stream_scores - ref_scores[:n_stream].astype(np.float64)).max()
        )

        # Tolerancias de scores coherentes con la verificación numérica de Parte A
        score_tol = 1e-12 if loaded.family == 'ml' else 5e-5
        passed = (
            batch_mismatches == 0
            and stream_mismatches == 0
            and batch_score_max_diff <= score_tol
            and stream_score_max_diff <= score_tol
        )
        if not passed:
            all_passed = False

        entry = {
            'model': model_name,
            'display_name': loaded.display_name,
            'family': loaded.family,
            'confidence_type': loaded.confidence_type,
            'load_time_ms': round(load_ms, 2),
            'artifact_kb': round(loaded.artifact_bytes / 1024.0, 2),
            'windows_tested_batch': total_windows,
            'batch_exact_matches': total_windows - batch_mismatches,
            'batch_mismatches': batch_mismatches,
            'batch_max_abs_score_diff': batch_score_max_diff,
            'batch_max_abs_logits_diff': batch_logits_max_diff,
            'windows_tested_single': n_stream,
            'single_exact_matches': n_stream - stream_mismatches,
            'single_mismatches': stream_mismatches,
            'single_max_abs_score_diff': stream_score_max_diff,
            'single_time_mean_ms': round(float(times_ms.mean()), 3),
            'single_time_median_ms': round(float(np.median(times_ms)), 3),
            'single_time_p95_ms': round(float(np.percentile(times_ms, 95)), 3),
            'single_time_max_ms': round(float(times_ms.max()), 3),
            'passed': passed,
        }
        summary_models.append(entry)

    return {
        'status': 'verified' if all_passed else 'failed',
        'scope': 'Verificación en PC de carga e inferencia B1 (sin reentrenar); reproduce referencias Python de Parte A.',
        'package_dir': str(pkg),
        'total_windows': total_windows,
        'single_window_tested': n_stream,
        'subjects_present': sorted(set(str(s) for s in subjects)),
        'sessions_present': len(set(str(s) for s in sessions)),
        'torch_threads': torch_threads,
        'all_models_passed': all_passed,
        'models': summary_models,
    }


def _print_table(report: dict) -> None:
    print(f"Paquete verificado: {report['package_dir']}")
    print(
        f"Ventanas Parte A: {report['total_windows']} (lote) / "
        f"{report['single_window_tested']} (ventana a ventana) | Estado: {report['status']}"
    )
    print()
    header = (
        f"{'Modelo':15s} | {'Lote':11s} | {'1x1':11s} | {'MaxΔScore(1x1)':14s} | "
        f"{'Media(ms)':9s} | {'P95(ms)':8s} | {'Carga(ms)':9s} | {'OK':3s}"
    )
    print(header)
    print('-' * len(header))
    for item in report['models']:
        batch_str = f"{item['batch_exact_matches']}/{item['windows_tested_batch']}"
        single_str = f"{item['single_exact_matches']}/{item['windows_tested_single']}"
        print(
            f"{item['model']:15s} | {batch_str:11s} | {single_str:11s} | "
            f"{item['single_max_abs_score_diff']:14.3e} | "
            f"{item['single_time_mean_ms']:9.3f} | {item['single_time_p95_ms']:8.3f} | "
            f"{item['load_time_ms']:9.2f} | {'SI' if item['passed'] else 'NO':3s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--package',
        type=Path,
        default=None,
        help='Ruta opcional del paquete de despliegue (por defecto se detecta automáticamente).',
    )
    parser.add_argument(
        '--single-windows',
        type=int,
        default=None,
        help='Cantidad opcional de ventanas para la prueba 1x1 (por defecto todas: 2453).',
    )
    parser.add_argument(
        '--torch-threads',
        type=int,
        default=1,
        help='Hilos CPU de PyTorch (por defecto 1 para consistencia determinista).',
    )
    parser.add_argument(
        '--save-json',
        type=Path,
        default=None,
        help='Ruta opcional para guardar el informe JSON (debe quedar fuera del paquete protegido).',
    )
    args = parser.parse_args()

    report = verify_b1_on_pc(
        package_dir=args.package,
        single_window_count=args.single_windows,
        torch_threads=args.torch_threads,
    )
    _print_table(report)

    if args.save_json is not None:
        out_path = args.save_json.resolve()
        pkg_path = Path(report['package_dir']).resolve()
        if out_path.is_relative_to(pkg_path):
            raise ValueError('El informe JSON no puede escribirse dentro del paquete protegido.')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'\nInforme guardado en: {out_path}')

    return 0 if report['all_models_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
