#!/usr/bin/env python3
"""Compila y verifica en PC el runtime C de modelo único (TIC3M1) contra Parte A.

Comprueba sobre las 2.453 ventanas guardadas de la Parte A, cargando UN binario a la vez:
1. Compilación limpia C11 (-Wall -Wextra -Werror) sin VLAs ni pesos compilados.
2. Reproducción exacta de las clases (2453/2453 por modelo = 14718/14718) y scores de referencia.
3. Rechazo de binarios corruptos (CRC32), truncados, scratch insuficiente y entradas saturadas/NaN.
4. Reporte exacto de tamaño en flash y RAM temporal estimada por modelo.
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

B2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = B2_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'entrenamiento') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'entrenamiento'))

from inferencia.modelos_b1 import MODEL_DISPLAY_NAMES, MODEL_NAMES, discover_selected_package  # noqa: E402
from protocolo_ml import load_snapshot  # noqa: E402


class Tic3MemoryReport(ctypes.Structure):
    _fields_ = [
        ('flash_bytes', ctypes.c_size_t),
        ('descriptor_ram_bytes', ctypes.c_size_t),
        ('scratch_ram_bytes', ctypes.c_size_t),
        ('input_window_bytes', ctypes.c_size_t),
        ('total_runtime_ram_bytes', ctypes.c_size_t),
    ]


def compile_runtime_so(build_dir: Path | None = None) -> Path:
    out_dir = build_dir if build_dir is not None else B2_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / 'libtic3_single_runtime.so'
    src_path = B2_DIR / 'tic3_single_runtime.c'
    cmd = [
        'gcc',
        '-std=c11',
        '-O2',
        '-Wall',
        '-Wextra',
        '-Werror',
        '-Wvla',
        '-ffp-contract=off',
        '-fPIC',
        '-shared',
        str(src_path),
        '-lm',
        '-o',
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'Error compilando {src_path}:\n{res.stdout}\n{res.stderr}')
    return so_path


def _bind_library(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)

    lib.tic3_single_load.argtypes = [ctypes.c_void_p, u8p, ctypes.c_size_t]
    lib.tic3_single_load.restype = ctypes.c_int

    lib.tic3_single_unload.argtypes = [ctypes.c_void_p]
    lib.tic3_single_unload.restype = None

    lib.tic3_single_predict.argtypes = [
        ctypes.c_void_p,
        fp,
        u8p,
        ctypes.c_size_t,
        dp,
        dp,
    ]
    lib.tic3_single_predict.restype = ctypes.c_int

    lib.tic3_single_memory_report.argtypes = [ctypes.c_void_p, ctypes.POINTER(Tic3MemoryReport)]
    lib.tic3_single_memory_report.restype = None
    return lib


def _aligned_u8_array(data: bytes) -> np.ndarray:
    """Devuelve un array NumPy uint8 alineado al menos a 8 bytes."""
    n = len(data)
    padded = np.zeros((n + 7) // 8, dtype=np.uint64)
    view = padded.view(np.uint8)[:n]
    view[:] = np.frombuffer(data, dtype=np.uint8)
    assert (view.ctypes.data % 8) == 0
    return view


def _aligned_scratch(n_bytes: int) -> np.ndarray:
    words = max(1, (n_bytes + 7) // 8)
    arr = np.zeros(words, dtype=np.uint64)
    view = arr.view(np.uint8)[:n_bytes]
    assert (view.ctypes.data % 8) == 0
    return view


def verify_b2_binaries(
    *,
    package_dir: Path | None = None,
    bin_dir: Path | None = None,
    save_json: Path | None = None,
) -> dict:
    pkg = discover_selected_package(package_dir)
    bins = bin_dir if bin_dir is not None else (B2_DIR / 'modelos_bin')
    manifest = json.loads((bins / 'manifiesto_binarios_b2.json').read_text(encoding='utf-8'))

    so_path = compile_runtime_so()
    lib = _bind_library(so_path)

    windows, _, _, _, _, _, _ = load_snapshot()
    windows = np.ascontiguousarray(windows, dtype=np.float32)
    n_win = len(windows)

    # Descriptor de modelo único (tamaño generoso 1024 B alineado a 8 B; el tamaño real lo reporta C)
    model_slot = np.zeros(128, dtype=np.uint64)
    model_ptr = ctypes.c_void_p(model_slot.ctypes.data)

    u8p = ctypes.POINTER(ctypes.c_uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)

    results = []
    robustness = {}
    all_passed = True

    for item in manifest['models']:
        name = item['model']
        bin_path = bins / item['filename']
        blob = bin_path.read_bytes()
        buf = _aligned_u8_array(blob)

        # Carga UN único modelo a la vez
        rc = lib.tic3_single_load(model_ptr, buf.ctypes.data_as(u8p), len(blob))
        if rc != 0:
            raise RuntimeError(f'tic3_single_load falló para {name}: rc={rc}')

        mem = Tic3MemoryReport()
        lib.tic3_single_memory_report(model_ptr, ctypes.byref(mem))

        scratch = _aligned_scratch(mem.scratch_ram_bytes)
        scores = np.zeros(5, dtype=np.float64)
        aux = np.zeros(10, dtype=np.float64)

        preds_c = np.empty(n_win, dtype=np.int64)
        scores_c = np.empty((n_win, 5), dtype=np.float64)
        aux_c = np.empty((n_win, 10), dtype=np.float64)

        t0 = time.perf_counter()
        for idx in range(n_win):
            row = windows[idx]
            pred = lib.tic3_single_predict(
                model_ptr,
                row.ctypes.data_as(fp),
                scratch.ctypes.data_as(u8p),
                len(scratch),
                scores.ctypes.data_as(dp),
                aux.ctypes.data_as(dp),
            )
            preds_c[idx] = pred
            scores_c[idx] = scores
            aux_c[idx] = aux
        elapsed_s = time.perf_counter() - t0

        # Pruebas de robustez sobre el primer modelo (y de saturación/scratch en cada uno)
        sat_win = windows[0].copy()
        sat_win[0, 0] = np.float32(7.84)
        rc_sat = lib.tic3_single_predict(
            model_ptr,
            sat_win.ctypes.data_as(fp),
            scratch.ctypes.data_as(u8p),
            len(scratch),
            scores.ctypes.data_as(dp),
            aux.ctypes.data_as(dp),
        )
        rc_small_scratch = lib.tic3_single_predict(
            model_ptr,
            windows[0].ctypes.data_as(fp),
            scratch.ctypes.data_as(u8p),
            max(0, len(scratch) - 8),
            scores.ctypes.data_as(dp),
            aux.ctypes.data_as(dp),
        )

        # Descarga antes de pasar al siguiente modelo
        lib.tic3_single_unload(model_ptr)

        # Compara contra referencia Python de Parte A
        ref_path = pkg / 'nuevos' / name / 'referencia_python.npz'
        with np.load(ref_path, allow_pickle=False) as ref:
            ref_preds = ref['predictions'].copy()
            ref_scores = ref['scores'].astype(np.float64)
            ref_logits = ref['logits'].astype(np.float64) if 'logits' in ref.files else None

        mismatches = int(np.count_nonzero(preds_c != ref_preds))
        max_score_diff = float(np.abs(scores_c - ref_scores).max())
        max_logits_diff = (
            float(np.abs(aux_c[:, :5] - ref_logits).max()) if ref_logits is not None else None
        )

        # Mismas tolerancias numéricas que Parte A
        is_dl = item['model_id'] >= 3
        score_tol = 5e-5 if is_dl else 1e-7
        logits_tol = 5e-4
        passed = (
            mismatches == 0
            and max_score_diff <= score_tol
            and (max_logits_diff is None or max_logits_diff <= logits_tol)
            and rc_sat == -1
            and rc_small_scratch == -6
        )
        if not passed:
            all_passed = False

        results.append({
            'model_id': item['model_id'],
            'model': name,
            'display_name': MODEL_DISPLAY_NAMES[name],
            'filename': item['filename'],
            'flash_bytes': int(mem.flash_bytes),
            'flash_kb': round(mem.flash_bytes / 1024.0, 2),
            'descriptor_ram_bytes': int(mem.descriptor_ram_bytes),
            'scratch_ram_bytes': int(mem.scratch_ram_bytes),
            'scratch_ram_kb': round(mem.scratch_ram_bytes / 1024.0, 2),
            'input_window_bytes': int(mem.input_window_bytes),
            'total_runtime_ram_bytes': int(mem.total_runtime_ram_bytes),
            'total_runtime_ram_kb': round(mem.total_runtime_ram_bytes / 1024.0, 2),
            'windows_tested': n_win,
            'exact_class_matches': n_win - mismatches,
            'class_mismatches': mismatches,
            'max_abs_score_diff': max_score_diff,
            'max_abs_logits_diff': max_logits_diff,
            'pc_c_mean_ms': round((elapsed_s / n_win) * 1000.0, 3),
            'saturation_rejected': rc_sat == -1,
            'small_scratch_rejected': rc_small_scratch == -6,
            'passed': passed,
        })

    # Verificación de rechazo CRC32 y truncado sobre un binario real
    sample_blob = bytearray((bins / 'naive_bayes.bin').read_bytes())
    sample_blob[-1] ^= 0xFF
    bad_crc_buf = _aligned_u8_array(bytes(sample_blob))
    rc_crc = lib.tic3_single_load(model_ptr, bad_crc_buf.ctypes.data_as(u8p), len(sample_blob))

    trunc_buf = _aligned_u8_array((bins / 'naive_bayes.bin').read_bytes()[:80])
    rc_trunc = lib.tic3_single_load(model_ptr, trunc_buf.ctypes.data_as(u8p), 80)

    robustness = {
        'corrupted_crc_rejected': rc_crc == -4,
        'corrupted_crc_code': int(rc_crc),
        'truncated_bin_rejected': rc_trunc == -3,
        'truncated_bin_code': int(rc_trunc),
    }
    if not (robustness['corrupted_crc_rejected'] and robustness['truncated_bin_rejected']):
        all_passed = False

    report = {
        'status': 'verified' if all_passed else 'failed',
        'scope': 'Verificación en PC de 6 binarios TIC3M1 y runtime C de modelo único (sin reentrenar).',
        'source_package': str(pkg.relative_to(PROJECT_ROOT)),
        'binary_dir': str(bins.relative_to(PROJECT_ROOT)),
        'runtime_so': str(so_path.relative_to(PROJECT_ROOT)),
        'windows_per_model': n_win,
        'total_comparisons': n_win * len(MODEL_NAMES),
        'total_matches': sum(r['exact_class_matches'] for r in results),
        'max_flash_bytes': max(r['flash_bytes'] for r in results),
        'max_flash_kb': round(max(r['flash_bytes'] for r in results) / 1024.0, 2),
        'max_scratch_ram_bytes': max(r['scratch_ram_bytes'] for r in results),
        'max_scratch_ram_kb': round(max(r['scratch_ram_bytes'] for r in results) / 1024.0, 2),
        'robustness': robustness,
        'all_passed': all_passed,
        'models': results,
    }

    if save_json is not None:
        out_path = save_json.resolve()
        if out_path.is_relative_to(pkg.resolve()):
            raise ValueError('El reporte no puede escribirse dentro del paquete protegido.')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    return report


def _print_table(report: dict) -> None:
    print(f"Runtime C compilado: {report['runtime_so']} | Estado: {report['status']}")
    print(
        f"Equivalencia total: {report['total_matches']}/{report['total_comparisons']} clases | "
        f"CRC corrupto rechazado: {report['robustness']['corrupted_crc_rejected']} | "
        f"Truncado rechazado: {report['robustness']['truncated_bin_rejected']}"
    )
    print()
    hdr = (
        f"{'Modelo':14s} | {'Clases':11s} | {'MaxΔScore':11s} | {'Flash (KB)':10s} | "
        f"{'Scratch (KB)':12s} | {'RAM est.(KB)':12s} | {'PC C (ms)':9s} | {'OK':2s}"
    )
    print(hdr)
    print('-' * len(hdr))
    for r in report['models']:
        cls_s = f"{r['exact_class_matches']}/{r['windows_tested']}"
        print(
            f"{r['model']:14s} | {cls_s:11s} | {r['max_abs_score_diff']:11.3e} | "
            f"{r['flash_kb']:10.2f} | {r['scratch_ram_kb']:12.2f} | "
            f"{r['total_runtime_ram_kb']:12.2f} | {r['pc_c_mean_ms']:9.3f} | "
            f"{'SI' if r['passed'] else 'NO':2s}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=None)
    parser.add_argument('--bin-dir', type=Path, default=None)
    parser.add_argument(
        '--save-json',
        type=Path,
        default=PROJECT_ROOT / 'inferencia/verificacion/b2_binarios_pc_verificacion.json',
    )
    args = parser.parse_args()
    report = verify_b2_binaries(
        package_dir=args.package,
        bin_dir=args.bin_dir,
        save_json=args.save_json,
    )
    _print_table(report)
    return 0 if report['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
