#!/usr/bin/env python3
"""Exporta los 6 modelos finales de Parte A a binarios individuales TIC3M1 (sin reentrenar).

Lee únicamente el paquete seleccionado congelado en `entrenamiento/despliegue/`,
verifica hashes SHA-256 contra su manifiesto y genera seis archivos `.bin`
individuales (uno por modelo) + `manifiesto_binarios_b2.json` en `inferencia/b2_esp32/modelos_bin/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'entrenamiento') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'entrenamiento'))

from inferencia.modelos_b1 import (  # noqa: E402
    CLASS_NAMES,
    FS_HZ,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    RANGE_G,
    WINDOW_SAMPLES,
    load_manifest,
)

TIC3_BIN_MAGIC = 0x314D3354  # "T3M1" little-endian
TIC3_BIN_VERSION = 1
TIC3_BIN_HEADER_SIZE = 64
TIC3_BIN_ALIGN = 8
TIC3_FLAG_SVM_MARGIN = 1 << 0

HEADER_FMT = '<IHHIIIIHHHHHHIIIIIII'
assert struct.calcsize(HEADER_FMT) == TIC3_BIN_HEADER_SIZE


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _align8(n: int) -> int:
    return (n + TIC3_BIN_ALIGN - 1) & ~(TIC3_BIN_ALIGN - 1)


class PayloadBuilder:
    def __init__(self) -> None:
        self.buf = bytearray()

    def _pad(self) -> None:
        rem = len(self.buf) % TIC3_BIN_ALIGN
        if rem:
            self.buf.extend(b'\x00' * (TIC3_BIN_ALIGN - rem))

    def add_array(self, values, dtype: str) -> None:
        arr = np.ascontiguousarray(np.asarray(values, dtype=dtype).ravel())
        if arr.dtype.kind == 'f' and not np.isfinite(arr).all():
            raise ValueError('Arreglo con valores no finitos al exportar binario.')
        self._pad()
        self.buf.extend(arr.tobytes())
        self._pad()

    def build(self) -> bytes:
        self._pad()
        return bytes(self.buf)


def _ml_fft_scratch_bytes() -> int:
    return _align8(400 * 8) + _align8(400 * 16) + _align8(400 * 16)


def _cnn_scratch_bytes() -> int:
    return _align8(3072 * 4) + _align8(8192 * 4) + _align8(2048 * 4)


def _lstm_scratch_bytes() -> int:
    return _align8(1200 * 4)


def _required_scratch_bytes(model_id: int, param1: int) -> int:
    if model_id in (0, 1):
        return _ml_fft_scratch_bytes()
    if model_id == 2:
        return max(_ml_fft_scratch_bytes(), _align8(param1 * 8))
    if model_id == 3:
        return _cnn_scratch_bytes()
    if model_id == 4:
        return _lstm_scratch_bytes()
    if model_id == 5:
        return max(_cnn_scratch_bytes(), _lstm_scratch_bytes())
    raise ValueError(f'model_id inválido: {model_id}')


def _add_ml_prep(pb: PayloadBuilder, pipe) -> int:
    var = pipe.named_steps['variance']
    scaler = pipe.named_steps['scaler']
    indices = np.flatnonzero(var.get_support()).astype('<i4')
    pb.add_array(indices, '<i4')
    pb.add_array(scaler.mean_, '<f8')
    pb.add_array(scaler.scale_, '<f8')
    return int(len(indices))


def _add_cnn_branch(pb: PayloadBuilder, state: dict, gaf_prep: dict, *, prefix: str, with_output: bool) -> None:
    pb.add_array(np.asarray(gaf_prep['minimum_g'], dtype='<f4'), '<f4')
    pb.add_array(np.asarray(gaf_prep['maximum_g'], dtype='<f4'), '<f4')
    keys = [prefix + suffix for suffix in ('0.weight', '0.bias', '3.weight', '3.bias', '7.weight', '7.bias')]
    if with_output:
        keys += ['layers.9.weight', 'layers.9.bias']
    for key in keys:
        pb.add_array(state[key].numpy(), '<f4')


def _add_lstm_branch(pb: PayloadBuilder, state: dict, seq_prep: dict, *, with_output: bool) -> int:
    hidden = int(state['rnn.weight_hh_l0'].shape[1])
    if hidden not in (16, 32):
        raise ValueError(f'Ancho oculto inesperado: {hidden}')
    pb.add_array(np.asarray(seq_prep['mean_g'], dtype='<f8'), '<f8')
    pb.add_array(np.asarray(seq_prep['scale_g'], dtype='<f8'), '<f8')
    keys = ['rnn.weight_ih_l0', 'rnn.weight_hh_l0', 'rnn.bias_ih_l0', 'rnn.bias_hh_l0']
    if with_output:
        keys += ['dense.weight', 'dense.bias', 'output.weight', 'output.bias']
    else:
        keys += ['sequence_dense.weight', 'sequence_dense.bias']
    for key in keys:
        pb.add_array(state[key].numpy(), '<f4')
    return hidden


def export_binaries(
    *,
    package_dir: Path | None = None,
    output_dir: Path | None = None,
    verify_hashes: bool = True,
) -> dict:
    pkg, manifest = load_manifest(package_dir)
    out_dir = (
        output_dir.resolve()
        if output_dir is not None
        else (Path(__file__).resolve().parent / 'modelos_bin')
    )
    if out_dir.is_relative_to(pkg):
        raise ValueError('Los binarios B2 deben escribirse fuera del paquete protegido de Parte A.')
    out_dir.mkdir(parents=True, exist_ok=True)

    entries_by_name = {entry['algorithm']: entry for entry in manifest['models']}
    exported = []

    for model_id, name in enumerate(MODEL_NAMES):
        entry = entries_by_name[name]
        model_dir = pkg / 'nuevos' / name
        if verify_hashes:
            for meta in entry['files'].values():
                file_path = (PROJECT_ROOT / meta['path']).resolve()
                if _sha256_file(file_path) != meta['sha256']:
                    raise ValueError(f'SHA-256 inválido en paquete Parte A: {file_path}')

        pre = json.loads((model_dir / 'preprocesamiento.json').read_text(encoding='utf-8'))
        pb = PayloadBuilder()
        flags = TIC3_FLAG_SVM_MARGIN if name == 'svm' else 0
        param0 = param1 = param2 = param3 = 0

        if model_id < 3:
            pipe = joblib.load(model_dir / 'modelo.joblib')
            est = pipe.named_steps['model']
            if not np.array_equal(est.classes_, np.arange(5)):
                raise ValueError(f'Orden de clases inesperado en {name}')
            d = _add_ml_prep(pb, pipe)
            param0 = d

            if name == 'naive_bayes':
                pb.add_array(est.theta_, '<f8')
                pb.add_array(est.var_, '<f8')
                pb.add_array(est.class_prior_, '<f8')
            elif name == 'random_forest':
                roots = []
                left = []
                right = []
                feature = []
                threshold = []
                leaf_values = []
                offset = 0
                for tree_est in est.estimators_:
                    t = tree_est.tree_
                    if t.value.shape[1:] != (1, 5):
                        raise ValueError('Forma de hojas RF inesperada.')
                    roots.append(offset)
                    for n_idx in range(t.node_count):
                        cl = int(t.children_left[n_idx])
                        cr = int(t.children_right[n_idx])
                        if cl >= 0:
                            left.append(cl + offset)
                            right.append(cr + offset)
                            feature.append(int(t.feature[n_idx]))
                            threshold.append(float(t.threshold[n_idx]))
                        else:
                            leaf_idx = len(leaf_values) // 5
                            left.append(-(leaf_idx + 1))
                            right.append(-1)
                            feature.append(-2)
                            threshold.append(0.0)
                            leaf_values.extend(float(v) for v in t.value[n_idx, 0, :])
                    offset += t.node_count
                param1 = len(roots)
                param2 = offset
                param3 = len(leaf_values) // 5
                pb.add_array(roots, '<i4')
                pb.add_array(left, '<i4')
                pb.add_array(right, '<i4')
                pb.add_array(feature, '<i4')
                pb.add_array(threshold, '<f8')
                pb.add_array(leaf_values, '<f8')
            elif name == 'svm':
                if est.kernel != 'rbf' or est.break_ties:
                    raise ValueError('Contrato SVM inesperado.')
                param1 = int(len(est.support_vectors_))
                pb.add_array(est.n_support_, '<i4')
                pb.add_array([float(est._gamma)], '<f8')
                pb.add_array(est.intercept_, '<f8')
                pb.add_array(est.support_vectors_, '<f8')
                pb.add_array(est.dual_coef_, '<f8')
        else:
            ckpt = torch.load(model_dir / 'modelo.pt', map_location='cpu', weights_only=True)
            state = ckpt['model_state']
            if name == 'cnn_gaf':
                _add_cnn_branch(pb, state, pre, prefix='layers.', with_output=True)
            elif name == 'lstm':
                param0 = _add_lstm_branch(pb, state, pre, with_output=True)
            elif name == 'cnn_lstm':
                _add_cnn_branch(pb, state, pre['gaf'], prefix='cnn.', with_output=False)
                param0 = _add_lstm_branch(pb, state, pre['sequence'], with_output=False)
                for key in ('fusion.0.weight', 'fusion.0.bias', 'fusion.2.weight', 'fusion.2.bias'):
                    pb.add_array(state[key].numpy(), '<f4')

        payload = pb.build()
        payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
        scratch_bytes = _required_scratch_bytes(model_id, param1)
        total_size = TIC3_BIN_HEADER_SIZE + len(payload)

        header = struct.pack(
            HEADER_FMT,
            TIC3_BIN_MAGIC,
            TIC3_BIN_VERSION,
            model_id,
            TIC3_BIN_HEADER_SIZE,
            len(payload),
            total_size,
            payload_crc,
            FS_HZ,
            RANGE_G,
            WINDOW_SAMPLES,
            3,
            len(CLASS_NAMES),
            flags,
            param0,
            param1,
            param2,
            param3,
            scratch_bytes,
            0,
            0,
        )
        blob = header + payload
        bin_path = out_dir / f'{name}.bin'
        bin_path.write_bytes(blob)

        exported.append({
            'model_id': model_id,
            'model': name,
            'display_name': MODEL_DISPLAY_NAMES[name],
            'filename': bin_path.name,
            'path': str(bin_path.relative_to(PROJECT_ROOT)),
            'flash_bytes': total_size,
            'flash_kb': round(total_size / 1024.0, 2),
            'payload_bytes': len(payload),
            'payload_crc32': f'0x{payload_crc:08x}',
            'sha256': _sha256_bytes(blob),
            'scratch_ram_bytes': scratch_bytes,
            'scratch_ram_kb': round(scratch_bytes / 1024.0, 2),
            'confidence_type': 'margen_ovr' if name == 'svm' else 'probabilidad',
            'params': {'param0': param0, 'param1': param1, 'param2': param2, 'param3': param3},
        })

    manifest_out = {
        'format': 'TIC3M1',
        'version': TIC3_BIN_VERSION,
        'source_package': str(pkg.relative_to(PROJECT_ROOT)),
        'retrained': False,
        'fs_hz': FS_HZ,
        'range_g': RANGE_G,
        'window_samples': WINDOW_SAMPLES,
        'class_order': list(CLASS_NAMES),
        'max_flash_bytes': max(item['flash_bytes'] for item in exported),
        'max_scratch_ram_bytes': max(item['scratch_ram_bytes'] for item in exported),
        'models': exported,
    }
    manifest_path = out_dir / 'manifiesto_binarios_b2.json'
    manifest_path.write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    info = export_binaries(package_dir=args.package, output_dir=args.output_dir)
    print(f"Exportados 6 binarios TIC3M1 desde {info['source_package']}:")
    for item in info['models']:
        print(
            f"  [{item['model_id']}] {item['model']:14s} -> {item['filename']:18s} | "
            f"Flash: {item['flash_kb']:7.2f} KB ({item['flash_bytes']:7d} B) | "
            f"Scratch RAM: {item['scratch_ram_kb']:6.2f} KB | CRC32: {item['payload_crc32']}"
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
