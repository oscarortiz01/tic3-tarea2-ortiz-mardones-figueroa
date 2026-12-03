"""Pruebas unitarias para el formato binario TIC3M1 y el runtime C de modelo único (B2)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inferencia.b2_esp32.exportar_binarios_b2 import TIC3_BIN_HEADER_SIZE, TIC3_BIN_MAGIC  # noqa: E402
from inferencia.b2_esp32.verificar_b2_pc import verify_b2_binaries  # noqa: E402
from inferencia.modelos_b1 import MODEL_NAMES  # noqa: E402


class TestB2BinariosRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bin_dir = PROJECT_ROOT / 'inferencia/b2_esp32/modelos_bin'
        cls.manifest = json.loads((cls.bin_dir / 'manifiesto_binarios_b2.json').read_text(encoding='utf-8'))

    def test_six_individual_binaries_exist_with_valid_header(self) -> None:
        self.assertEqual([m['model'] for m in self.manifest['models']], list(MODEL_NAMES))
        self.assertFalse(self.manifest['retrained'])
        for item in self.manifest['models']:
            path = self.bin_dir / item['filename']
            self.assertTrue(path.is_file())
            raw = path.read_bytes()
            self.assertEqual(len(raw), item['flash_bytes'])
            self.assertGreaterEqual(len(raw), TIC3_BIN_HEADER_SIZE)
            self.assertEqual(int.from_bytes(raw[:4], 'little'), TIC3_BIN_MAGIC)

    def test_single_model_c_runtime_reproduces_all_2453_windows(self) -> None:
        report = verify_b2_binaries(save_json=None)
        self.assertTrue(report['all_passed'])
        self.assertEqual(report['total_matches'], report['total_comparisons'])
        self.assertTrue(report['robustness']['corrupted_crc_rejected'])
        self.assertTrue(report['robustness']['truncated_bin_rejected'])
        for item in report['models']:
            self.assertEqual(item['class_mismatches'], 0, item['model'])
            self.assertTrue(item['saturation_rejected'], item['model'])
            self.assertTrue(item['small_scratch_rejected'], item['model'])


if __name__ == '__main__':
    unittest.main()
