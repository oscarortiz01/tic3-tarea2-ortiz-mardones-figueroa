"""Pruebas unitarias para la carga e inferencia B1 (RF8) en PC."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inferencia.modelos_b1 import (  # noqa: E402
    CLASS_NAMES,
    MODEL_NAMES,
    ModelRegistry,
    discover_selected_package,
    ms2_to_g,
    validate_window,
)


class TestInferenciaB1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.package_dir = discover_selected_package()
        cls.registry = ModelRegistry(package_dir=cls.package_dir, verify_hashes=True, preload=True)
        dataset_path = PROJECT_ROOT / 'entrenamiento/dataset_preparado/parte_a_20261118/ventanas_acelerometro.npz'
        with np.load(dataset_path, allow_pickle=False) as stored:
            cls.windows = stored['X'].copy()
        # Subconjunto representativo distribuido en todo el dataset para pruebas rápidas
        cls.sample_indices = np.linspace(0, len(cls.windows) - 1, 25, dtype=int)

    def test_discovers_all_six_models(self) -> None:
        self.assertEqual(self.registry.available_models, MODEL_NAMES)
        for name in MODEL_NAMES:
            loaded = self.registry.get(name)
            self.assertEqual(loaded.name, name)

    def test_reproduces_reference_classes_single_window(self) -> None:
        for name in MODEL_NAMES:
            ref_path = self.package_dir / 'nuevos' / name / 'referencia_python.npz'
            with np.load(ref_path, allow_pickle=False) as ref:
                ref_preds = ref['predictions']
                ref_scores = ref['scores']

            loaded = self.registry.get(name)
            tol = 1e-12 if loaded.family == 'ml' else 5e-5
            for idx in self.sample_indices:
                res = loaded.predict_window(self.windows[idx], check_saturation=True)
                self.assertEqual(res.class_id, int(ref_preds[idx]), f'{name} ventana {idx}')
                self.assertEqual(res.label, CLASS_NAMES[res.class_id])
                self.assertEqual(res.scores.shape, (5,))
                self.assertGreaterEqual(res.inference_time_ms, 0.0)
                max_diff = float(np.abs(res.scores - ref_scores[idx]).max())
                self.assertLessEqual(max_diff, tol, f'{name} ventana {idx} diff={max_diff}')

    def test_rejects_invalid_and_saturated_windows(self) -> None:
        with self.assertRaises(ValueError):
            validate_window(np.zeros((399, 3), dtype=np.float32))
        bad_nan = np.zeros((400, 3), dtype=np.float32)
        bad_nan[10, 1] = np.nan
        with self.assertRaises(ValueError):
            validate_window(bad_nan)
        saturated = np.zeros((400, 3), dtype=np.float32)
        saturated[5, 2] = 7.84
        with self.assertRaises(ValueError):
            validate_window(saturated, check_saturation=True)
        # Si el llamante explícitamente desactiva el corte de saturación, valida la forma
        ok = validate_window(saturated, check_saturation=False)
        self.assertEqual(ok.shape, (1, 400, 3))

    def test_ms2_to_g_conversion(self) -> None:
        converted = ms2_to_g(np.array([[0.0, 0.0, 9.80665]]))
        self.assertTrue(np.allclose(converted, np.array([[0.0, 0.0, 1.0]])))


if __name__ == '__main__':
    unittest.main()
