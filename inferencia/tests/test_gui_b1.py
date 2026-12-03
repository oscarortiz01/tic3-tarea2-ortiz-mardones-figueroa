"""Pruebas en PC del flujo deslizante B1 (400/200, cortes) y su integración en la GUI."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'inferencia/raspberry_pi') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'inferencia/raspberry_pi'))

from inferencia.flujo_b1 import (  # noqa: E402
    B1InferenceEngine,
    ContinuousWindowBuffer,
    format_confidence,
    load_capture_csv,
    replay_capture_csv,
)
from inferencia.modelos_b1 import MODEL_DISPLAY_NAMES, MODEL_NAMES  # noqa: E402
from PyQt5 import QtWidgets  # noqa: E402
from gui_captura import CaptureDashboard, build_app  # noqa: E402


def _make_continuous_samples(count: int, *, start_id: int = 0, start_us: int = 0, dt_us: int = 5000):
    return [
        (start_id + i, start_us + i * dt_us, 0.02 * np.sin(i * 0.1), -0.98, 0.05)
        for i in range(count)
    ]


class TestContinuousWindowBuffer(unittest.TestCase):
    def test_emits_at_400_then_every_200_samples(self) -> None:
        buf = ContinuousWindowBuffer()
        emitted_at = []
        for idx, sample in enumerate(_make_continuous_samples(850)):
            win = buf.push(*sample)
            if win is not None:
                self.assertEqual(win.shape, (400, 3))
                self.assertEqual(win.dtype, np.float32)
                emitted_at.append(idx)
        self.assertEqual(emitted_at, [399, 599, 799])
        self.assertEqual(buf.reset_count, 0)

    def test_signal_cut_gap_reaccumulates_full_400_window(self) -> None:
        buf = ContinuousWindowBuffer()
        emitted_ids = []
        # 450 muestras continuas -> emite en sample_id 399
        for sample in _make_continuous_samples(450, start_id=0, start_us=0):
            if buf.push(*sample) is not None:
                emitted_ids.append(sample[0])
        self.assertEqual(emitted_ids, [399])

        # Corte de señal: faltan 10 muestras (salto de 449 -> 460)
        for sample in _make_continuous_samples(410, start_id=460, start_us=460 * 5000):
            if buf.push(*sample) is not None:
                emitted_ids.append(sample[0])

        # Debe volver a acumular 400 muestras continuas desde 460 -> emite en 460+399 = 859
        self.assertEqual(emitted_ids, [399, 859])
        self.assertEqual(buf.reset_count, 1)
        self.assertEqual(buf.last_reset_reason, 'salto_sample_id')

    def test_timing_pause_and_saturation_reset_window(self) -> None:
        buf = ContinuousWindowBuffer()
        for sample in _make_continuous_samples(350, start_id=0, start_us=0):
            buf.push(*sample)
        # Pausa de 20 ms (> 7,5 ms) con sample_id consecutivo
        buf.push(350, 349 * 5000 + 20_000, 0.0, -1.0, 0.0)
        self.assertEqual(buf.reset_count, 1)
        self.assertEqual(buf.last_reset_reason, 'pausa_temporal')
        self.assertEqual(buf.status().buffered_samples, 1)

        # Saturación >= 7,84 g
        buf.push(351, 349 * 5000 + 25_000, 7.85, 0.0, 0.0)
        self.assertEqual(buf.reset_count, 2)
        self.assertEqual(buf.last_reset_reason, 'saturacion')
        self.assertEqual(buf.status().buffered_samples, 0)

    def test_silence_timeout_resets_buffer(self) -> None:
        buf = ContinuousWindowBuffer()
        for sample in _make_continuous_samples(100):
            buf.push(*sample, rx_monotonic=10.0)
        self.assertFalse(buf.check_silence_timeout(11.5, max_silence_s=2.0))
        self.assertTrue(buf.check_silence_timeout(12.5, max_silence_s=2.0))
        self.assertEqual(buf.status().buffered_samples, 0)
        self.assertEqual(buf.last_reset_reason, 'corte_senal')


class TestGuiB1Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or build_app()
        cls.caminar_csv = PROJECT_ROOT / 'sensores/dataset/20261117_132825_23da59de56/data.csv'
        cls.quieto_csv = PROJECT_ROOT / 'sensores/dataset/20261117_134214_5200e4bc71/data.csv'

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.win = CaptureDashboard(0, Path(self.tmp.name) / 'sensores')

    def tearDown(self) -> None:
        self.win.phase = 'idle'
        self.win.inferring = False
        self.win.close()
        self.tmp.cleanup()

    def test_all_six_models_switch_and_svm_labeled_as_margin(self) -> None:
        self.assertIsNotNone(self.win.inference_engine)
        rows = load_capture_csv(self.caminar_csv)[:700]
        samples = [(r['sample_id'], r['t_us'], r['ax'], r['ay'], r['az']) for r in rows]
        results = self.win.feed_inference_samples(samples, source_name='test_caminar')
        self.assertGreaterEqual(len(results), 2)

        # Verificar que las 3 curvas ax, ay, az tienen datos graficados
        for curve in self.win.curves_acc:
            x_data, y_data = curve.getData()
            self.assertIsNotNone(x_data)
            self.assertGreaterEqual(len(y_data), 400)

        # Seleccionar uno a uno los seis modelos sobre la misma ventana continua
        for model_name in MODEL_NAMES:
            self.win.select_inference_model(model_name)
            self.assertEqual(self.win.inference_engine.active_model_name, model_name)
            self.assertEqual(self.win.kpi_model.value.text(), MODEL_DISPLAY_NAMES[model_name])
            self.assertIn(
                self.win.kpi_activity.value.text(),
                {'Caminar', 'Trotar', 'Correr', 'Saltar', 'Quieto'},
            )
            if model_name == 'svm':
                self.assertIn('MARGEN', self.win.kpi_confidence.label.text().upper())
                self.assertNotIn('%', self.win.kpi_confidence.value.text())
            else:
                self.assertEqual(self.win.kpi_confidence.label.text().upper(), 'CONFIANZA')
                self.assertIn('%', self.win.kpi_confidence.value.text())

    def test_replay_saved_capture_with_signal_cut_reaccumulates(self) -> None:
        summary_full = self.win.replay_capture_csv(self.quieto_csv)
        summary_cut = self.win.replay_capture_csv(
            self.quieto_csv,
            simulate_cut_at=500,
            cut_drop_samples=30,
        )
        self.assertGreater(summary_full['windows_predicted'], 5)
        self.assertGreater(summary_cut['windows_predicted'], 5)
        self.assertGreater(summary_cut['reset_count'], summary_full['reset_count'])
        self.assertEqual(summary_cut['kpi_activity_text'], 'Quieto')

    def test_disconnect_event_resets_window_and_shows_reaccumulating(self) -> None:
        rows = load_capture_csv(self.quieto_csv)[:450]
        samples = [(r['sample_id'], r['t_us'], r['ax'], r['ay'], r['az']) for r in rows]
        self.win.feed_inference_samples(samples, source_name='live_sim')
        self.assertEqual(self.win.kpi_activity.value.text(), 'Quieto')

        self.win.server.events.put(dict(kind='disconnected', reason='connection_lost'))
        self.win._poll()
        self.assertEqual(self.win.kpi_activity.value.text(), 'Reacumulando…')
        self.assertEqual(self.win.kpi_window.value.text(), '0/400')
        self.assertEqual(self.win.kpi_confidence.value.text(), '—')


if __name__ == '__main__':
    unittest.main()
