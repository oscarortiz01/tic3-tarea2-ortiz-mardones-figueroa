"""Pruebas en PC de B2 (RF9–RF11) en network.py y gui_captura.py con simulador TCP de ESP32."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'inferencia/raspberry_pi') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'inferencia/raspberry_pi'))

from PyQt5 import QtWidgets  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from gui_captura import CaptureDashboard, build_app  # noqa: E402
from inferencia.modelos_b1 import MODEL_DISPLAY_NAMES, MODEL_NAMES  # noqa: E402


class FakeEsp32B2Client:
    """Simulador de socket TCP del firmware ESP32-S3 con protocolo RF9/RF10 real."""

    def __init__(self, port: int, *, reject_crc_once: bool = False) -> None:
        self.port = port
        self.reject_crc_once = reject_crc_once
        self.sock: socket.socket | None = None
        self.running = False
        self.thread: threading.Thread | None = None
        self.active_model: str = 'none'
        self.active_model_id: int = -1
        self.active_blob: bytes = b''
        self.active_crc32: int = 0
        self.received_models: list[str] = []
        self.infer_sid: str | None = None
        self.raw_blocks_sent = 0

    def start(self) -> None:
        self.sock = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        self.sock.settimeout(0.2)
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        if self.thread:
            self.thread.join(timeout=3)

    def _send(self, obj: dict) -> None:
        assert self.sock is not None
        self.sock.sendall((json.dumps(obj, separators=(',', ':')) + '\n').encode('utf-8'))

    def _recv_exact(self, n: int, initial: bytes) -> tuple[bytes, bytes]:
        assert self.sock is not None
        buf = bytearray(initial)
        while len(buf) < n and self.running:
            try:
                chunk = self.sock.recv(min(16384, n - len(buf)))
            except socket.timeout:
                continue
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf[:n]), bytes(buf[n:])

    def _run(self) -> None:
        assert self.sock is not None
        self._send({
            'status': 'ready',
            'version': 2,
            'device': 'esp32_bmi270',
            'source': 'sensor_real',
            'supported_rates': [50, 200],
            'acquisition_revision': 3,
            'timing_diagnostics_version': 1,
            'sensor_ok': True,
            'b2_supported': True,
            'model_slot_bytes': 1048576,
            'active_model': 'none',
            'active_model_id': -1,
            'active_model_bytes': 0,
            'active_model_crc32': '0x00000000',
            'free_heap_bytes': 210000,
        })

        rx = b''
        while self.running:
            try:
                data = self.sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            rx += data
            while b'\n' in rx:
                line, rx = rx.split(b'\n', 1)
                msg = json.loads(line.decode('utf-8'))
                cmd = msg.get('cmd')
                if cmd == 'load_model':
                    model = msg['model']
                    size = int(msg['size'])
                    expected_crc = int(msg['crc32'])
                    self._send({'status': 'load_ready', 'model': model, 'size': size})
                    blob, rx = self._recv_exact(size, rx)
                    if self.reject_crc_once:
                        self.reject_crc_once = False
                        self._send({'status': 'error', 'reason': 'model_crc_mismatch'})
                        continue
                    magic, version, model_id, hdr_size, payload_size, total_size, hdr_crc = struct.unpack_from(
                        '<IHHIIII', blob, 0
                    )
                    calc_crc = zlib.crc32(blob[64:]) & 0xFFFFFFFF
                    if (
                        len(blob) != size
                        or magic != 0x314D3354
                        or version != 1
                        or hdr_size != 64
                        or total_size != size
                        or calc_crc != hdr_crc
                        or calc_crc != expected_crc
                    ):
                        self._send({'status': 'error', 'reason': 'model_crc_mismatch'})
                        continue
                    self.active_model = model
                    self.active_model_id = model_id
                    self.active_blob = blob
                    self.active_crc32 = calc_crc
                    self.received_models.append(model)
                    self._send({
                        'status': 'model_loaded',
                        'loaded': True,
                        'model': model,
                        'model_id': model_id,
                        'flash_bytes': size,
                        'crc32': f'0x{calc_crc:08x}',
                        'descriptor_ram_bytes': 272,
                        'scratch_ram_bytes': 53248 if model in ('cnn_gaf', 'cnn_lstm') else 16000,
                        'input_window_bytes': 4800,
                        'total_runtime_ram_bytes': 58320 if model in ('cnn_gaf', 'cnn_lstm') else 21072,
                        'free_heap_bytes': 198000,
                        'min_free_heap_bytes': 142000,
                        'load_ms': 42,
                    })
                elif cmd == 'start_infer':
                    self.infer_sid = msg['sid']
                    is_svm = self.active_model == 'svm'
                    self._send({
                        'status': 'infer_started',
                        'sid': self.infer_sid,
                        'model': self.active_model,
                        'model_id': self.active_model_id,
                        'odr': 200,
                        'range': 8,
                        'flash_bytes': len(self.active_blob),
                        'scratch_ram_bytes': 16000,
                        'free_heap_bytes': 170000,
                        'min_free_heap_bytes': 140000,
                    })
                    # Envía vista visual diezmada (ax, ay, az en g) + resultados de inferencia local
                    self._send({
                        'status': 'infer_plot',
                        'sid': self.infer_sid,
                        'samples': [
                            [0, 0.05, -0.98, 0.02],
                            [40000, 0.10, -0.95, 0.04],
                            [80000, 0.02, -1.01, -0.01],
                            [120000, -0.05, -0.97, 0.03],
                            [160000, 0.01, -0.99, 0.00],
                        ],
                    })
                    self._send({
                        'status': 'infer_result',
                        'sid': self.infer_sid,
                        'model': self.active_model,
                        'model_id': self.active_model_id,
                        'class_id': 0,
                        'label': 'caminar',
                        'confidence': 4.261 if is_svm else 0.962,
                        'confidence_type': 'margen_ovr' if is_svm else 'probabilidad',
                        'margin': 1.045 if is_svm else 0.924,
                        'inference_ms': 14.5,
                        'window_in_run': 1,
                        'resets': 0,
                        'window_span_us': 1995000,
                        'free_heap_bytes': 168000,
                        'min_free_heap_bytes': 140000,
                        'stack_hwm_bytes': 4200,
                    })
                    time.sleep(0.08)
                    self._send({
                        'status': 'infer_reset',
                        'sid': self.infer_sid,
                        'model': self.active_model,
                        'reason': 'pausa_temporal',
                        'resets': 1,
                    })
                    time.sleep(0.08)
                    self._send({
                        'status': 'infer_result',
                        'sid': self.infer_sid,
                        'model': self.active_model,
                        'model_id': self.active_model_id,
                        'class_id': 3,
                        'label': 'saltar',
                        'confidence': 4.280 if is_svm else 0.991,
                        'confidence_type': 'margen_ovr' if is_svm else 'probabilidad',
                        'margin': 1.120 if is_svm else 0.982,
                        'inference_ms': 14.2,
                        'window_in_run': 1,
                        'resets': 1,
                        'window_span_us': 1995000,
                        'free_heap_bytes': 168000,
                        'min_free_heap_bytes': 140000,
                        'stack_hwm_bytes': 4200,
                    })
                elif cmd in ('stop_infer', 'stop'):
                    self._send({
                        'status': 'infer_stopped',
                        'sid': self.infer_sid or '',
                        'model': self.active_model,
                        'predictions': 2,
                        'resets': 1,
                        'omitted_samples': 0,
                        'queue_dropped': 0,
                        'free_heap_bytes': 198000,
                    })
                    self.infer_sid = None


class TestGuiB2Esp32Mode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or build_app()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.win = CaptureDashboard(0, Path(self.tmp.name) / 'sensores', enable_inference=False)
        self.sim: FakeEsp32B2Client | None = None

    def tearDown(self) -> None:
        if self.sim:
            self.sim.stop()
        self.win.phase = 'idle'
        self.win.inferring = False
        self.win.esp_inferring = False
        self.win.close()
        self.tmp.cleanup()

    def wait_for(self, condition, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not condition():
            QTest.qWait(20)
        self.assertTrue(condition(), 'Tiempo agotado esperando condición en la GUI B2.')

    def test_load_all_six_binaries_and_run_esp32_inference_with_svm_margin_and_jsonl(self) -> None:
        self.sim = FakeEsp32B2Client(self.win.port)
        self.sim.start()
        self.wait_for(lambda: self.win.server.ready)

        # Cambiar lugar de inferencia a ESP32 local (RF11)
        self.win.select_inference_target('esp32')
        self.assertTrue(self.win._is_esp_mode())
        self.assertIn('ESP32', self.win.kpi_model.value.text())
        # Verificar RF9: en modo ESP32 no hay señal cruda graficada
        for curve in self.win.curves_acc:
            x_d, y_d = curve.getData()
            self.assertTrue(x_d is None or len(x_d) == 0)

        # Cargar uno por uno los 6 binarios reales por TCP con verificación de CRC32 (RF10)
        for model_name in MODEL_NAMES:
            self.win.select_inference_model(model_name)
            self.win._on_load_esp_model()
            self.wait_for(
                lambda m=model_name: (not self.win.esp_uploading)
                and self.win._esp_active_model is not None
                and self.win._esp_active_model.get('model') == m
            )
            self.assertEqual(self.win.kpi_model.value.text(), f'ESP32 · {MODEL_DISPLAY_NAMES[model_name]}')
            self.assertIn(MODEL_DISPLAY_NAMES[model_name], self.win.lbl_esp_active_model.text())

        self.assertEqual(self.sim.received_models, list(MODEL_NAMES))

        # Probar inferencia local con SVM (debe etiquetar MARGEN, nunca %)
        self.win.select_inference_model('svm')
        self.win._on_load_esp_model()
        self.wait_for(lambda: not self.win.esp_uploading and self.win._esp_active_model.get('model') == 'svm')

        self.win._on_infer_start()
        self.wait_for(lambda: self.win._esp_predictions_count >= 2)
        self.assertEqual(self.win.kpi_activity.value.text(), 'Saltar')
        self.assertIn('MARGEN', self.win.kpi_confidence.label.text().upper())
        self.assertNotIn('%', self.win.kpi_confidence.value.text())
        self.assertIn('ms', self.win.kpi_window.value.text())
        self.assertEqual(self.sim.raw_blocks_sent, 0)
        for curve in self.win.curves_acc:
            x_esp, y_esp = curve.getData()
            self.assertIsNotNone(x_esp)
            self.assertGreaterEqual(len(y_esp), 5)

        self.win._on_infer_stop()
        self.wait_for(lambda: not self.win.esp_inferring)

        # Comprobar registro automático JSONL de cargas y predicciones
        log_path = self.win._b2_log_path
        self.assertTrue(log_path.is_file())
        events = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        kinds = [e['event'] for e in events]
        self.assertIn('model_load_started', kinds)
        self.assertIn('model_loaded', kinds)
        self.assertIn('esp_infer_started', kinds)
        self.assertIn('esp_infer_result', kinds)
        self.assertIn('esp_infer_reset', kinds)
        self.assertIn('esp_infer_stopped', kinds)

    def test_corrupted_crc_rejection_recovers_gui_state(self) -> None:
        self.sim = FakeEsp32B2Client(self.win.port, reject_crc_once=True)
        self.sim.start()
        self.wait_for(lambda: self.win.server.ready)

        self.win.select_inference_target('esp32')
        self.win.select_inference_model('naive_bayes')
        self.win._on_load_esp_model()
        self.wait_for(lambda: not self.win.esp_uploading)
        self.assertIsNone(self.win._esp_active_model)
        self.assertIn('crc', self.win.toast.text().lower())


if __name__ == '__main__':
    unittest.main()
