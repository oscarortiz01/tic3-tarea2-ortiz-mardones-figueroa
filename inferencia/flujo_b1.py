"""Flujo deslizante continuo (400 muestras / avance 200 a 200 Hz) para inferencia B1."""
from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import gc
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .modelos_b1 import (
    CLASS_NAMES,
    FS_HZ,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    SATURATION_LIMIT_G,
    WINDOW_SAMPLES,
    InferenceResult,
    LoadedModel,
    discover_selected_package,
    load_model,
)

STEP_SAMPLES = 200
NOMINAL_PERIOD_US = int(round(1_000_000 / FS_HZ))  # 5000 us a 200 Hz
MIN_DT_US = int(round(0.5 * NOMINAL_PERIOD_US))    # 2500 us (2.5 ms)
MAX_DT_US = int(round(1.5 * NOMINAL_PERIOD_US))    # 7500 us (7.5 ms)
DEFAULT_SILENCE_TIMEOUT_S = 2.0

RESET_REASON_LABELS = {
    'salto_sample_id': 'corte de señal (salto de muestra)',
    'pausa_temporal': 'corte de señal (intervalo fuera de 2,5–7,5 ms)',
    'saturacion': f'saturación (>= {SATURATION_LIMIT_G:.2f} g)',
    'valor_no_finito': 'muestra no finita',
    'corte_senal': 'corte de señal (sin muestras recientes)',
    'desconexion': 'desconexión del ESP32',
    'nueva_sesion': 'inicio de nueva transmisión',
    'detenido': 'inferencia detenida',
}


def format_confidence(result: InferenceResult) -> tuple[str, str]:
    """Devuelve `(etiqueta, texto_valor)` distinguiendo confianza y margen SVM."""
    if result.confidence_type == 'margen_ovr':
        return 'Margen (SVM OvR)', f'{result.confidence:.3f} (Δ {result.margin:.3f})'
    return 'Confianza', f'{result.confidence * 100.0:.1f} %'


def describe_reset_reason(reason: str | None) -> str:
    if not reason:
        return ''
    return RESET_REASON_LABELS.get(reason, reason)


@dataclass(frozen=True)
class BufferStatus:
    buffered_samples: int
    window_samples: int
    step_samples: int
    ready: bool
    samples_until_next: int
    windows_emitted: int
    reset_count: int
    last_reset_reason: str | None


class ContinuousWindowBuffer:
    """Acumula muestras `ax, ay, az` en g a 200 Hz y emite ventanas continuas de 400 con avance de 200.

    Ante cualquier corte de señal (salto de `sample_id`, pausa fuera de 2,5–7,5 ms,
    saturación >= 7,84 g, valor no finito o timeout), descarta la ventana en curso y
    vuelve a acumular 400 muestras continuas antes de volver a emitir.
    """

    def __init__(
        self,
        *,
        window_samples: int = WINDOW_SAMPLES,
        step_samples: int = STEP_SAMPLES,
        fs_hz: int = FS_HZ,
        saturation_limit_g: float = SATURATION_LIMIT_G,
    ) -> None:
        if window_samples <= 0 or step_samples <= 0 or step_samples > window_samples:
            raise ValueError('Tamaño de ventana y avance inválidos.')
        self.window_samples = int(window_samples)
        self.step_samples = int(step_samples)
        self.fs_hz = int(fs_hz)
        self.saturation_limit_g = float(saturation_limit_g)
        period_us = 1_000_000.0 / float(self.fs_hz)
        self.min_dt_us = int(round(0.5 * period_us))
        self.max_dt_us = int(round(1.5 * period_us))

        self._samples: deque[tuple[float, float, float]] = deque(maxlen=self.window_samples)
        self._sample_ids: deque[int] = deque(maxlen=self.window_samples)
        self._sample_t_us: deque[int] = deque(maxlen=self.window_samples)
        self._has_emitted_in_run = False
        self._since_emit = 0
        self._run_id = 0
        self._window_in_run = 0
        self._run_start_t_us: int | None = None
        self._run_start_rx_mono: float | None = None
        self.last_window_meta: dict[str, Any] | None = None
        self.last_sample_id: int | None = None
        self.last_t_us: int | None = None
        self.last_rx_monotonic: float | None = None
        self.windows_emitted = 0
        self.reset_count = 0
        self.last_reset_reason: str | None = None

    def reset(self, reason: str | None = None, *, count_reset: bool = True) -> None:
        had_data = len(self._samples) > 0 or self.last_sample_id is not None
        self._samples.clear()
        self._sample_ids.clear()
        self._sample_t_us.clear()
        self._has_emitted_in_run = False
        self._since_emit = 0
        self._window_in_run = 0
        self._run_start_t_us = None
        self._run_start_rx_mono = None
        self.last_sample_id = None
        self.last_t_us = None
        self.last_rx_monotonic = None
        if reason is not None:
            self.last_reset_reason = reason
        if count_reset and had_data:
            self.reset_count += 1

    def check_silence_timeout(
        self,
        now_monotonic: float,
        *,
        max_silence_s: float = DEFAULT_SILENCE_TIMEOUT_S,
    ) -> bool:
        """Reinicia el búfer si no llegan muestras por más de `max_silence_s`."""
        if self.last_rx_monotonic is None or not self._samples:
            return False
        if (now_monotonic - self.last_rx_monotonic) > max_silence_s:
            self.reset('corte_senal', count_reset=True)
            return True
        return False

    def push(
        self,
        sample_id: int,
        t_us: int,
        ax_g: float,
        ay_g: float,
        az_g: float,
        *,
        rx_monotonic: float | None = None,
    ) -> np.ndarray | None:
        """Ingresa una muestra en `g` y devuelve `(400, 3)` float32 cuando toca inferir."""
        sid = int(sample_id)
        tus = int(t_us)
        ax = float(ax_g)
        ay = float(ay_g)
        az = float(az_g)

        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
            self.reset('valor_no_finito', count_reset=True)
            return None

        if max(abs(ax), abs(ay), abs(az)) >= self.saturation_limit_g:
            self.reset('saturacion', count_reset=True)
            return None

        if self.last_sample_id is not None and self.last_t_us is not None:
            if sid == self.last_sample_id:
                return None
            dt_us = tus - self.last_t_us
            if sid != self.last_sample_id + 1:
                self.reset('salto_sample_id', count_reset=True)
            elif dt_us < self.min_dt_us or dt_us > self.max_dt_us:
                self.reset('pausa_temporal', count_reset=True)

        if not self._samples:
            self._run_id += 1
            self._run_start_t_us = tus
            self._run_start_rx_mono = rx_monotonic
        self._samples.append((ax, ay, az))
        self._sample_ids.append(sid)
        self._sample_t_us.append(tus)
        self.last_sample_id = sid
        self.last_t_us = tus
        if rx_monotonic is not None:
            self.last_rx_monotonic = rx_monotonic

        should_emit = False
        if not self._has_emitted_in_run:
            if len(self._samples) >= self.window_samples:
                self._has_emitted_in_run = True
                self._since_emit = 0
                should_emit = True
        else:
            self._since_emit += 1
            if self._since_emit >= self.step_samples:
                self._since_emit = 0
                should_emit = True

        if not should_emit:
            return None

        self.windows_emitted += 1
        self._window_in_run += 1
        first_sid = self._sample_ids[0]
        last_sid = self._sample_ids[-1]
        first_tus = self._sample_t_us[0]
        last_tus = self._sample_t_us[-1]
        self.last_window_meta = {
            'run_id': self._run_id,
            'window_in_run': self._window_in_run,
            'first_sample_id': first_sid,
            'last_sample_id': last_sid,
            'first_t_us': first_tus,
            'last_t_us': last_tus,
            'esp32_window_span_s': (last_tus - first_tus) / 1_000_000.0,
            'esp32_elapsed_from_run_start_s': (
                (last_tus - self._run_start_t_us) / 1_000_000.0
                if self._run_start_t_us is not None
                else None
            ),
            'run_start_rx_mono': self._run_start_rx_mono,
            'window_complete_rx_mono': rx_monotonic,
            'rx_elapsed_from_run_start_s': (
                (rx_monotonic - self._run_start_rx_mono)
                if rx_monotonic is not None and self._run_start_rx_mono is not None
                else None
            ),
        }
        return np.asarray(self._samples, dtype=np.float32)

    def current_window(self) -> np.ndarray | None:
        if len(self._samples) < self.window_samples:
            return None
        return np.asarray(self._samples, dtype=np.float32)

    def status(self) -> BufferStatus:
        buffered = len(self._samples)
        ready = buffered >= self.window_samples
        if not self._has_emitted_in_run:
            remaining = max(0, self.window_samples - buffered)
        else:
            remaining = max(0, self.step_samples - self._since_emit)
        return BufferStatus(
            buffered_samples=buffered,
            window_samples=self.window_samples,
            step_samples=self.step_samples,
            ready=ready,
            samples_until_next=remaining,
            windows_emitted=self.windows_emitted,
            reset_count=self.reset_count,
            last_reset_reason=self.last_reset_reason,
        )


class B1InferenceEngine:
    """Motor B1 en Raspberry Pi/PC: un modelo activo a la vez sobre ventanas continuas 400/200."""

    def __init__(
        self,
        *,
        initial_model: str = 'random_forest',
        package_dir: Path | str | None = None,
        verify_hashes: bool = True,
        single_active_model: bool = True,
    ) -> None:
        self.package_dir = discover_selected_package(package_dir)
        self.verify_hashes = verify_hashes
        self.single_active_model = single_active_model
        self._cache: dict[str, LoadedModel] = {}
        self.active_model: LoadedModel | None = None
        self.buffer = ContinuousWindowBuffer()
        self.last_result: InferenceResult | None = None
        self.predictions_count = 0
        self.select_model(initial_model, recompute_if_ready=False)

    @property
    def available_models(self) -> tuple[str, ...]:
        return MODEL_NAMES

    @property
    def active_model_name(self) -> str:
        assert self.active_model is not None
        return self.active_model.name

    @property
    def active_model_display(self) -> str:
        assert self.active_model is not None
        return MODEL_DISPLAY_NAMES[self.active_model.name]

    def select_model(
        self,
        model_name: str,
        *,
        recompute_if_ready: bool = True,
    ) -> InferenceResult | None:
        """Activa exactamente un modelo a la vez sin reentrenar."""
        if model_name not in MODEL_NAMES:
            raise ValueError(f'Modelo desconocido: {model_name}. Válidos: {MODEL_NAMES}')

        if self.active_model is None or self.active_model.name != model_name:
            if self.single_active_model:
                self._cache.clear()
                self.active_model = None
                gc.collect()
                self.active_model = load_model(
                    model_name,
                    package_dir=self.package_dir,
                    verify_hashes=self.verify_hashes,
                )
            else:
                if model_name not in self._cache:
                    self._cache[model_name] = load_model(
                        model_name,
                        package_dir=self.package_dir,
                        verify_hashes=self.verify_hashes,
                    )
                self.active_model = self._cache[model_name]

        if recompute_if_ready:
            win = self.buffer.current_window()
            if win is not None:
                res = self.active_model.predict_window(win, check_saturation=True)
                self.last_result = res
                self.predictions_count += 1
                return res
        return None

    def reset_signal(self, reason: str = 'corte_senal', *, clear_prediction: bool = True) -> None:
        self.buffer.reset(reason, count_reset=True)
        if clear_prediction:
            self.last_result = None

    def check_silence_timeout(
        self,
        now_monotonic: float,
        *,
        max_silence_s: float = DEFAULT_SILENCE_TIMEOUT_S,
    ) -> bool:
        timed_out = self.buffer.check_silence_timeout(now_monotonic, max_silence_s=max_silence_s)
        if timed_out:
            self.last_result = None
        return timed_out

    def process_sample(
        self,
        sample_id: int,
        t_us: int,
        ax_g: float,
        ay_g: float,
        az_g: float,
        *,
        rx_monotonic: float | None = None,
    ) -> InferenceResult | None:
        """Ingresa una muestra en `g`; si completa ventana o avance de 200, infiere con el modelo activo."""
        assert self.active_model is not None
        prev_resets = self.buffer.reset_count
        window = self.buffer.push(
            sample_id,
            t_us,
            ax_g,
            ay_g,
            az_g,
            rx_monotonic=rx_monotonic,
        )
        if self.buffer.reset_count > prev_resets and window is None:
            self.last_result = None
        if window is None:
            return None
        res = self.active_model.predict_window(window, check_saturation=True)
        self.last_result = res
        self.predictions_count += 1
        return res

    def process_samples(
        self,
        samples: Iterable[tuple[Any, ...]],
        *,
        rx_monotonic: float | None = None,
    ) -> list[InferenceResult]:
        results: list[InferenceResult] = []
        for item in samples:
            if len(item) >= 6:
                sample_id, t_us, ax_g, ay_g, az_g, sample_rx = item[:6]
            else:
                sample_id, t_us, ax_g, ay_g, az_g = item[:5]
                sample_rx = rx_monotonic
            res = self.process_sample(
                sample_id,
                t_us,
                ax_g,
                ay_g,
                az_g,
                rx_monotonic=sample_rx,
            )
            if res is not None:
                results.append(res)
        return results

    def status(self) -> dict[str, Any]:
        buf = self.buffer.status()
        conf_label, conf_text = (
            format_confidence(self.last_result) if self.last_result is not None else ('Confianza', '—')
        )
        return {
            'model_name': self.active_model_name,
            'model_display': self.active_model_display,
            'confidence_label': conf_label,
            'confidence_text': conf_text,
            'last_result': self.last_result,
            'predictions_count': self.predictions_count,
            'buffer': buf,
        }


def load_capture_csv(csv_path: Path | str) -> list[dict[str, Any]]:
    """Lee una captura CSV guardada (`data.csv` o `raw.csv`) en `g` a 200 Hz."""
    path = Path(csv_path)
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row or row.get('sample_id') is None:
                continue
            fs = float(row.get('fs_hz', FS_HZ))
            if int(round(fs)) != FS_HZ:
                raise ValueError(f'La captura {path} está a {fs} Hz; B1 requiere {FS_HZ} Hz.')
            rows.append(
                {
                    'sample_id': int(row['sample_id']),
                    't_us': int(row['t_us']),
                    'ax': float(row['ax']),
                    'ay': float(row['ay']),
                    'az': float(row['az']),
                    'label': row.get('label', ''),
                    'sujeto': row.get('sujeto', ''),
                }
            )
    rows.sort(key=lambda item: item['sample_id'])
    return rows


def replay_capture_csv(
    csv_path: Path | str,
    model_name: str,
    *,
    package_dir: Path | str | None = None,
    verify_hashes: bool = True,
    simulate_cut_at: int | None = None,
    cut_drop_samples: int = 25,
) -> dict[str, Any]:
    """Reproduce una captura guardada por el flujo deslizante B1 (con corte opcional)."""
    rows = load_capture_csv(csv_path)
    engine = B1InferenceEngine(
        initial_model=model_name,
        package_dir=package_dir,
        verify_hashes=verify_hashes,
    )
    results: list[InferenceResult] = []
    processed_rows = 0
    for idx, row in enumerate(rows):
        if simulate_cut_at is not None and simulate_cut_at <= idx < simulate_cut_at + cut_drop_samples:
            continue
        processed_rows += 1
        res = engine.process_sample(
            row['sample_id'],
            row['t_us'],
            row['ax'],
            row['ay'],
            row['az'],
        )
        if res is not None:
            results.append(res)

    labels_present = sorted({r['label'] for r in rows if r['label']})
    expected_label = labels_present[0] if len(labels_present) == 1 else ''
    matches_csv_label = (
        sum(1 for res in results if res.label == expected_label) if expected_label else None
    )
    return {
        'csv_path': str(Path(csv_path).resolve()),
        'model': model_name,
        'display_name': MODEL_DISPLAY_NAMES[model_name],
        'confidence_type': 'margen_ovr' if model_name == 'svm' else 'probabilidad',
        'rows_total': len(rows),
        'rows_processed': processed_rows,
        'expected_label': expected_label,
        'windows_predicted': len(results),
        'matches_csv_label': matches_csv_label,
        'reset_count': engine.buffer.reset_count,
        'last_reset_reason': engine.buffer.last_reset_reason,
        'mean_inference_ms': (
            round(float(np.mean([r.inference_time_ms for r in results])), 3) if results else 0.0
        ),
        'predictions': [r.label for r in results],
        'last_result': results[-1] if results else None,
        'results': results,
    }
