"""Carga e inferencia sin reentrenar para los seis modelos finales (Parte B1 / RF8).

Reutiliza exclusivamente los modelos y preprocesamientos congelados en el paquete
seleccionado de `entrenamiento/despliegue/`, respetando el contrato de entrada de la
Parte A: ventanas `(400, 3)` en orden `ax, ay, az` en unidades de `g` a `200 Hz` y `±8 g`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / 'entrenamiento'
DEFAULT_DEPLOYMENT_ROOT = TRAINING_DIR / 'despliegue'
MANIFEST_NAME = 'manifiesto_paquete_seleccionado.json'

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from cnn_gaf_modelo import SmallGafCNN, predict as predict_torch_single_input  # noqa: E402
from cnn_lstm_fusion import (  # noqa: E402
    FusionCNNLSTM,
    FusionPreprocessor,
    predict_fusion as predict_torch_fusion,
)
from gaf_representacion import GafTransform  # noqa: E402
from lstm_secuencias import SequenceNormalizer, SmallSequenceLSTM  # noqa: E402

MODEL_NAMES = (
    'naive_bayes',
    'random_forest',
    'svm',
    'cnn_gaf',
    'lstm',
    'cnn_lstm',
)
ML_MODELS = ('naive_bayes', 'random_forest', 'svm')
DL_MODELS = ('cnn_gaf', 'lstm', 'cnn_lstm')

MODEL_DISPLAY_NAMES = {
    'naive_bayes': 'Naive Bayes',
    'random_forest': 'Random Forest',
    'svm': 'SVM',
    'cnn_gaf': 'CNN sobre GAF',
    'lstm': 'LSTM',
    'cnn_lstm': 'CNN+LSTM',
}

CLASS_NAMES = ('caminar', 'trotar', 'correr', 'saltar', 'quieto')
WINDOW_SAMPLES = 400
AXES = 3
FS_HZ = 200
RANGE_G = 8
SATURATION_LIMIT_G = 7.84
GRAVITY_MS2 = 9.80665


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _display_label(label: str) -> str:
    return label[:1].upper() + label[1:]


def ms2_to_g(samples_ms2: Any) -> np.ndarray:
    """Convierte aceleraciones en m/s² a unidades de g con la constante de captura."""
    return np.asarray(samples_ms2, dtype=np.float64) / GRAVITY_MS2


def validate_windows_batch(
    windows: Any,
    *,
    check_saturation: bool = True,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Valida un lote `(N, 400, 3)` de ventanas `ax, ay, az` en g."""
    arr = np.asarray(windows, dtype=dtype)
    if arr.ndim != 3 or arr.shape[1:] != (WINDOW_SAMPLES, AXES) or arr.shape[0] == 0:
        raise ValueError(
            f'Se requieren ventanas con forma (N, {WINDOW_SAMPLES}, {AXES}); recibido {arr.shape}.'
        )
    if not np.isfinite(arr).all():
        raise ValueError('La entrada contiene valores no finitos (NaN o Inf).')
    if check_saturation and float(np.abs(arr).max()) >= SATURATION_LIMIT_G:
        raise ValueError(
            f'Ventana rechazada por saturación: |eje| >= {SATURATION_LIMIT_G} g '
            f'(máximo observado: {float(np.abs(arr).max()):.4f} g).'
        )
    return np.ascontiguousarray(arr)


def validate_window(
    window: Any,
    *,
    check_saturation: bool = True,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Valida una única ventana `(400, 3)` y retorna `(1, 400, 3)`."""
    arr = np.asarray(window, dtype=dtype)
    if arr.shape != (WINDOW_SAMPLES, AXES):
        raise ValueError(
            f'Se requiere una ventana de forma ({WINDOW_SAMPLES}, {AXES}); recibido {arr.shape}.'
        )
    return validate_windows_batch(arr[None, ...], check_saturation=check_saturation, dtype=dtype)


def discover_selected_package(deployment_root: Path | str | None = None) -> Path:
    """Ubica el paquete de despliegue seleccionado en `entrenamiento/despliegue/`."""
    root = Path(deployment_root) if deployment_root is not None else DEFAULT_DEPLOYMENT_ROOT
    root = root.resolve()
    if (root / MANIFEST_NAME).is_file():
        return root
    if not root.is_dir():
        raise FileNotFoundError(f'No existe la carpeta de despliegue: {root}')
    candidates = sorted(
        child for child in root.iterdir() if child.is_dir() and (child / MANIFEST_NAME).is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f'No se encontró ningún paquete con {MANIFEST_NAME} dentro de {root}.'
        )
    if len(candidates) > 1:
        raise RuntimeError(
            f'Hay múltiples paquetes de despliegue en {root}: {[c.name for c in candidates]}. '
            'Indique explícitamente `package_dir`.'
        )
    return candidates[0]


def load_manifest(package_dir: Path | str | None = None) -> tuple[Path, dict[str, Any]]:
    """Carga y valida el contrato del manifiesto del paquete seleccionado."""
    pkg = discover_selected_package(package_dir)
    manifest_path = pkg / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (
        manifest.get('package_mixed') is not False
        or tuple(manifest.get('model_id_order', ())) != MODEL_NAMES
        or tuple(manifest.get('class_order', ())) != CLASS_NAMES
        or manifest.get('input_columns') != ['ax', 'ay', 'az']
        or manifest.get('unit') != 'g'
        or manifest.get('fs_hz') != FS_HZ
        or manifest.get('range_g') != RANGE_G
        or manifest.get('window_samples') != WINDOW_SAMPLES
    ):
        raise ValueError(f'El manifiesto en {manifest_path} no cumple el contrato esperado.')
    return pkg, manifest


@dataclass(frozen=True)
class InferenceResult:
    """Resultado de inferencia para una ventana de 2 s (400x3)."""

    model_name: str
    display_name: str
    class_id: int
    label: str
    display_label: str
    scores: np.ndarray
    confidence: float
    confidence_type: str
    margin: float
    inference_time_ms: float
    logits: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'model_name': self.model_name,
            'display_name': self.display_name,
            'class_id': self.class_id,
            'label': self.label,
            'display_label': self.display_label,
            'scores': self.scores.tolist(),
            'confidence': self.confidence,
            'confidence_type': self.confidence_type,
            'margin': self.margin,
            'inference_time_ms': self.inference_time_ms,
        }
        if self.logits is not None:
            payload['logits'] = self.logits.tolist()
        return payload


class LoadedModel:
    """Envoltorio uniforme de inferencia sin reentrenamiento para un modelo final."""

    def __init__(
        self,
        *,
        name: str,
        family: str,
        package_dir: Path,
        model_dir: Path,
        config: dict[str, Any],
        preprocessing_state: dict[str, Any],
        preprocessor: Any,
        estimator: Any,
        artifact_bytes: int,
    ) -> None:
        self.name = name
        self.display_name = MODEL_DISPLAY_NAMES[name]
        self.family = family
        self.package_dir = package_dir
        self.model_dir = model_dir
        self.config = config
        self.preprocessing_state = preprocessing_state
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.artifact_bytes = artifact_bytes
        self.confidence_type = 'margen_ovr' if name == 'svm' else 'probabilidad'

    def _run_batch(self, batch: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if self.family == 'ml':
            transformed = self.preprocessor.transform(batch)
            predictions = np.asarray(self.estimator.predict(transformed), dtype=np.int64)
            if self.name == 'svm':
                scores = np.asarray(self.estimator.decision_function(transformed), dtype=np.float64)
            else:
                scores = np.asarray(self.estimator.predict_proba(transformed), dtype=np.float64)
            return predictions, scores, None

        if self.name == 'cnn_gaf':
            images = self.preprocessor.transform(batch)
            logits, scores, predictions = predict_torch_single_input(
                self.estimator, images, batch=batch_size
            )
        elif self.name == 'lstm':
            sequence = self.preprocessor.transform(batch)
            logits, scores, predictions = predict_torch_single_input(
                self.estimator, sequence, batch=batch_size
            )
        elif self.name == 'cnn_lstm':
            images, sequence = self.preprocessor.transform(batch)
            logits, scores, predictions = predict_torch_fusion(
                self.estimator, images, sequence, batch=batch_size
            )
        else:
            raise ValueError(f'Modelo DL no soportado: {self.name}')

        return (
            np.asarray(predictions, dtype=np.int64),
            np.asarray(scores, dtype=np.float32),
            np.asarray(logits, dtype=np.float32),
        )

    def predict_batch(
        self,
        windows: Any,
        *,
        batch_size: int = 64,
        check_saturation: bool = True,
    ) -> dict[str, Any]:
        """Infiere un lote `(N, 400, 3)` usando exactamente el preprocesamiento guardado."""
        dtype = np.float32
        batch = validate_windows_batch(windows, check_saturation=check_saturation, dtype=dtype)
        t0 = time.perf_counter()
        predictions, scores, logits = self._run_batch(batch, batch_size=batch_size)
        elapsed_s = time.perf_counter() - t0
        return {
            'model_name': self.name,
            'predictions': predictions,
            'labels': [CLASS_NAMES[int(idx)] for idx in predictions],
            'scores': scores,
            'logits': logits,
            'confidence_type': self.confidence_type,
            'elapsed_s': elapsed_s,
        }

    def predict_window(
        self,
        window: Any,
        *,
        check_saturation: bool = True,
    ) -> InferenceResult:
        """Infiere una única ventana `(400, 3)` en modo tiempo real (1 predicción/s)."""
        batch = validate_window(window, check_saturation=check_saturation, dtype=np.float32)
        t0 = time.perf_counter()
        predictions, scores, logits = self._run_batch(batch, batch_size=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        class_id = int(predictions[0])
        score_vec = scores[0]
        sorted_scores = np.sort(score_vec)
        margin = float(sorted_scores[-1] - sorted_scores[-2])
        confidence = float(score_vec[class_id])
        label = CLASS_NAMES[class_id]

        return InferenceResult(
            model_name=self.name,
            display_name=self.display_name,
            class_id=class_id,
            label=label,
            display_label=_display_label(label),
            scores=score_vec.copy(),
            confidence=confidence,
            confidence_type=self.confidence_type,
            margin=margin,
            inference_time_ms=elapsed_ms,
            logits=logits[0].copy() if logits is not None else None,
        )


def _verify_manifest_files(
    manifest_entry: dict[str, Any],
    required_keys: tuple[str, ...],
    verify_hashes: bool,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    files = manifest_entry['files']
    for key in required_keys:
        if key not in files:
            raise FileNotFoundError(
                f"Falta '{key}' en el manifiesto del modelo '{manifest_entry['algorithm']}'."
            )
        file_path = (PROJECT_ROOT / files[key]['path']).resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f'No existe el artefacto esperado: {file_path}')
        if verify_hashes:
            expected_hash = files[key]['sha256']
            actual_hash = _sha256(file_path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f'SHA-256 inválido para {file_path}: esperado {expected_hash}, obtenido {actual_hash}.'
                )
        paths[key] = file_path
    return paths


def _check_ml_preprocessor_consistency(
    preprocessor_pipeline: Any,
    full_pipeline: Any,
    prep_state: dict[str, Any],
) -> None:
    """Confirma que `preprocesamiento.joblib`, `preprocesamiento.json` y `modelo.joblib` coinciden."""
    if list(preprocessor_pipeline.named_steps.keys()) != ['features', 'variance', 'scaler']:
        raise ValueError('Pipeline de preprocesamiento ML inesperado.')
    if list(full_pipeline.named_steps.keys()) != ['features', 'variance', 'scaler', 'model']:
        raise ValueError('Pipeline de modelo ML inesperado.')

    var_pp = preprocessor_pipeline.named_steps['variance']
    var_mod = full_pipeline.named_steps['variance']
    sc_pp = preprocessor_pipeline.named_steps['scaler']
    sc_mod = full_pipeline.named_steps['scaler']

    support_json = np.asarray(prep_state['variance_support'], dtype=bool)
    mean_json = np.asarray(prep_state['scaler_mean'], dtype=np.float64)
    scale_json = np.asarray(prep_state['scaler_scale'], dtype=np.float64)

    if not (
        np.array_equal(var_pp.get_support(), support_json)
        and np.array_equal(var_mod.get_support(), support_json)
        and np.allclose(sc_pp.mean_, mean_json, rtol=0.0, atol=0.0)
        and np.allclose(sc_mod.mean_, mean_json, rtol=0.0, atol=0.0)
        and np.allclose(sc_pp.scale_, scale_json, rtol=0.0, atol=0.0)
        and np.allclose(sc_mod.scale_, scale_json, rtol=0.0, atol=0.0)
    ):
        raise ValueError('Inconsistencia entre preprocesamiento.joblib, preprocesamiento.json y modelo.joblib.')


def load_model(
    model_name: str,
    *,
    package_dir: Path | str | None = None,
    verify_hashes: bool = True,
) -> LoadedModel:
    """Carga uno de los seis modelos finales y su preprocesamiento guardado."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f'Modelo desconocido: {model_name}. Opciones válidas: {MODEL_NAMES}')

    pkg, manifest = load_manifest(package_dir)
    entries = {entry['algorithm']: entry for entry in manifest['models']}
    entry = entries[model_name]
    model_dir = pkg / 'nuevos' / model_name

    if model_name in ML_MODELS:
        files = _verify_manifest_files(
            entry,
            ('modelo.joblib', 'preprocesamiento.joblib', 'preprocesamiento.json', 'configuracion.json'),
            verify_hashes,
        )
        config = json.loads(files['configuracion.json'].read_text(encoding='utf-8'))
        prep_state = json.loads(files['preprocesamiento.json'].read_text(encoding='utf-8'))
        preprocessor = joblib.load(files['preprocesamiento.joblib'])
        full_pipeline = joblib.load(files['modelo.joblib'])
        _check_ml_preprocessor_consistency(preprocessor, full_pipeline, prep_state)
        estimator = full_pipeline.named_steps['model']
        artifact_bytes = (
            files['modelo.joblib'].stat().st_size + files['preprocesamiento.joblib'].stat().st_size
        )
        return LoadedModel(
            name=model_name,
            family='ml',
            package_dir=pkg,
            model_dir=model_dir,
            config=config,
            preprocessing_state=prep_state,
            preprocessor=preprocessor,
            estimator=estimator,
            artifact_bytes=artifact_bytes,
        )

    files = _verify_manifest_files(
        entry,
        ('modelo.pt', 'preprocesamiento.json', 'configuracion.json'),
        verify_hashes,
    )
    config = json.loads(files['configuracion.json'].read_text(encoding='utf-8'))
    prep_state = json.loads(files['preprocesamiento.json'].read_text(encoding='utf-8'))
    checkpoint = torch.load(files['modelo.pt'], map_location='cpu', weights_only=True)

    if model_name == 'cnn_gaf':
        preprocessor = GafTransform.from_state(prep_state)
        net: torch.nn.Module = SmallGafCNN()
    elif model_name == 'lstm':
        preprocessor = SequenceNormalizer.from_state(prep_state)
        hidden = int(config['candidate']['hidden'])
        net = SmallSequenceLSTM(hidden)
    elif model_name == 'cnn_lstm':
        preprocessor = FusionPreprocessor.from_state(prep_state)
        hidden = int(config['candidate']['hidden'])
        net = FusionCNNLSTM(hidden)
    else:
        raise ValueError(f'Modelo DL no soportado: {model_name}')

    net.load_state_dict(checkpoint['model_state'])
    net.eval()
    artifact_bytes = (
        files['modelo.pt'].stat().st_size + files['preprocesamiento.json'].stat().st_size
    )
    return LoadedModel(
        name=model_name,
        family='dl',
        package_dir=pkg,
        model_dir=model_dir,
        config=config,
        preprocessing_state=prep_state,
        preprocessor=preprocessor,
        estimator=net,
        artifact_bytes=artifact_bytes,
    )


def load_all_models(
    *,
    package_dir: Path | str | None = None,
    verify_hashes: bool = True,
) -> dict[str, LoadedModel]:
    """Carga los seis modelos finales en orden canónico."""
    pkg, _ = load_manifest(package_dir)
    return {
        name: load_model(name, package_dir=pkg, verify_hashes=verify_hashes)
        for name in MODEL_NAMES
    }


class ModelRegistry:
    """Administrador ligero de los seis modelos B1 con carga bajo demanda o anticipada."""

    def __init__(
        self,
        *,
        package_dir: Path | str | None = None,
        verify_hashes: bool = True,
        preload: bool = False,
    ) -> None:
        self.package_dir, self.manifest = load_manifest(package_dir)
        self.verify_hashes = verify_hashes
        self._models: dict[str, LoadedModel] = {}
        if preload:
            self.load_all()

    @property
    def available_models(self) -> tuple[str, ...]:
        return MODEL_NAMES

    def get(self, model_name: str) -> LoadedModel:
        if model_name not in self._models:
            self._models[model_name] = load_model(
                model_name,
                package_dir=self.package_dir,
                verify_hashes=self.verify_hashes,
            )
        return self._models[model_name]

    def load_all(self) -> dict[str, LoadedModel]:
        for name in MODEL_NAMES:
            self.get(name)
        return dict(self._models)

    def predict_window(
        self,
        model_name: str,
        window: Any,
        *,
        check_saturation: bool = True,
    ) -> InferenceResult:
        return self.get(model_name).predict_window(window, check_saturation=check_saturation)
