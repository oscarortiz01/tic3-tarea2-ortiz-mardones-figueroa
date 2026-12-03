#!/usr/bin/env python3
"""Captura etiquetada e inferencia en tiempo real B1 (RF8) con los seis modelos finales."""
import argparse, json, math, os, queue, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt5')
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
import pyqtgraph as pg

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui_tarea1 import TelemetryDashboard, C, make_card, field, KpiCard, build_app, get_local_ip, style_plot
from sessions import PEOPLE, ACTIVITIES, KINDS, ROOT, G, recover_open
from activity_labels import activity_name
from dataset_monitor import DatasetMonitor
from dataset_tracking import DatasetProgress
from dataset_table import create_dataset_table, present_progress
from review_dialog import ReviewDialog
from network import CaptureServer
from settings import CAPTURE_HZ

B1_MODELS_FALLBACK = (
    ('naive_bayes', 'Naive Bayes'),
    ('random_forest', 'Random Forest'),
    ('svm', 'SVM'),
    ('cnn_gaf', 'CNN sobre GAF'),
    ('lstm', 'LSTM'),
    ('cnn_lstm', 'CNN+LSTM'),
)

try:
    from inferencia.flujo_b1 import (
        B1InferenceEngine,
        STEP_SAMPLES,
        describe_reset_reason,
        format_confidence,
        load_capture_csv,
    )
    from inferencia.modelos_b1 import MODEL_DISPLAY_NAMES, MODEL_NAMES, WINDOW_SAMPLES
    B1_IMPORT_ERROR = None
except Exception as _b1_exc:  # pragma: no cover - entorno sin dependencias ML/DL
    B1InferenceEngine = None
    STEP_SAMPLES = 200
    WINDOW_SAMPLES = 400
    MODEL_NAMES = tuple(key for key, _ in B1_MODELS_FALLBACK)
    MODEL_DISPLAY_NAMES = dict(B1_MODELS_FALLBACK)
    B1_IMPORT_ERROR = str(_b1_exc)

    def format_confidence(_result):
        return 'Confianza', '—'

    def describe_reset_reason(reason):
        return reason or ''

    def load_capture_csv(_path):
        raise RuntimeError(f'Inferencia B1 no disponible: {B1_IMPORT_ERROR}')


def seconds(value):return f'{value:.1f} s'
def counter(value):return str(value) if value is not None else 'sin registro'


class CaptureDashboard(TelemetryDashboard):
    def __init__(self,port=8080,root=ROOT,reviewed_root=None,enable_inference=True,package_dir=None):
        # Reuse the original layout/plots/style, adding B1 real-time inference.
        QtWidgets.QMainWindow.__init__(self)
        self.setWindowTitle('TIC3 · Captura e Inferencia B1/B2 · ESP32 + BMI270');self.resize(1366,768);self.setMinimumSize(1100,650)
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.port=port;self.local_ip=get_local_ip()
        self.acquiring=False;self.inferring=False;self.esp_inferring=False;self.esp_uploading=False
        self.phase='idle';self.pending_cfg=None;self.countdown_deadline=None;self.last_path=None
        self.last_rows=[];self.last_metrics={};self._tick=0
        self.inference_engine=None;self.inference_error=B1_IMPORT_ERROR;self._inference_source='sin señal'
        self._b1_log_path=self.root.parent/'registros'/'b1_tiempos_vivo.jsonl'
        self._b2_log_path=self.root.parent/'registros'/'b2_esp32_vivo.jsonl'
        self._b2_bin_dir=PROJECT_ROOT/'inferencia'/'b2_esp32'/'modelos_bin'
        self._b1_stream_sid=None;self._b1_stream_proto='UDP';self._b1_stream_started_mono=None;self._b1_stream_started_utc=None
        self._b1_prev_run_id=None;self._b1_prev_displayed_mono=None;self._b1_prev_complete_mono=None;self._b1_prev_last_t_us=None;self._b1_prev_last_sid=None
        self._b1_last_timing=None
        self._esp_active_model=None;self._esp_last_result=None;self._esp_last_reset=None
        self._esp_infer_started_mono=None;self._esp_prev_displayed_mono=None;self._esp_predictions_count=0;self._esp_resets_count=0
        self._esp_plot_t=[];self._esp_plot_y=[]
        self.dataset_progress=DatasetProgress()
        self.recovered=recover_open(self.root)
        if enable_inference and B1InferenceEngine is not None:
            try:
                self.inference_engine=B1InferenceEngine(
                    initial_model='random_forest',
                    package_dir=package_dir,
                    verify_hashes=True,
                    single_active_model=True,
                )
                self.inference_error=None
            except Exception as exc:
                self.inference_engine=None
                self.inference_error=str(exc)
        self._build_ui()
        self.server=CaptureServer(port,self.root)
        try:self.server.start();self.port=self.server.port
        except OSError as e:self._notify(f'No se pudo abrir puerto {port}: {e}. Cierra la GUI anterior.', 'error')
        self.timer=QtCore.QTimer(self,interval=100,timeout=self._poll);self.timer.start()
        self.dataset_monitor=DatasetMonitor(self.root,reviewed_root,self)
        self.dataset_monitor.updated.connect(self._dataset_updated)
        self.dataset_monitor.failed.connect(self._dataset_failed)
        self._refresh_totals();self._refresh_ip();self._refresh_inference_view()
        if self.recovered:self._notify(f'Recuperados {len(self.recovered)} segmentos parciales. Revisa sus incidencias.','warning')
        elif self.inference_error and enable_inference:
            self._notify(f'Inferencia B1 inactiva (dependencias/modelos): {self.inference_error}','warning')

    def _build_header(self):
        widget=super()._build_header()
        for lbl in widget.findChildren(QtWidgets.QLabel):
            if lbl.objectName()=='title':lbl.setText('TIC3 · Captura e Inferencia B1/B2 · ESP32 + BMI270')
            elif lbl.objectName()=='subtitle':lbl.setText(f'200 Hz · ±8 g · Ventana {WINDOW_SAMPLES}/{STEP_SAMPLES} · Raspberry Pi (B1) y ESP32 (B2)')
        return widget

    def _build_plots_panel(self):
        card=QtWidgets.QFrame(objectName='card');lay=QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(12,10,12,10);lay.setSpacing(6)

        infer_bar=QtWidgets.QHBoxLayout();infer_bar.setSpacing(6)
        self.kpi_model=KpiCard('Modelo activo',C['accent'])
        self.kpi_activity=KpiCard('Actividad',C['green'])
        self.kpi_confidence=KpiCard('Confianza',C['yellow'])
        self.kpi_window=KpiCard(f'Ventana ({WINDOW_SAMPLES}/{STEP_SAMPLES})',C['text'])
        for kpi,size_pt in ((self.kpi_model,12),(self.kpi_activity,15),(self.kpi_confidence,13),(self.kpi_window,12)):
            kpi.value.setStyleSheet(f'font-size:{size_pt}pt;font-weight:bold;color:{kpi.value.palette().text().color().name()};')
            kpi.setMaximumHeight(64)
            infer_bar.addWidget(kpi,1)
        self.kpi_model.value.setStyleSheet(f'font-size:12pt;font-weight:bold;color:{C["accent"]};')
        self.kpi_activity.value.setStyleSheet(f'font-size:15pt;font-weight:bold;color:{C["green"]};')
        self.kpi_confidence.value.setStyleSheet(f'font-size:13pt;font-weight:bold;color:{C["yellow"]};')
        self.kpi_window.value.setStyleSheet(f'font-size:12pt;font-weight:bold;color:{C["text"]};')
        lay.addLayout(infer_bar)

        pg.setConfigOptions(antialias=False,background=C['card'],foreground=C['subtext'])
        self.pw_acc=pg.PlotWidget()
        style_plot(self.pw_acc,'Aceleración · ax / ay / az (g)','g')
        self.curves_acc=[self.pw_acc.plot(pen=pg.mkPen(C[a],width=2),name=f'a{a} (g)') for a in ('x','y','z')]
        lay.addWidget(self.pw_acc,1)
        title=QtWidgets.QLabel('DATASET DEFINITIVO · 3 minutos aprobados por actividad',objectName='sectionTitle')
        lay.addWidget(title)
        self.totals_table=create_dataset_table();lay.addWidget(self.totals_table)
        self.total_label=QtWidgets.QLabel(wordWrap=True,objectName='fieldLabel');lay.addWidget(self.total_label)
        present_progress(self.totals_table,self.total_label,self.dataset_progress)
        return card

    def _build_side_panel(self,panel):
        lay=QtWidgets.QVBoxLayout(panel);lay.setContentsMargins(0,0,4,0);lay.setSpacing(6)
        self.toast=QtWidgets.QLabel(wordWrap=True);self.toast.setMinimumHeight(32);lay.addWidget(self.toast)

        card_b1,cl_b1=make_card('Inferencia en tiempo real · B1 / B2 (RF8–RF11)')
        self.infer_target=QtWidgets.QComboBox()
        self.infer_target.addItem('Raspberry Pi (B1)','raspberry')
        self.infer_target.addItem('ESP32 local (B2)','esp32')
        self.infer_target.currentIndexChanged.connect(self._on_infer_target_changed)
        cl_b1.addLayout(field('Lugar de inferencia (RF11)',self.infer_target))

        b1_cfg_row=QtWidgets.QHBoxLayout();b1_cfg_row.setSpacing(6)
        self.model_selector=QtWidgets.QComboBox()
        for key in MODEL_NAMES:
            self.model_selector.addItem(MODEL_DISPLAY_NAMES[key],key)
        default_idx=self.model_selector.findData('random_forest')
        if default_idx>=0:self.model_selector.setCurrentIndex(default_idx)
        self.model_selector.currentIndexChanged.connect(self._on_model_changed)
        self.b1_protocol=QtWidgets.QComboBox();self.b1_protocol.addItems(['UDP','TCP'])
        b1_cfg_row.addLayout(field('Modelo (uno a la vez)',self.model_selector),3)
        b1_cfg_row.addLayout(field('Transporte B1',self.b1_protocol),1)
        cl_b1.addLayout(b1_cfg_row)

        self.btn_load_esp_model=QtWidgets.QPushButton('⬆  CARGAR MODELO EN ESP32 (RF10)')
        self.btn_load_esp_model.clicked.connect(self._on_load_esp_model)
        cl_b1.addWidget(self.btn_load_esp_model)
        self.lbl_esp_active_model=QtWidgets.QLabel('ESP32 activo: sin modelo confirmado',wordWrap=True,objectName='fieldLabel')
        cl_b1.addWidget(self.lbl_esp_active_model)
        self.btn_load_esp_model.setVisible(False);self.lbl_esp_active_model.setVisible(False)

        b1_row=QtWidgets.QHBoxLayout()
        self.btn_infer_start=QtWidgets.QPushButton('▶  INFERIR B1',objectName='btnStart')
        self.btn_infer_stop=QtWidgets.QPushButton('■  DETENER B1',objectName='btnStop')
        self.btn_infer_start.clicked.connect(self._on_infer_start)
        self.btn_infer_stop.clicked.connect(self._on_infer_stop)
        self.btn_infer_stop.setEnabled(False)
        b1_row.addWidget(self.btn_infer_start);b1_row.addWidget(self.btn_infer_stop)
        cl_b1.addLayout(b1_row)

        self.btn_replay_csv=QtWidgets.QPushButton('Probar con captura CSV guardada')
        self.btn_replay_csv.clicked.connect(self._on_replay_csv_dialog)
        cl_b1.addWidget(self.btn_replay_csv)

        self.lbl_infer_status=QtWidgets.QLabel('Esperando señal continua a 200 Hz (400 muestras / avance 200).',wordWrap=True,objectName='fieldLabel')
        cl_b1.addWidget(self.lbl_infer_status)
        if self.inference_engine is None:
            self.btn_replay_csv.setEnabled(False)
            self.btn_infer_start.setEnabled(False)
        lay.addWidget(card_b1)

        card,cl=make_card('Persona · Actividad · Sesión');grid=QtWidgets.QGridLayout();grid.setSpacing(5)
        self.person=QtWidgets.QComboBox()
        for key,label in PEOPLE.items():self.person.addItem(label,key)
        self.activity=QtWidgets.QComboBox()
        for activity in ACTIVITIES:self.activity.addItem(activity_name(activity),activity)
        self.kind=QtWidgets.QComboBox()
        for key,label in KINDS.items():self.kind.addItem(label,key)
        self.protocol=QtWidgets.QComboBox();self.protocol.addItems(['TCP','UDP'])
        self.duration=QtWidgets.QDoubleSpinBox();self.duration.setRange(.1,1800);self.duration.setValue(15);self.duration.setDecimals(1);self.duration.setSuffix(' s')
        self.range=QtWidgets.QComboBox();self.range.addItems(['±2g','±4g','±8g','±16g']);self.range.setCurrentText('±8g')
        for row,items in enumerate([[('Persona',self.person),('Actividad',self.activity)],[('Tipo de prueba',self.kind),('Protocolo',self.protocol)],[('Objetivo útil del segmento',self.duration),(f'Rango · {CAPTURE_HZ} Hz · Paralelo',self.range)]]):
            for col,(name,w) in enumerate(items):grid.addLayout(field(name,w),row,col)
        cl.addLayout(grid)
        self.duration.setToolTip('Objetivo útil de ESTE segmento; se añaden 2 s por extremo y 0.1 s de margen. Preparación: 3 s sin grabar. Para dataset, 183 s de captura son TOTALES por actividad/persona entre todos los segmentos; completar requiere 180 s aprobados tras revisión.')
        lay.addWidget(card)
        card,cl=make_card('Control de grabación')
        self.countdown=QtWidgets.QLabel('Listo para preparar',alignment=Qt.AlignCenter)
        self.countdown.setStyleSheet(f'font-size:17pt;font-weight:bold;color:{C["yellow"]};');cl.addWidget(self.countdown)
        row=QtWidgets.QHBoxLayout();self.btn_start=QtWidgets.QPushButton('▶  GRABAR',objectName='btnStart');self.btn_stop=QtWidgets.QPushButton('■  DETENER',objectName='btnStop')
        self.btn_start.clicked.connect(self._on_start);self.btn_stop.clicked.connect(self._on_stop);self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_start);row.addWidget(self.btn_stop);cl.addLayout(row);lay.addWidget(card)
        card,cl=make_card('Duración y calidad del segmento')
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,1000);self.progress.setValue(0);cl.addWidget(self.progress)
        row=QtWidgets.QHBoxLayout();self.kpi_samples=KpiCard('Muestras');self.kpi_rate=KpiCard('Tasa real (Hz)',C['green']);self.kpi_blocks=KpiCard('Bloques',C['accent'])
        for w in (self.kpi_samples,self.kpi_rate,self.kpi_blocks):row.addWidget(w)
        cl.addLayout(row);self.duration_label=QtWidgets.QLabel('Registrado: 0.0 s · Útil validado: pendiente',wordWrap=True);cl.addWidget(self.duration_label)
        self.lbl_quality=QtWidgets.QLabel('Pérdidas: pendientes de cierre',wordWrap=True,objectName='fieldLabel');cl.addWidget(self.lbl_quality)
        self.lbl_file=QtWidgets.QLabel('Cada GRABAR crea un segmento independiente.',wordWrap=True,objectName='fileBox');self.lbl_file.setTextInteractionFlags(Qt.TextSelectableByMouse);cl.addWidget(self.lbl_file)
        row=QtWidgets.QHBoxLayout();self.btn_review=QtWidgets.QPushButton('Revisar segmentos');self.btn_review.clicked.connect(self._review)
        folder=QtWidgets.QPushButton('Abrir datos');folder.clicked.connect(lambda:subprocess.Popen(['xdg-open',str(self.root)]));row.addWidget(self.btn_review);row.addWidget(folder);cl.addLayout(row)
        lay.addWidget(card)
        lay.addStretch(1)
        self.param_widgets=[self.person,self.activity,self.kind,self.protocol,self.duration,self.range]
        self.person.currentIndexChanged.connect(self._focus_dataset_person)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._notify(f'Listo: inferencia B1 ({len(MODEL_NAMES)} modelos) y captura a {CAPTURE_HZ} Hz.','info')

    def _kind_changed(self):
        self.duration.setValue({'piloto':15,'comparacion':30,'dataset':60}[self.kind.currentData()]);self._refresh_totals()

    def _any_infer_busy(self):
        return self.inferring or self.esp_inferring or self.esp_uploading

    def _is_esp_mode(self):
        return self.infer_target.currentData()=='esp32'

    def select_inference_target(self,target):
        idx=self.infer_target.findData(target)
        if idx<0:raise ValueError(f'Lugar de inferencia inválido: {target}')
        if self.infer_target.currentIndex()!=idx:
            self.infer_target.setCurrentIndex(idx)
        else:
            self._on_infer_target_changed()

    def _update_mode_controls(self):
        esp_mode=self._is_esp_mode()
        busy=self.acquiring or self._any_infer_busy()
        self.infer_target.setEnabled(not busy)
        self.btn_load_esp_model.setVisible(esp_mode)
        self.lbl_esp_active_model.setVisible(esp_mode)
        self.btn_load_esp_model.setEnabled(esp_mode and not busy)
        self.b1_protocol.setEnabled((not esp_mode) and not busy and self.inference_engine is not None)
        self.btn_replay_csv.setEnabled((not esp_mode) and not busy and self.inference_engine is not None)
        self.model_selector.setEnabled((not self.esp_uploading and not self.esp_inferring) if esp_mode else (self.inference_engine is not None))
        if esp_mode:
            self.btn_infer_start.setText('▶  INFERIR ESP32')
            self.btn_infer_stop.setText('■  DETENER ESP32')
            self.btn_infer_start.setEnabled(not busy)
            self.btn_infer_stop.setEnabled(self.esp_inferring)
        else:
            self.btn_infer_start.setText('▶  INFERIR B1')
            self.btn_infer_stop.setText('■  DETENER B1')
            self.btn_infer_start.setEnabled((not busy) and self.inference_engine is not None)
            self.btn_infer_stop.setEnabled(self.inferring)
        self.btn_start.setEnabled(not busy)
        self.btn_review.setEnabled(not busy)
        for w in self.param_widgets:w.setEnabled(not busy)

    def _on_infer_target_changed(self):
        esp_mode=self._is_esp_mode()
        pi=self.pw_acc.getPlotItem()
        for c in self.curves_acc:
            c.setData([],[])
            c.setVisible(True)
        pi.setLabel('left',f"<span style='color:{C['subtext']}; font-size:9.5pt; font-weight:bold'>g</span>")
        pi.enableAutoRange(axis='xy',enable=True)
        if esp_mode:
            pi.setTitle(f"<span style='color:{C['text']}; font-size:11pt; font-weight:bold'>Aceleración · ax / ay / az (g) · Inferencia local en ESP32</span>")
        else:
            pi.setTitle(f"<span style='color:{C['text']}; font-size:11pt; font-weight:bold'>Aceleración · ax / ay / az (g)</span>")
        self._update_mode_controls()
        self._refresh_inference_view()

    def _set_busy(self,busy):
        self.acquiring=busy
        self.btn_stop.setEnabled(busy)
        self._update_mode_controls()

    def _set_inferring(self,active):
        self.inferring=active
        if hasattr(self,'timer'):self.timer.setInterval(40 if (active or self.esp_inferring) else 100)
        self._update_mode_controls()

    def _set_esp_inferring(self,active):
        self.esp_inferring=active
        if hasattr(self,'timer'):self.timer.setInterval(40 if (active or self.inferring) else 100)
        self._update_mode_controls()

    def _log_b1_event(self,payload):
        try:
            self._b1_log_path.parent.mkdir(parents=True,exist_ok=True)
            with self._b1_log_path.open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(payload,ensure_ascii=False)+'\n')
        except OSError:
            pass

    def _log_b2_event(self,payload):
        try:
            self._b2_log_path.parent.mkdir(parents=True,exist_ok=True)
            with self._b2_log_path.open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(payload,ensure_ascii=False)+'\n')
        except OSError:
            pass

    def b2_binary_info(self,model_name):
        manifest_path=self._b2_bin_dir/'manifiesto_binarios_b2.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'No se encontró el manifiesto de binarios B2: {manifest_path}')
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        for item in manifest.get('models',[]):
            if item.get('model')==model_name:
                bin_path=self._b2_bin_dir/item['filename']
                if not bin_path.is_file():
                    raise FileNotFoundError(f'No existe el binario {bin_path}')
                return bin_path,item.get('payload_crc32')
        raise ValueError(f'Modelo {model_name} no encontrado en manifiesto B2.')

    def _on_load_esp_model(self):
        if self.phase!='idle' or self._any_infer_busy():return
        if not self.server.ready:
            self._notify('Se requiere ESP32 conectado y listo para cargar un modelo.','error');return
        if not (self.server.device or {}).get('b2_supported'):
            self._notify('Actualiza el firmware del ESP32 para habilitar carga de modelos B2 (RF10).','error');return
        selected=self.model_selector.currentData()
        try:
            bin_path,crc32=self.b2_binary_info(selected)
        except Exception as exc:
            self._notify(f'Binario B2 no disponible: {exc}','error');return
        self.esp_uploading=True
        self._update_mode_controls()
        self.pill_status.set(f'Cargando {MODEL_DISPLAY_NAMES[selected]} en ESP32…',C['yellow'])
        self._refresh_inference_view()
        self.server.request_load_model(selected,bin_path,crc32)
        self._notify(f'Enviando binario {bin_path.name} al ESP32 por TCP…','info')

    def _reset_b1_cadence_trackers(self):
        self._b1_prev_run_id=None;self._b1_prev_displayed_mono=None
        self._b1_prev_complete_mono=None;self._b1_prev_last_t_us=None;self._b1_prev_last_sid=None
        self._b1_last_timing=None

    def select_inference_model(self,model_name):
        idx=self.model_selector.findData(model_name)
        if idx<0:raise ValueError(f'Modelo no encontrado en selector: {model_name}')
        if self.model_selector.currentIndex()!=idx:
            self.model_selector.setCurrentIndex(idx)
        else:
            self._on_model_changed()

    def _on_model_changed(self):
        if self._is_esp_mode():
            self._refresh_inference_view();return
        if self.inference_engine is None:
            self._refresh_inference_view();return
        selected=self.model_selector.currentData()
        try:
            self.inference_engine.select_model(selected,recompute_if_ready=True)
            self._refresh_inference_view()
            self._notify(f'Modelo activo B1: {self.inference_engine.active_model_display}.','info')
        except Exception as exc:
            self._notify(f'Error cargando modelo {selected}: {exc}','error')

    def _on_infer_start(self):
        if self.phase!='idle' or self._any_infer_busy():return
        if self._is_esp_mode():
            if not self.server.ready:
                self._notify('Se requiere ESP32 conectado, BMI270 inicializado y firmware B2.','error');return
            if not (self.server.device or {}).get('b2_supported'):
                self._notify('El firmware del ESP32 no reporta soporte B2.','error');return
            if not self._esp_active_model or not self._esp_active_model.get('loaded'):
                self._notify('Primero carga un modelo en el ESP32 con «CARGAR MODELO EN ESP32».','warning');return
            self._esp_last_result=None;self._esp_last_reset=None
            self._esp_predictions_count=0;self._esp_resets_count=0
            self._esp_prev_displayed_mono=None;self._esp_infer_started_mono=None
            for c in self.curves_acc:c.setData([],[])
            self._set_esp_inferring(True)
            self.server.request_start_esp_infer()
            self.pill_status.set('Iniciando inferencia ESP32…',C['yellow'])
            self._refresh_inference_view()
            self._notify(f"Iniciando inferencia local en ESP32 ({MODEL_DISPLAY_NAMES.get(self._esp_active_model['model'],self._esp_active_model['model'])}).",'info')
            return

        if self.inference_engine is None:
            self._notify('Inferencia B1 no disponible en este entorno Python.','error');return
        if not self.server.ready:
            self._notify('Se requiere ESP32 conectado, BMI270 inicializado y firmware v2.','error');return
        if CAPTURE_HZ not in self.server.device.get('supported_rates',[50]):
            self._notify(f'El firmware del ESP32 debe admitir {CAPTURE_HZ} Hz para inferencia B1.','error');return
        proto=self.b1_protocol.currentText()
        self.inference_engine.buffer.reset('nueva_sesion',count_reset=False)
        self.inference_engine.buffer.reset_count=0
        self.inference_engine.buffer.last_reset_reason=None
        self.inference_engine.last_result=None
        self.inference_engine.predictions_count=0
        self._reset_b1_cadence_trackers()
        self._b1_stream_proto=proto;self._b1_stream_sid=None
        self._b1_stream_started_mono=None;self._b1_stream_started_utc=None
        self._inference_source=f'ESP32 en vivo ({proto} · {CAPTURE_HZ} Hz · ±8 g)'
        for c in self.curves_acc:c.setData([],[])
        self._set_inferring(True)
        self.server.request_start_stream(protocol=proto,fs_hz=CAPTURE_HZ,range_g=8)
        self.pill_status.set('Iniciando B1…',C['yellow'])
        self._refresh_inference_view()
        self._notify(f'Iniciando inferencia B1 en Raspberry Pi ({proto}, 200 Hz, ±8 g).','info')

    def _on_infer_stop(self):
        if self.esp_inferring:
            self.btn_infer_stop.setEnabled(False)
            if hasattr(self.server,'request_stop_esp_infer'):
                self.server.request_stop_esp_infer()
            else:
                self._set_esp_inferring(False);self._refresh_inference_view()
            return
        if not self.inferring:return
        self.btn_infer_stop.setEnabled(False)
        if hasattr(self.server,'request_stop_stream'):
            self.server.request_stop_stream()
        else:
            self._finish_inference_stream('detenido')

    def _finish_inference_stream(self,reason='detenido'):
        self._set_inferring(False)
        if self.inference_engine is not None:
            self.inference_engine.reset_signal(reason,clear_prediction=True)
        self.pill_status.set('Inferencia B1 detenida',C['yellow'])
        self._refresh_inference_view()

    def _on_replay_csv_dialog(self):
        start_dir=self.root/'dataset' if (self.root/'dataset').is_dir() else self.root
        path_str,_=QtWidgets.QFileDialog.getOpenFileName(
            self,'Seleccionar captura CSV (200 Hz)','%s'%start_dir,'Archivos CSV (*.csv)'
        )
        if not path_str:return
        try:
            summary=self.replay_capture_csv(Path(path_str))
            self._notify(
                f"CSV reproducido ({summary['windows_predicted']} ventanas, "
                f"{summary['reset_count']} reinicios) con {summary['model_display']}.",
                'success',
            )
        except Exception as exc:
            self._notify(f'No se pudo reproducir CSV: {exc}','error')

    def _plot_acceleration_g(self,plot_rows):
        if not plot_rows:
            for c in self.curves_acc:c.setData([],[])
            return
        t0=int(plot_rows[0][0])
        t=np.array([(int(r[0])-t0)/1e6 for r in plot_rows],dtype=np.float64)
        for idx,curve in enumerate(self.curves_acc,start=1):
            curve.setData(t,[float(r[idx]) for r in plot_rows])

    def feed_inference_samples(self,samples,*,source_name='flujo',plot_rows=None):
        """Alimenta muestras `(sample_id, t_us, ax_g, ay_g, az_g)` al motor B1 y actualiza la GUI."""
        if self.inference_engine is None:
            raise RuntimeError(f'Inferencia B1 no disponible: {self.inference_error}')
        self._inference_source=source_name
        results=self.inference_engine.process_samples(samples)
        if plot_rows is not None:
            self._plot_acceleration_g(plot_rows)
        elif samples:
            tail=[(s[1],s[2],s[3],s[4]) for s in samples[-max(WINDOW_SAMPLES,CAPTURE_HZ*3):]]
            self._plot_acceleration_g(tail)
        self._refresh_inference_view()
        return results

    def replay_capture_csv(self,csv_path,*,simulate_cut_at=None,cut_drop_samples=25):
        """Reproduce una captura guardada por el mismo flujo B1 y refresca la GUI."""
        if self.inference_engine is None:
            raise RuntimeError(f'Inferencia B1 no disponible: {self.inference_error}')
        rows=load_capture_csv(csv_path)
        self.inference_engine.buffer.reset('nueva_sesion',count_reset=False)
        self.inference_engine.buffer.reset_count=0
        self.inference_engine.buffer.last_reset_reason=None
        self.inference_engine.last_result=None
        self.inference_engine.predictions_count=0
        samples=[]
        for idx,row in enumerate(rows):
            if simulate_cut_at is not None and simulate_cut_at<=idx<simulate_cut_at+cut_drop_samples:
                continue
            samples.append((row['sample_id'],row['t_us'],row['ax'],row['ay'],row['az']))
        results=self.feed_inference_samples(samples,source_name=f'CSV: {Path(csv_path).parent.name}/{Path(csv_path).name}')
        return {
            'csv_path':str(Path(csv_path).resolve()),
            'model':self.inference_engine.active_model_name,
            'model_display':self.inference_engine.active_model_display,
            'rows_processed':len(samples),
            'windows_predicted':len(results),
            'reset_count':self.inference_engine.buffer.reset_count,
            'last_reset_reason':self.inference_engine.buffer.last_reset_reason,
            'last_result':self.inference_engine.last_result,
            'results':results,
            'kpi_model_text':self.kpi_model.value.text(),
            'kpi_activity_text':self.kpi_activity.value.text(),
            'kpi_confidence_label':self.kpi_confidence.label.text(),
            'kpi_confidence_text':self.kpi_confidence.value.text(),
        }

    def _refresh_inference_view(self):
        if self._esp_active_model and self._esp_active_model.get('loaded'):
            am=self._esp_active_model
            am_name=MODEL_DISPLAY_NAMES.get(am.get('model'),am.get('model','—'))
            kb=am.get('flash_bytes',0)/1024.0
            self.lbl_esp_active_model.setText(
                f"ESP32 activo: {am_name} ({kb:.1f} KB · CRC {am.get('crc32','—')})"
            )
        else:
            self.lbl_esp_active_model.setText('ESP32 activo: sin modelo cargado en flash')

        if self._is_esp_mode():
            am=self._esp_active_model if (self._esp_active_model and self._esp_active_model.get('loaded')) else None
            am_key=am.get('model') if am else None
            am_disp=MODEL_DISPLAY_NAMES.get(am_key,am_key) if am_key else 'Sin modelo'
            self.kpi_model.set(f'ESP32 · {am_disp}')
            is_svm=(am_key=='svm')
            if self.esp_uploading:
                self.kpi_activity.set('Cargando…')
                self.kpi_confidence.label.setText('MARGEN (SVM OVR)' if self.model_selector.currentData()=='svm' else 'CONFIANZA')
                self.kpi_confidence.set('—')
                self.kpi_window.set('TCP → Flash')
                self.lbl_infer_status.setText(f"Transfiriendo binario de {self.model_selector.currentText()} al ESP32…")
                return
            res=self._esp_last_result
            if res is not None:
                is_svm=(res.get('confidence_type')=='margen_ovr' or res.get('model')=='svm')
                self.kpi_activity.set(activity_name(res.get('label','—')))
                if is_svm:
                    self.kpi_confidence.label.setText('MARGEN (SVM OVR)')
                    self.kpi_confidence.set(f"{res['confidence']:.3f} (Δ {res.get('margin',0.0):.3f})")
                else:
                    self.kpi_confidence.label.setText('CONFIANZA')
                    self.kpi_confidence.set(f"{res['confidence']*100.0:.1f} %")
                self.kpi_window.set(f"ESP32 · {res['inference_ms']:.1f} ms")
                cad=''
                if res.get('inter_prediction_display_s') is not None:
                    cad=f" · Δpred: {res['inter_prediction_display_s']:.2f} s"
                rst=f" · Reinicios: {self._esp_resets_count}" if self._esp_resets_count else ''
                self.lbl_infer_status.setText(
                    f"Modo ESP32 (RF9, sin señal cruda) · Predicciones: {self._esp_predictions_count}{cad}{rst} · "
                    f"Heap libre: {res.get('free_heap_bytes',0)//1024} KB"
                )
            elif self._esp_last_reset:
                self.kpi_activity.set('Reacumulando…')
                self.kpi_confidence.label.setText('MARGEN (SVM OVR)' if is_svm else 'CONFIANZA')
                self.kpi_confidence.set('—')
                self.kpi_window.set('ESP32 · 0/400')
                self.lbl_infer_status.setText(
                    f"Corte de señal en ESP32 ({describe_reset_reason(self._esp_last_reset)}). "
                    f"Reacumulando ventana continua de 400 muestras (reinicios: {self._esp_resets_count})."
                )
            elif self.esp_inferring:
                self.kpi_activity.set('Acumulando…')
                self.kpi_confidence.label.setText('MARGEN (SVM OVR)' if is_svm else 'CONFIANZA')
                self.kpi_confidence.set('—')
                self.kpi_window.set('ESP32 · 200 Hz')
                self.lbl_infer_status.setText(
                    f"Inferencia local activa en ESP32 ({am_disp}) · Esperando primera ventana continua de 2 s (sin señal cruda)."
                )
            else:
                self.kpi_activity.set('En espera')
                self.kpi_confidence.label.setText('MARGEN (SVM OVR)' if is_svm else 'CONFIANZA')
                self.kpi_confidence.set('—')
                self.kpi_window.set('Sin señal cruda (RF9)')
                self.lbl_infer_status.setText(
                    f"Modo ESP32 listo · Modelo en flash: {am_disp} · Selecciona y pulsa «CARGAR MODELO EN ESP32» para cambiar."
                )
            return

        if self.inference_engine is None:
            self.kpi_model.set('No disponible')
            self.kpi_activity.set('—')
            self.kpi_confidence.label.setText('CONFIANZA')
            self.kpi_confidence.set('—')
            self.kpi_window.set(f'0/{WINDOW_SAMPLES}')
            self.lbl_infer_status.setText(f'Inferencia B1 no disponible: {self.inference_error or "deshabilitada"}')
            return

        st=self.inference_engine.status()
        buf=st['buffer']
        res=st['last_result']
        self.kpi_model.set(st['model_display'])

        is_svm=(st['model_name']=='svm')
        if res is not None:
            conf_title,conf_text=format_confidence(res)
            self.kpi_activity.set(res.display_label)
            self.kpi_confidence.label.setText(conf_title.upper())
            self.kpi_confidence.set(conf_text)
            self.kpi_window.set(f'{buf.buffered_samples}/{buf.window_samples} · {res.inference_time_ms:.1f} ms')
            extra=f' · Reinicios: {buf.reset_count}' if buf.reset_count else ''
            cadence=''
            if self._b1_last_timing:
                t_info=self._b1_last_timing
                parts=[]
                if t_info.get('first_window_from_start_s') is not None:
                    parts.append(f"1ª vent.: {t_info['first_window_from_start_s']:.2f} s")
                if t_info.get('inter_prediction_display_s') is not None:
                    parts.append(f"Δpred: {t_info['inter_prediction_display_s']:.2f} s")
                if t_info.get('window_to_display_ms') is not None:
                    parts.append(f"pantalla: {t_info['window_to_display_ms']:.1f} ms")
                if parts:cadence=' · '+' · '.join(parts)
            self.lbl_infer_status.setText(
                f"Fuente: {self._inference_source} · Predicciones: {st['predictions_count']} · "
                f"Próxima en {buf.samples_until_next} muestras{extra}{cadence}"
            )
        else:
            self.kpi_confidence.label.setText('MARGEN (SVM OVR)' if is_svm else 'CONFIANZA')
            self.kpi_confidence.set('—')
            self.kpi_window.set(f'{buf.buffered_samples}/{buf.window_samples}')
            if buf.reset_count and buf.last_reset_reason:
                reason_txt=describe_reset_reason(buf.last_reset_reason)
                self.kpi_activity.set('Reacumulando…')
                self.lbl_infer_status.setText(
                    f'Señal interrumpida ({reason_txt}). '
                    f'Reacumulando ventana continua: {buf.buffered_samples}/{buf.window_samples} muestras '
                    f'(reinicios: {buf.reset_count}).'
                )
            elif self.inferring:
                self.kpi_activity.set('Acumulando…')
                self.lbl_infer_status.setText(
                    f'Fuente: {self._inference_source} · Acumulando ventana continua: '
                    f'{buf.buffered_samples}/{buf.window_samples} muestras.'
                )
            else:
                self.kpi_activity.set('En espera')
                self.lbl_infer_status.setText(
                    f"Modelo listo: {st['model_display']} · 200 Hz · ventana {WINDOW_SAMPLES} / avance {STEP_SAMPLES}."
                )

    def _on_start(self):
        if self.phase!='idle' or self.inferring:return
        if not self.server.ready:self._notify('Se requiere ESP32 conectado, BMI270 inicializado y firmware v2.','error');return
        if CAPTURE_HZ not in self.server.device.get('supported_rates',[50]):
            self._notify(f'Actualiza el firmware del ESP32 para adquirir a {CAPTURE_HZ} Hz.','error');return
        goal=self.duration.value()
        self.pending_cfg=dict(sujeto=self.person.currentData(),label=self.activity.currentData(),tipo_prueba=self.kind.currentData(),
            protocol=self.protocol.currentText(),fs_hz=CAPTURE_HZ,range_g=int(self.range.currentText().replace('±','').replace('g','')),
            mode='parallel',useful_target_s=goal,target_samples=math.ceil((goal+4.1)*CAPTURE_HZ)+1)
        self.phase='countdown';self.countdown_deadline=time.monotonic()+3;self._set_busy(True)
        self.countdown.setText('PREPÁRATE · 3');self._notify('Cuenta regresiva: todavía NO se adquieren ni guardan muestras.','warning')

    def _on_stop(self):
        if self.phase=='countdown':
            self.phase='idle';self.pending_cfg=None;self.countdown_deadline=None;self._set_busy(False);self.countdown.setText('Preparación cancelada')
            self._notify('Cancelado antes de adquirir: no se creó un archivo.','info');return
        if self.phase in ('starting','recording'):
            self.server.request_stop();self.phase='draining';self.btn_stop.setEnabled(False)
            self.countdown.setText('DETENIENDO · VACIANDO');self._notify('Conserva alimentación y Wi-Fi hasta confirmar CSV guardado.','warning')

    def _refresh_ip(self):
        self.local_ip=get_local_ip();self.pill_ip.set(f'{self.local_ip} : {self.port}',C['accent'])

    def _poll(self):
        self._tick+=1
        if self.phase=='countdown':
            remaining=self.countdown_deadline-time.monotonic()
            if remaining>0:self.countdown.setText(f'PREPÁRATE · {math.ceil(remaining)}')
            elif self.server.ready:
                self.phase='starting';self.countdown_deadline=None;self.countdown.setText('INICIANDO…')
                self.last_metrics={};self.last_rows=[];self.server.request_start(self.pending_cfg)
                for c in self.curves_acc:c.setData([],[])
            else:self._on_stop();self._notify('Se perdió la conexión durante la preparación.','error')
        while True:
            try:e=self.server.events.get_nowait()
            except queue.Empty:break
            kind=e['kind']
            if kind=='listening':self.pill_status.set(f'Escuchando en puerto {e["port"]}',C['yellow'])
            elif kind=='connected':self.pill_esp.set(f'ESP32 {e["ip"]}',C['green'])
            elif kind=='ready':
                compatible=e['ok'] and CAPTURE_HZ in e['device'].get('supported_rates',[50])
                dev=e['device']
                if dev.get('active_model') and dev.get('active_model')!='none':
                    self._esp_active_model=dict(
                        loaded=True,model=dev.get('active_model'),model_id=dev.get('active_model_id',-1),
                        flash_bytes=dev.get('active_model_bytes',0),crc32=dev.get('active_model_crc32','0x00000000'),
                        free_heap_bytes=dev.get('free_heap_bytes',0),
                    )
                else:
                    self._esp_active_model=None
                self.pill_status.set(f'Sensor listo · {CAPTURE_HZ} Hz' if compatible else 'Actualizar firmware/sensor',C['green'] if compatible else C['red'])
                self._refresh_inference_view()
                if not e['ok']:self._notify('El equipo conectado no confirmó firmware v2 y BMI270 real inicializado.','error')
                elif not compatible:self._notify(f'El firmware conectado todavía no admite {CAPTURE_HZ} Hz.','warning')
            elif kind=='model_load_started':
                self._log_b2_event(dict(
                    event='model_load_started',model=e['model'],size=e['size'],crc32=e['crc32'],
                    utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                ))
            elif kind=='model_loaded':
                info=e['info'];self.esp_uploading=False;self._esp_active_model=info
                self._esp_last_result=None;self._esp_last_reset=None
                self._update_mode_controls();self._refresh_inference_view()
                self._log_b2_event(dict(
                    event='model_loaded',utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),**info
                ))
                m_disp=MODEL_DISPLAY_NAMES.get(info.get('model'),info.get('model','—'))
                self.pill_status.set(f'ESP32 listo · {m_disp}',C['green'])
                self._notify(f"Modelo {m_disp} cargado y verificado en flash del ESP32 ({info.get('flash_bytes',0)/1024.0:.1f} KB, {info.get('load_ms',0)} ms).",'success')
            elif kind=='model_info':
                info=e['info'];self._esp_active_model=info if info.get('loaded') else None
                self._refresh_inference_view()
            elif kind=='model_load_failed':
                self.esp_uploading=False;self._update_mode_controls();self._refresh_inference_view()
                self._log_b2_event(dict(
                    event='model_load_failed',model=e.get('model'),reason=e.get('reason'),
                    utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                ))
                self.pill_status.set('Error de carga ESP32',C['red'])
                self._notify(f"Error cargando {e.get('model')} en ESP32: {e.get('reason')}",'error')
            elif kind=='esp_infer_started':
                info=e['info']
                self._esp_infer_started_mono=time.monotonic()
                self._esp_prev_displayed_mono=None
                self._esp_last_result=None;self._esp_last_reset=None
                self._log_b2_event(dict(
                    event='esp_infer_started',utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),**info
                ))
                m_disp=MODEL_DISPLAY_NAMES.get(info.get('model'),info.get('model','—'))
                self.pill_status.set(f'ESP32 infiriendo · {m_disp}',C['green'])
                self._refresh_inference_view()
                self._notify(f'Inferencia local activa en ESP32 ({m_disp}) sin señal cruda (RF9).','success')
            elif kind=='esp_infer_result':
                res=dict(e['result'])
                self._esp_predictions_count+=1
                self._esp_last_reset=None
                self._esp_resets_count=int(res.get('resets',self._esp_resets_count))
                now_disp=time.monotonic()
                disp_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')
                inter_s=(now_disp-self._esp_prev_displayed_mono) if self._esp_prev_displayed_mono is not None else None
                first_s=(now_disp-self._esp_infer_started_mono) if (res.get('window_in_run')==1 and self._esp_infer_started_mono is not None) else None
                res['displayed_utc']=disp_utc
                res['inter_prediction_display_s']=round(inter_s,4) if inter_s is not None else None
                res['first_window_from_start_s']=round(first_s,4) if first_s is not None else None
                self._esp_last_result=res
                self._refresh_inference_view()
                self.kpi_activity.repaint();self.kpi_confidence.repaint()
                self._esp_prev_displayed_mono=now_disp
                log_entry=dict(event='esp_infer_result',**res);log_entry.pop('rx_mono',None)
                self._log_b2_event(log_entry)
            elif kind=='esp_infer_reset':
                info=e['info']
                self._esp_last_result=None
                self._esp_last_reset=info.get('reason','corte_senal')
                self._esp_resets_count=int(info.get('resets',self._esp_resets_count+1))
                self._esp_prev_displayed_mono=None
                self._log_b2_event(dict(
                    event='esp_infer_reset',utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),**info
                ))
                self._refresh_inference_view()
            elif kind=='esp_infer_stopped':
                info=e.get('info') or dict(reason=e.get('reason','detenido'))
                self._set_esp_inferring(False)
                self._log_b2_event(dict(
                    event='esp_infer_stopped',utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),**info
                ))
                self.pill_status.set('Inferencia ESP32 detenida',C['yellow'])
                self._refresh_inference_view()
                self._notify('Inferencia local en ESP32 detenida.','info')
            elif kind=='created':self.last_path=Path(e['path']);self.lbl_file.setText(e['sid'])
            elif kind=='started':
                if self.phase!='draining':self.phase='recording';self.countdown.setText('● GRABANDO')
                self.pill_status.set('Grabando',C['green'])
            elif kind=='stream_started':
                self._b1_stream_sid=e.get('sid')
                self._b1_stream_proto=e.get('protocol','UDP')
                self._b1_stream_started_mono=time.monotonic()
                self._b1_stream_started_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')
                self._reset_b1_cadence_trackers()
                self._log_b1_event(dict(
                    event='stream_started',
                    session_id=self._b1_stream_sid,
                    model=self.inference_engine.active_model_name if self.inference_engine else None,
                    protocol=self._b1_stream_proto,
                    started_utc=self._b1_stream_started_utc,
                    started_mono_s=round(self._b1_stream_started_mono,6),
                ))
                self.pill_status.set(f'Inferencia B1 · {self._b1_stream_proto}',C['green'])
                self._notify('Flujo B1 activo a 200 Hz (±8 g). Acumulando ventana continua de 2 s.','success')
            elif kind=='stream_draining':
                self.pill_status.set('Deteniendo B1…',C['yellow'])
            elif kind=='stream_finished':
                self._log_b1_event(dict(
                    event='stream_finished',
                    session_id=self._b1_stream_sid,
                    model=self.inference_engine.active_model_name if self.inference_engine else None,
                    received=e.get('received',0),
                    reason=e.get('reason','detenido'),
                    finished_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                ))
                self._finish_inference_stream(e.get('reason','detenido'))
                self._notify(f"Inferencia B1 detenida ({e.get('received',0)} muestras procesadas).",'info')
            elif kind=='draining':self.phase='draining';self.btn_stop.setEnabled(False);self.countdown.setText('VACIANDO MUESTRAS…')
            elif kind=='finished':
                self.last_path=Path(e['path']);self.last_metrics=e['metrics'];self.phase='idle';self._set_busy(False)
                self.countdown.setText('GUARDADO · REVISAR');self.pill_status.set('CSV guardado',C['yellow'])
                self._notify(f"Segmento conservado: {e['metrics']['received']} muestras. Revisa y valida el tiempo útil.",'success');self._refresh_totals()
            elif kind=='disconnected':
                self.pill_esp.set('ESP32 desconectado',C['muted'])
                if self.phase=='countdown':self._on_stop()
                if self.inferring:self._finish_inference_stream('desconexion')
                elif self.inference_engine is not None:
                    self.inference_engine.reset_signal('desconexion',clear_prediction=True)
                self.esp_uploading=False;self.esp_inferring=False;self._esp_active_model=None
                self._esp_last_result=None;self._esp_last_reset=None
                self._update_mode_controls();self._refresh_inference_view()
                self._notify('ESP32 desconectado. Si la señal vuelve, se reacumulará una ventana continua.','warning')
            elif kind=='error':
                self._notify(e['message'],'error')
                if self.phase=='starting' and self.server.current is None:
                    self.phase='idle';self._set_busy(False);self.countdown.setText('Inicio no confirmado')
                if self.inferring and getattr(self.server,'live_stream',None) is None:
                    self._finish_inference_stream('corte_senal')
                if self.esp_inferring and not getattr(self.server,'esp_infer_active',False):
                    self._set_esp_inferring(False);self._refresh_inference_view()
                if self.esp_uploading and getattr(self.server,'pending_upload',None) is None:
                    self.esp_uploading=False;self._update_mode_controls();self._refresh_inference_view()

        if self.esp_inferring:
            esp_snap=getattr(self.server,'esp_plot_snapshot',None)
            if callable(esp_snap) and self._tick%2==0:
                plot_rows=esp_snap()
                if plot_rows:self._plot_acceleration_g(plot_rows)
        elif self.inferring and self.inference_engine is not None:
            drain=getattr(self.server,'drain_stream_samples',None)
            now_mono=time.monotonic()
            samples=drain() if callable(drain) else []
            prev_resets=self.inference_engine.buffer.reset_count
            new_results=[]
            if samples:
                new_results=self.inference_engine.process_samples(samples,rx_monotonic=now_mono)
            else:
                self.inference_engine.check_silence_timeout(now_mono)
            if self.inference_engine.buffer.reset_count>prev_resets:
                self._reset_b1_cadence_trackers()
                self._log_b1_event(dict(
                    event='signal_reset',
                    session_id=self._b1_stream_sid,
                    model=self.inference_engine.active_model_name,
                    reset_count=self.inference_engine.buffer.reset_count,
                    reason=self.inference_engine.buffer.last_reset_reason,
                    utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                ))
            snap_fn=getattr(self.server,'stream_plot_snapshot',None)
            if callable(snap_fn) and self._tick%2==0:
                plot_rows,_=snap_fn()
                if plot_rows:self._plot_acceleration_g(plot_rows)
            self._refresh_inference_view()
            if new_results:
                self.kpi_activity.repaint();self.kpi_confidence.repaint()
                displayed_mono=time.monotonic()
                displayed_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')
                res=new_results[-1]
                wmeta=self.inference_engine.buffer.last_window_meta or {}
                run_id=wmeta.get('run_id')
                win_complete_mono=wmeta.get('window_complete_rx_mono') or displayed_mono
                win_complete_utc=datetime.fromtimestamp(
                    time.time()-(displayed_mono-win_complete_mono),tz=timezone.utc
                ).isoformat(timespec='milliseconds')
                same_run=(self._b1_prev_run_id==run_id and self._b1_prev_displayed_mono is not None)
                inter_disp_s=(displayed_mono-self._b1_prev_displayed_mono) if same_run else None
                inter_comp_s=(win_complete_mono-self._b1_prev_complete_mono) if (same_run and self._b1_prev_complete_mono is not None) else None
                esp32_step_s=(
                    (wmeta['last_t_us']-self._b1_prev_last_t_us)/1e6
                    if same_run and self._b1_prev_last_t_us is not None and 'last_t_us' in wmeta
                    else None
                )
                sample_step=(
                    wmeta['last_sample_id']-self._b1_prev_last_sid
                    if same_run and self._b1_prev_last_sid is not None and 'last_sample_id' in wmeta
                    else None
                )
                first_from_start_s=(
                    (win_complete_mono-self._b1_stream_started_mono)
                    if wmeta.get('window_in_run')==1 and self._b1_stream_started_mono is not None
                    else None
                )
                win_to_disp_ms=(displayed_mono-win_complete_mono)*1000.0
                record=dict(
                    event='prediction',
                    session_id=self._b1_stream_sid,
                    model=res.model_name,
                    display_name=res.display_name,
                    protocol=self._b1_stream_proto,
                    run_id=run_id,
                    window_in_run=wmeta.get('window_in_run'),
                    first_sample_id=wmeta.get('first_sample_id'),
                    last_sample_id=wmeta.get('last_sample_id'),
                    sample_step_from_prev=sample_step,
                    esp32_window_span_s=round(wmeta['esp32_window_span_s'],6) if 'esp32_window_span_s' in wmeta else None,
                    esp32_step_from_prev_s=round(esp32_step_s,6) if esp32_step_s is not None else None,
                    stream_started_utc=self._b1_stream_started_utc,
                    window_complete_utc=win_complete_utc,
                    displayed_utc=displayed_utc,
                    first_window_from_start_s=round(first_from_start_s,4) if first_from_start_s is not None else None,
                    window_to_display_ms=round(win_to_disp_ms,2),
                    inference_time_ms=round(res.inference_time_ms,3),
                    inter_window_complete_s=round(inter_comp_s,4) if inter_comp_s is not None else None,
                    inter_prediction_display_s=round(inter_disp_s,4) if inter_disp_s is not None else None,
                    class_id=res.class_id,
                    label=res.label,
                    confidence=round(res.confidence,6),
                    confidence_type=res.confidence_type,
                    margin=round(res.margin,6),
                    reset_count=self.inference_engine.buffer.reset_count,
                )
                self._b1_last_timing=record
                self._log_b1_event(record)
                self._b1_prev_run_id=run_id;self._b1_prev_displayed_mono=displayed_mono
                self._b1_prev_complete_mono=win_complete_mono
                self._b1_prev_last_t_us=wmeta.get('last_t_us');self._b1_prev_last_sid=wmeta.get('last_sample_id')
                self._refresh_inference_view()
        elif self._tick%3==0:
            seg=self.server.current or self.server.last
            if seg:
                rows,st=seg.snapshot();self.last_rows=rows;self.last_metrics=st
                if rows:
                    self._plot_acceleration_g([(r['t_us'],r['ax'],r['ay'],r['az']) for r in rows])
                self._show_metrics(st,seg)
        if self._tick%30==0:self._refresh_ip()

    def _show_metrics(self,st,seg):
        self.kpi_samples.set(str(st['received']));self.kpi_rate.set(f"{st['observed_hz']:.1f}");self.kpi_blocks.set(str(len({p[0] for p in seg.parts})))
        target=(seg.meta['target_samples']-1)/seg.meta['fs_hz'];ratio=min(1,st['recorded_s']/target)
        self.progress.setValue(int(ratio*1000));self.progress.setFormat(f"Registrado {st['recorded_s']:.1f} / {target:.1f} s")
        useful=seg.meta.get('metrics',{}).get('useful_s',0) if seg.meta['state']=='closed' else 0
        self.duration_label.setText(f"Registrado: {st['recorded_s']:.1f} s · Útil validado: {useful:.1f} s\nCandidato tras recortes y calidad: {st['candidate_s']:.1f} s (requiere revisión)")
        self.lbl_quality.setText(f"Adq. omitidas: {counter(st.get('omitted_samples'))} · Transp. perdidas: {counter(st.get('lost_transport'))}\n"
            f"Duplicados: {st['duplicates']} · Pausas: {st['pauses']} · Máx.: {st['max_pause_ms']:.1f} ms\n"
            f"Jitter: {st['jitter_ms']:.2f} ms · Reintentos: {counter(st.get('ready_retries'))} · Cola: {counter(st.get('queue_dropped'))}")

    def _refresh_totals(self):
        if hasattr(self,'dataset_monitor'):self.dataset_monitor.refresh(force=True)
    def _dataset_updated(self,report):
        self.dataset_progress=report
        present_progress(self.totals_table,self.total_label,report)
    def _dataset_failed(self,message):
        self.total_label.setText('Dataset: lectura pendiente; se muestran los últimos datos disponibles.')
        self.total_label.setToolTip(message)
    def _focus_dataset_person(self):
        row=list(PEOPLE).index(self.person.currentData())
        item=self.totals_table.item(row,0)
        if item:self.totals_table.scrollToItem(item,QtWidgets.QAbstractItemView.PositionAtTop)
    def _review(self):
        dialog=ReviewDialog(self.root,self);dialog.review_saved.connect(self._refresh_totals)
        dialog.exec_();self._refresh_totals()
        if self.server.last:
            m=json.loads((self.server.last.path/'metadata.json').read_text());self.server.last.meta=m

    def closeEvent(self,event):
        if self.phase=='countdown':self._on_stop()
        if self.inferring:
            self._finish_inference_stream('detenido')
        if self.esp_inferring:
            if hasattr(self.server,'request_stop_esp_infer'):self.server.request_stop_esp_infer()
            self.esp_inferring=False
        if self.server.current or self.phase in ('starting','recording','draining'):
            self._on_stop();self._notify('Espera el cierre confirmado antes de salir.','warning');event.ignore();return
        self.timer.stop();self.dataset_monitor.stop();self.server.close();event.accept()


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8080);p.add_argument('--data-dir',type=Path,default=ROOT)
    p.add_argument('--reviewed-dir',type=Path,help='Revisiones independientes; por defecto dataset_revisado junto a sensores.')
    p.add_argument('--smoke-test',action='store_true',help='Abre sin sensor, verifica widgets y termina; no valida hardware.')
    p.add_argument('--verify-models',action='store_true',help='En smoke-test, además carga uno a uno los seis modelos B1 en la GUI.')
    p.add_argument('--screenshot',type=Path);args=p.parse_args();app=build_app();win=CaptureDashboard(args.port,args.data_dir,args.reviewed_dir);win.show()
    if args.smoke_test:
        def finish():
            if args.verify_models:
                if win.inference_engine is None:
                    print(f'ERROR: inferencia B1 no disponible: {win.inference_error}',file=sys.stderr)
                    win.close();app.exit(1);return
                for name in MODEL_NAMES:
                    win.select_inference_model(name)
                    print(f'GUI modelo cargado OK: {name} -> {win.kpi_model.value.text()} ({win.kpi_confidence.label.text()})')
            if args.screenshot:win.grab().save(str(args.screenshot))
            print('GUI smoke test OK; sin validación de hardware.');win.close();app.quit()
        QtCore.QTimer.singleShot(600,finish)
    sys.exit(app.exec_())
if __name__=='__main__':main()
