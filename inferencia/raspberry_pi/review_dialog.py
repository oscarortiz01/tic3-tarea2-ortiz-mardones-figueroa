"""Diálogo de revisión explícita; conserva el flujo de validación existente."""
import csv
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg
from activity_labels import activity_name
from sessions import KINDS, catalog, review_segment, exclusions
from ui_tarea1 import C, field


def seconds(value):return f'{value:.1f} s'
def counter(value):return str(value) if value is not None else 'sin registro'

class ReviewDialog(QtWidgets.QDialog):
    review_saved = QtCore.pyqtSignal()
    def __init__(self,root,parent=None):
        super().__init__(parent);self.root=root;self.setWindowTitle('Revisión de segmentos y tiempo útil');self.resize(1100,760)
        self.setStyleSheet(f'QDialog {{background:{C["bg"]};}}');self.setMinimumSize(900,650)
        lay=QtWidgets.QVBoxLayout(self)
        self.table=QtWidgets.QTableWidget(0,7)
        self.table.setHorizontalHeaderLabels(['Persona / actividad','Tipo / protocolo','Segmento','Registrado','Útil','Revisión','Cierre'])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows);self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers);self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True);self.table.setMaximumHeight(210);lay.addWidget(self.table)
        self.plot=pg.PlotWidget(background=C['card']);self.plot.setLabel('bottom','Tiempo de adquisición (s)');self.plot.setLabel('left','Aceleración (g)')
        self.plot.addLegend();self.curves=[self.plot.plot(pen=pg.mkPen(C[e],width=1.5),name=e.upper()) for e in ('x','y','z')];lay.addWidget(self.plot,1)
        self.info=QtWidgets.QLabel(wordWrap=True);lay.addWidget(self.info)
        form=QtWidgets.QGridLayout();self.head=QtWidgets.QDoubleSpinBox();self.tail=QtWidgets.QDoubleSpinBox()
        for w in (self.head,self.tail):w.setRange(0,600);w.setDecimals(2);w.setValue(2)
        self.exclude=QtWidgets.QLineEdit();self.exclude.setPlaceholderText('Ej.: 8-12; 20.5-23 (segundos)')
        self.note=QtWidgets.QLineEdit();self.note.setPlaceholderText('Incidencias y motivo de exclusión')
        form.addLayout(field('Recorte inicial (s)',self.head),0,0);form.addLayout(field('Recorte final (s)',self.tail),0,1)
        form.addLayout(field('Excluir otros tramos',self.exclude),0,2);form.addLayout(field('Observaciones de revisión',self.note),1,0,1,3);lay.addLayout(form)
        self.confirm=QtWidgets.QCheckBox('Confirmo la persona y actividad; revisé las transiciones y excluí los tramos incorrectos.');lay.addWidget(self.confirm)
        self.message=QtWidgets.QLabel(wordWrap=True);lay.addWidget(self.message)
        row=QtWidgets.QHBoxLayout();self.approve=QtWidgets.QPushButton('VALIDAR TIEMPO ÚTIL');reject=QtWidgets.QPushButton('Descartar del tiempo útil');close=QtWidgets.QPushButton('Cerrar')
        self.approve.clicked.connect(lambda:self.save(True));reject.clicked.connect(lambda:self.save(False));close.clicked.connect(self.accept)
        for w in (self.approve,reject,close):row.addWidget(w)
        lay.addLayout(row);self.table.itemSelectionChanged.connect(self.select);self.refresh()
    def refresh(self):
        self.items=list(reversed(catalog(self.root)));self.table.setRowCount(len(self.items))
        for i,m in enumerate(self.items):
            st=m.get('metrics',{});vals=[f"{m['sujeto']} / {activity_name(m['label'])}",f"{KINDS[m['tipo_prueba']]} / {m['protocol']}",m['session_id'],seconds(st.get('recorded_s',0)),seconds(st.get('useful_s',0)),m['review']['status'],'Confirmado' if m.get('completed') else 'Incompleto']
            for j,v in enumerate(vals):self.table.setItem(i,j,QtWidgets.QTableWidgetItem(str(v)))
        if self.items:self.table.selectRow(0)
    def select(self):
        i=self.table.currentRow()
        if i<0 or i>=len(self.items):return
        m=self.items[i];r=m['review'];self.head.setValue(r['trim_start_s']);self.tail.setValue(r['trim_end_s'])
        self.exclude.setText('; '.join(f'{a}-{b}' for a,b in r.get('excluded_intervals',[])));self.note.setText(r.get('note',''));self.confirm.setChecked(False)
        path=Path(m['_path'])/'data.csv'
        if not path.exists():return
        with path.open() as f:rows=list(csv.DictReader(f))
        for k,c in zip(('ax','ay','az'),self.curves):c.setData([float(x['t_rel_s']) for x in rows],[float(x[k]) for x in rows])
        st=m.get('metrics',{})
        self.info.setText(f"{activity_name(m['label'])} · {m['sujeto']} · {m['protocol']} · {m['fs_hz']} Hz · ±{m['range_g']}g\n"
            f"Registrado {st.get('recorded_s',0):.2f} s · candidato {st.get('candidate_s',0):.2f} s · validado {st.get('useful_s',0):.2f} s · "
            f"pérdidas transmisión {counter(st.get('lost_transport'))} · duplicados {st.get('duplicates',0)} · pausa máx. {st.get('max_pause_ms',0):.1f} ms\n"
            f"Reintentos: {counter(st.get('ready_retries'))} · Omitidas en adquisición: {counter(st.get('omitted_samples'))}")
        self.message.setText('Los datos crudos se conservan. Solo los intervalos continuos aprobados cuentan para los objetivos.')
    def save(self,approved):
        i=self.table.currentRow()
        if i<0:return
        if approved and not self.confirm.isChecked():self.message.setText('Confirma la revisión antes de validar.');return
        path=self.items[i]['_path']
        try:
            review_segment(path,self.head.value(),self.tail.value(),exclusions(self.exclude.text()),approved,self.note.text())
            self.review_saved.emit();self.refresh();self.message.setText('Revisión guardada. Acumulados actualizados; raw.csv permanece intacto.')
        except (ValueError,OSError) as e:self.message.setText(str(e))
