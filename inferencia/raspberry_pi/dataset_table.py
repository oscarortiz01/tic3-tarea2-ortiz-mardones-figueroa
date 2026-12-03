"""Presentación Qt del avance; no abre archivos ni calcula revisiones."""
from PyQt5 import QtWidgets, QtGui
from PyQt5.QtCore import Qt

from activity_labels import activity_name
from sessions import PEOPLE, ACTIVITIES

COMPLETE_GREEN = '#174d32'


def create_dataset_table():
    table = QtWidgets.QTableWidget(0, 1 + len(ACTIVITIES))
    table.setHorizontalHeaderLabels(['Persona'] + [activity_name(a) for a in ACTIVITIES])
    table.verticalHeader().hide()
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
    table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
    table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
    table.setFocusPolicy(Qt.NoFocus)
    table.verticalHeader().setMinimumSectionSize(22)
    table.horizontalHeader().setMinimumSectionSize(60)
    table.setFixedHeight(98)
    return table


def present_progress(table, label, report):
    table.setRowCount(len(PEOPLE))
    grouped = {(row.subject,row.activity): row for row in report.activities}
    for i, subject in enumerate(PEOPLE):
        rows = [grouped[(subject,activity)] for activity in ACTIVITIES]
        complete = all(row.completed for row in rows)
        person = subject + ' — ' + PEOPLE[subject].split(' — ')[0]
        values = [person] + ['✓ 3 min' if row.completed else 'Pendiente' for row in rows]
        for j, value in enumerate(values):
            approved = complete if j==0 else rows[j-1].completed
            item = QtWidgets.QTableWidgetItem(value)
            detail = 'Todas las actividades' if j==0 else activity_name(ACTIVITIES[j-1])
            item.setToolTip(f'{person} · {detail}: ' + ('Completado · 3 minutos aprobados.' if approved else 'Pendiente: revisión pendiente o tiempo aprobado insuficiente.'))
            if j:item.setTextAlignment(Qt.AlignCenter)
            if approved:
                item.setBackground(QtGui.QBrush(QtGui.QColor(COMPLETE_GREEN)))
                item.setForeground(QtGui.QBrush(QtGui.QColor('#ffffff')))
                font=item.font();font.setBold(True);item.setFont(font)
            table.setItem(i, j, item)
        table.setRowHeight(i, 22)
    label.setText('Incidencia de lectura del dataset: ver detalle.' if report.issues else '')
    label.setToolTip('\n'.join(report.issues))
    label.setVisible(bool(report.issues))
