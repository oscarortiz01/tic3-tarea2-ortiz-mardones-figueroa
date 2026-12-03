#!/usr/bin/env python3
"""Compare timing summaries and CSVs without editing or validating captures."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'inferencia/raspberry_pi'))
from timing_diagnostics import valid_timing_diagnostics


def analyze_session(path):
    path = Path(path)
    meta = json.loads((path/'metadata.json').read_text())
    with (path/'raw.csv').open() as source:
        rows = sorted(csv.DictReader(source), key=lambda r: int(r['sample_id']))
    summary = meta.get('device_summary') or {}
    fs_hz = meta['fs_hz']
    period = 1_000_000/fs_hz
    intervals = [int(b['t_us'])-int(a['t_us']) for a, b in zip(rows, rows[1:])]
    counts = [int(b['sample_id'])-int(a['sample_id']) for a, b in zip(rows, rows[1:])]
    gaps = [dict(after_id=int(a['sample_id']), before_id=int(b['sample_id']))
            for a, b in zip(rows, rows[1:]) if int(b['sample_id']) != int(a['sample_id'])+1]
    diag = summary.get('timing_diagnostics')
    if diag is not None and not valid_timing_diagnostics(diag, fs_hz, meta['target_samples'], summary):
        raise ValueError(f'{path}: diagnóstico temporal inválido')
    result = dict(
        session_id=meta['session_id'], sujeto=meta['sujeto'], label=meta['label'],
        source=meta['source'], fs_hz=fs_hz, protocol=meta['protocol'],
        completed=meta.get('completed', False), finish_reason=meta.get('finish_reason'),
        received=len(rows), metrics=meta.get('metrics', {}),
        diagnostics_available=diag is not None,
        csv_intervals=dict(count=len(intervals),
            min_us=min(intervals, default=None), max_us=max(intervals, default=None),
            median_us=statistics.median(intervals) if intervals else None,
            short=sum(t < period*.5 for t in intervals),
            long=sum(t > period*1.5 for t in intervals),
            nonconsecutive_ids=sum(n != 1 for n in counts), id_gaps=gaps),
        timing_diagnostics=diag,
        notes=[
            'Las duraciones del ESP32 incluyen interrupciones y desplanificación; no equivalen solo a tiempo del bus I2C.',
            'Las esperas registradas son las solicitadas; su duración real puede ser mayor.',
            'Los máximos agregados pueden corresponder a intentos distintos; la traza permite relacionarlos.',
            'La traza es acotada; trace_overflow informa anomalías adicionales no detalladas.',
            'Este análisis conserva timestamps, etiquetas, criterios de continuidad y revisión de la captura.',
        ],
    )
    if diag is not None:
        result['averages_us'] = dict(
            schedule_late=diag['schedule_late_total_us']/diag['slots_polled'] if diag['slots_polled'] else 0,
            read_call=diag['read_call_total_us']/diag['reads'] if diag['reads'] else 0,
            poll=diag['poll_total_us']/diag['slots_polled'] if diag['slots_polled'] else 0,
        )
        if summary.get('queue_dropped') == 0 and meta.get('metrics', {}).get('lost_transport') == 0:
            result['firmware_intervals_match_csv'] = (
                diag['interval_count'] == len(intervals) and
                diag['interval_short'] == result['csv_intervals']['short'] and
                diag['interval_long'] == result['csv_intervals']['long'] and
                diag['interval_id_gaps'] == len(gaps) and
                (not intervals or (diag['interval_min_us'] == min(intervals) and
                                   diag['interval_max_us'] == max(intervals)))
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='+', type=Path, help='Carpetas con metadata.json y raw.csv; admite firmware anterior.')
    parser.add_argument('--output', type=Path, help='JSON de análisis dentro de proyecto_captura, fuera de las capturas.')
    args = parser.parse_args()
    reports = [analyze_session(p) for p in args.sessions]
    text = json.dumps(dict(sessions=reports, changes_to_captures='none'), ensure_ascii=False, indent=2)+'\n'
    if args.output:
        target = args.output.resolve()
        if not target.is_relative_to(PROJECT) or target.is_relative_to(PROJECT/'sensores') or any(target.is_relative_to(p.resolve()) for p in args.sessions):
            parser.error('La salida debe estar en proyecto_captura y fuera de las carpetas de captura.')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
