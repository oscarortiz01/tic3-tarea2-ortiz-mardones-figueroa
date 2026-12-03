#!/usr/bin/env python3
"""Resume tiempos y cadencia de inferencia en vivo B1 desde registros/b1_tiempos_vivo.jsonl."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

MODEL_ORDER = ('naive_bayes', 'random_forest', 'svm', 'cnn_gaf', 'lstm', 'cnn_lstm')


def summarize(log_path: Path) -> dict:
    by_model = defaultdict(list)
    resets_by_model = defaultdict(int)
    if log_path.is_file():
        for line in log_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            kind = ev.get('event')
            model = ev.get('model')
            if kind == 'prediction' and model:
                by_model[model].append(ev)
            elif kind == 'signal_reset' and model:
                resets_by_model[model] += 1

    summary = {}
    for model in MODEL_ORDER:
        preds = by_model.get(model, [])
        if not preds:
            summary[model] = {'tested': False}
            continue
        # Usa la sesión más reciente del modelo
        last_sid = preds[-1].get('session_id')
        session_preds = [p for p in preds if p.get('session_id') == last_sid]
        first = next((p for p in session_preds if p.get('window_in_run') == 1), session_preds[0])
        deltas = [
            p['inter_prediction_display_s']
            for p in session_preds
            if p.get('inter_prediction_display_s') is not None
        ]
        win_to_disp = [
            p['window_to_display_ms']
            for p in session_preds
            if p.get('window_to_display_ms') is not None
        ]
        inf_ms = [p['inference_time_ms'] for p in session_preds if p.get('inference_time_ms') is not None]
        mean_delta = statistics.mean(deltas) if deltas else None
        keeps_1hz = bool(deltas) and all(0.75 <= d <= 1.25 for d in deltas) and (0.90 <= mean_delta <= 1.10)
        summary[model] = {
            'tested': True,
            'session_id': last_sid,
            'protocol': first.get('protocol'),
            'predictions': len(session_preds),
            'first_window_complete_utc': first.get('window_complete_utc'),
            'first_displayed_utc': first.get('displayed_utc'),
            'first_window_from_start_s': first.get('first_window_from_start_s'),
            'first_window_to_display_ms': first.get('window_to_display_ms'),
            'window_to_display_mean_ms': round(statistics.mean(win_to_disp), 2) if win_to_disp else None,
            'inference_mean_ms': round(statistics.mean(inf_ms), 2) if inf_ms else None,
            'inter_pred_count': len(deltas),
            'inter_pred_mean_s': round(mean_delta, 4) if mean_delta is not None else None,
            'inter_pred_min_s': round(min(deltas), 4) if deltas else None,
            'inter_pred_max_s': round(max(deltas), 4) if deltas else None,
            'resets': resets_by_model.get(model, 0),
            'keeps_1hz': keeps_1hz,
        }
    return summary


def main() -> int:
    default_log = Path(__file__).resolve().parents[1] / 'registros/b1_tiempos_vivo.jsonl'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', nargs='?', type=Path, default=default_log)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    data = summarize(args.log)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print(f"Registro: {args.log}")
    print(f"{'Modelo':14s} | {'N':3s} | {'1ª vent(s)':10s} | {'Vent->Pant(ms)':14s} | {'Δpred media/min/max (s)':25s} | {'1 pred/s':8s}")
    print('-' * 90)
    for m in MODEL_ORDER:
        item = data[m]
        if not item['tested']:
            print(f"{m:14s} |  —  | pendiente  | pendiente      | pendiente                 | pendiente")
            continue
        fw = f"{item['first_window_from_start_s']:.2f}" if item['first_window_from_start_s'] is not None else '—'
        wd = f"{item['window_to_display_mean_ms']:.1f}" if item['window_to_display_mean_ms'] is not None else '—'
        if item['inter_pred_mean_s'] is not None:
            dp = f"{item['inter_pred_mean_s']:.3f} ({item['inter_pred_min_s']:.2f}–{item['inter_pred_max_s']:.2f})"
        else:
            dp = '—'
        ok = 'SI' if item['keeps_1hz'] else 'NO'
        print(f"{m:14s} | {item['predictions']:3d} | {fw:10s} | {wd:14s} | {dp:25s} | {ok:8s}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
