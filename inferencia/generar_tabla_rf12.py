#!/usr/bin/env python3
"""Genera la tabla comparativa final RF12 (CSV, JSON y Markdown) de los seis modelos.

Combina exclusivamente mediciones reales y artefactos verificados:
- Parte A (`Digest_IEEE.pdf` / `consolidacion_seis_20261118_201150`): F1 al azar y F1 por sujeto (media LOSO).
- B1 en Raspberry Pi 5 (`b1_vivo_tic3_red_20261202/resumen_b1_vivo.json` + `rf12_memoria_rpi5.json`):
  tiempo de inferencia real en vivo, RSS de proceso y tamaño de artefactos en disco.
- B2 en ESP32-S3 (`b2_vivo_tic3_red_20261202/b2_esp32_vivo.jsonl` + `manifiesto_binarios_b2.json`):
  tiempo de inferencia real en ESP32, cadencia, flash en `model_slot`, RAM scratch y heap usado.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = (
    ('naive_bayes', 'Naive Bayes'),
    ('random_forest', 'Random Forest'),
    ('svm', 'SVM'),
    ('cnn_gaf', 'CNN sobre GAF'),
    ('lstm', 'LSTM'),
    ('cnn_lstm', 'CNN+LSTM'),
)

# Métricas históricas oficiales de la Tabla II de Digest_IEEE.pdf (Parte A, sin alterar)
PART_A_F1 = {
    'naive_bayes': {'f1_azar_pct': 84.14, 'f1_loso_media_pct': 69.73, 'f1_loso_consolidado_pct': 74.49},
    'random_forest': {'f1_azar_pct': 95.92, 'f1_loso_media_pct': 74.43, 'f1_loso_consolidado_pct': 76.80},
    'svm': {'f1_azar_pct': 85.78, 'f1_loso_media_pct': 66.19, 'f1_loso_consolidado_pct': 71.48},
    'cnn_gaf': {'f1_azar_pct': 59.92, 'f1_loso_media_pct': 77.56, 'f1_loso_consolidado_pct': 83.65},
    'lstm': {'f1_azar_pct': 58.60, 'f1_loso_media_pct': 40.13, 'f1_loso_consolidado_pct': 49.27},
    'cnn_lstm': {'f1_azar_pct': 52.63, 'f1_loso_media_pct': 76.57, 'f1_loso_consolidado_pct': 82.63},
}


def build_rf12_table(out_dir: Path | None = None) -> dict:
    b1_live_path = PROJECT_ROOT / 'inferencia/verificacion/b1_vivo_tic3_red_20261202/resumen_b1_vivo.json'
    rpi_mem_path = PROJECT_ROOT / 'inferencia/verificacion/rf12_memoria_rpi5.json'
    b2_log_path = PROJECT_ROOT / 'inferencia/verificacion/b2_vivo_tic3_red_20261202/b2_esp32_vivo.jsonl'
    b2_man_path = PROJECT_ROOT / 'inferencia/b2_esp32/modelos_bin/manifiesto_binarios_b2.json'

    b1_live = {item['model']: item for item in json.loads(b1_live_path.read_text(encoding='utf-8'))}
    rpi_mem = {item['model']: item for item in json.loads(rpi_mem_path.read_text(encoding='utf-8'))}
    b2_man = {item['model']: item for item in json.loads(b2_man_path.read_text(encoding='utf-8'))['models']}

    b2_events = [
        json.loads(line)
        for line in b2_log_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    loads_by_model = {}
    preds_by_model = {m: [] for m, _ in MODEL_ORDER}
    resets_by_model = {m: 0 for m, _ in MODEL_ORDER}
    for ev in b2_events:
        kind = ev.get('event')
        model = ev.get('model')
        if kind == 'model_loaded' and model:
            loads_by_model[model] = ev
        elif kind == 'esp_infer_result' and model in preds_by_model:
            preds_by_model[model].append(ev)
        elif kind == 'esp_infer_reset' and model in resets_by_model:
            resets_by_model[model] += 1

    rows = []
    pending_models = []
    for key, display in MODEL_ORDER:
        pa = PART_A_F1[key]
        b1 = b1_live[key]
        rm = rpi_mem[key]
        bm = b2_man[key]
        load_ev = loads_by_model.get(key)
        all_preds = preds_by_model[key]
        # Si un modelo tuvo más de una sesión, toma la última sesión completa
        if all_preds:
            last_sid = all_preds[-1].get('sid')
            preds = [p for p in all_preds if p.get('sid') == last_sid]
        else:
            preds = []

        if load_ev and preds:
            inf_vals = [p['inference_ms'] for p in preds]
            deltas = [p['inter_prediction_display_s'] for p in preds if p.get('inter_prediction_display_s') is not None]
            heaps = [p['free_heap_bytes'] for p in preds if p.get('free_heap_bytes') is not None]
            heap_before = load_ev.get('free_heap_bytes', 0)
            heap_during_min = min(heaps) if heaps else None
            heap_used_kb = round((heap_before - heap_during_min) / 1024.0, 2) if heap_before and heap_during_min is not None else None
            esp_tested = True
            esp_inf_mean = round(statistics.mean(inf_vals), 2)
            esp_inf_max = round(max(inf_vals), 2)
            esp_cadence_mean = round(statistics.mean(deltas), 3) if deltas else None
            esp_load_ms = load_ev.get('load_ms')
            esp_preds_n = len(preds)
            esp_stack_hwm_b = min((p.get('stack_hwm_bytes', 0) for p in preds), default=None)
        else:
            pending_models.append(key)
            esp_tested = False
            esp_inf_mean = None
            esp_inf_max = None
            esp_cadence_mean = None
            esp_load_ms = None
            esp_preds_n = 0
            heap_used_kb = None
            heap_during_min = None
            esp_stack_hwm_b = None

        rows.append({
            'model': key,
            'display_name': display,
            'f1_azar_pct': pa['f1_azar_pct'],
            'f1_por_sujeto_media_pct': pa['f1_loso_media_pct'],
            'f1_loso_consolidado_pct': pa['f1_loso_consolidado_pct'],
            'rpi_infer_live_ms': b1['inference_mean_ms'],
            'rpi_cadence_s': b1['inter_pred_steady_mean_s'],
            'rpi_artifact_kb': rm['artifact_kb'],
            'rpi_rss_mb': round(rm['rss_after_infer_kb'] / 1024.0, 1),
            'esp32_tested_live': esp_tested,
            'esp32_preds': esp_preds_n,
            'esp32_load_ms': esp_load_ms,
            'esp32_infer_ms': esp_inf_mean,
            'esp32_infer_max_ms': esp_inf_max,
            'esp32_cadence_s': esp_cadence_mean,
            'esp32_flash_kb': bm['flash_kb'],
            'esp32_scratch_ram_kb': bm['scratch_ram_kb'],
            'esp32_heap_delta_kb': heap_used_kb,
            'esp32_free_heap_min_kb': round(heap_during_min / 1024.0, 1) if heap_during_min is not None else None,
            'esp32_stack_hwm_bytes': esp_stack_hwm_b,
            'esp32_resets': resets_by_model[key],
        })

    dest = out_dir if out_dir is not None else (PROJECT_ROOT / 'inferencia/verificacion/tabla_rf12')
    dest.mkdir(parents=True, exist_ok=True)

    payload = {
        'complete_6_models': len(pending_models) == 0,
        'pending_esp32_models': pending_models,
        'firmware_flash_kb': 831.5,
        'firmware_diram_static_kb': 126.8,
        'model_slot_flash_kb': 1024.0,
        'models': rows,
    }
    (dest / 'tabla_comparativa_rf12.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    with (dest / 'tabla_comparativa_rf12.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        '# Tabla Comparativa Final de los Seis Modelos (RF12)',
        '',
        '| Modelo | F1 al azar (%) | F1 por sujeto media (%) | RPi 5 · Inferencia vivo (ms) | RPi 5 · Disco / RAM RSS | ESP32-S3 · Inferencia vivo (ms) | ESP32-S3 · Cadencia (s) | ESP32-S3 · Flash `.bin` / RAM scratch (Δheap) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in rows:
        esp_inf = f"{r['esp32_infer_ms']:.2f}" if r['esp32_infer_ms'] is not None else 'pendiente'
        esp_cad = f"{r['esp32_cadence_s']:.3f}" if r['esp32_cadence_s'] is not None else 'pendiente'
        esp_ram = (
            f"{r['esp32_flash_kb']:.2f} KB / {r['esp32_scratch_ram_kb']:.2f} KB ({r['esp32_heap_delta_kb']:.1f} KB)"
            if r['esp32_heap_delta_kb'] is not None
            else f"{r['esp32_flash_kb']:.2f} KB / {r['esp32_scratch_ram_kb']:.2f} KB (pendiente)"
        )
        md_lines.append(
            f"| **{r['display_name']}** | {r['f1_azar_pct']:.2f} | {r['f1_por_sujeto_media_pct']:.2f} | "
            f"{r['rpi_infer_live_ms']:.2f} | {r['rpi_artifact_kb']:.1f} KB / {r['rpi_rss_mb']:.1f} MB | "
            f"{esp_inf} | {esp_cad} | {esp_ram} |"
        )
    md_lines.append('')
    md_lines.append(
        '- *Firmware ESP32-S3 base:* `831,5 KB` flash (`factory`), `126,8 KB` DIRAM estática (`38,0 %`), partición `model_slot` dedicada de `1.024 KB`.'
    )
    if pending_models:
        md_lines.append(f'- *Pendiente de prueba física en ESP32-S3:* `{", ".join(pending_models)}`.')
    (dest / 'tabla_comparativa_rf12.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    return payload


if __name__ == '__main__':
    res = build_rf12_table()
    print((PROJECT_ROOT / 'inferencia/verificacion/tabla_rf12/tabla_comparativa_rf12.md').read_text(encoding='utf-8'))
