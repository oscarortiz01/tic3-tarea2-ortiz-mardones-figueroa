#!/usr/bin/env python3
"""Close a technical review in independent copies; never edit captured files."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'inferencia/raspberry_pi'))
from sessions import ACTIVITIES, FIELDS, PEOPLE, RAW_FIELDS, assess, atomic_json, iter_valid_windows

POLICY = dict(version=1, protocol='UDP', fs_hz=200, range_g=8,
              preventive_range_fraction=0.98, window_samples=400, step_samples=200,
              interval_min_us=2500, interval_max_us=7500,
              target_useful_s_per_activity=180)
PARTIAL_POLICY = dict(POLICY, version=2, partial_recovery='verified_received_samples_v1')


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def snapshot(root):
    return {str(p.relative_to(root)): sha256(p) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def write_csv(path, fields, rows):
    with Path(path).open('w', newline='', encoding='utf8') as dest:
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def iter_reviewed_windows(root=PROJECT/'dataset_revisado', subjects=None):
    """Load approved windows by subject, session and continuous span; no training."""
    root = Path(root)
    selected = list(subjects) if subjects is not None else sorted(
        p.name for p in root.glob('S[0-9][0-9]') if (p/'revision.json').is_file())
    for subject in selected:
        if subject not in PEOPLE:
            raise ValueError('Persona desconocida.')
        path = root/subject
        manifest = json.loads((path/'revision.json').read_text())
        if manifest['status'] != 'closed' or manifest['subject'] != subject or manifest['policy'] not in (POLICY,PARTIAL_POLICY):
            raise ValueError(f'Revisión incompatible: {subject}')
        if any(sha256(path/name) != digest for name, digest in manifest['reviewed_sha256'].items()):
            raise ValueError(f'La copia revisada cambió: {subject}')
        yield from iter_valid_windows(path, kind='dataset', size=400, step=200)


def close_review(source_root, reviewed_root, subject, recovery_evidence=None, require_complete=False):
    source_root, reviewed_root = Path(source_root).resolve(), Path(reviewed_root).resolve()
    recovery_evidence = recovery_evidence or {}
    policy = PARTIAL_POLICY if recovery_evidence else POLICY
    if subject not in PEOPLE:
        raise ValueError('Persona desconocida.')
    if reviewed_root.is_relative_to(source_root) or source_root.is_relative_to(reviewed_root):
        raise ValueError('Los originales y las copias revisadas deben estar en carpetas separadas.')
    sources = []
    for path in sorted((source_root/'dataset').glob('*/metadata.json')):
        meta = json.loads(path.read_text())
        if meta.get('sujeto') != subject:
            continue
        sid = meta['session_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', sid) or sid != path.parent.name:
            raise ValueError('Identificador de sesión inválido.')
        if (meta.get('source'), meta.get('tipo_prueba'), meta.get('state'), meta.get('completed')) != ('sensor_real', 'dataset', 'closed', True):
            raise ValueError(f'Sesión sin cierre real confirmado: {sid}')
        ds = meta.get('device_summary') or {}
        if ((ds.get('transport_ok') is not True and sid not in recovery_evidence)
                or (meta['protocol'], meta['fs_hz'], meta['range_g'], meta['mode']) != ('UDP', 200, 8, 'parallel')):
            raise ValueError(f'Parámetros o cierre incompatibles: {sid}')
        if meta['label'] not in ACTIVITIES:
            raise ValueError(f'Actividad desconocida: {sid}')
        sources.append((path.parent, meta))
    if not sources:
        raise ValueError(f'No hay capturas definitivas de {subject}.')
    if set(recovery_evidence)-{meta['session_id'] for _,meta in sources}:
        raise ValueError('Evidencia de recuperación sin sesión de esa persona.')
    hashes = {str(p.relative_to(source_root)): sha256(p)
              for folder, _ in sources for p in sorted(folder.iterdir()) if p.is_file()}
    final = reviewed_root/subject
    if final.exists():
        previous = json.loads((final/'revision.json').read_text())
        if (previous['original_sha256'] != hashes or previous['policy'] != policy
                or previous.get('recovery_evidence',{}) != recovery_evidence):
            raise ValueError('Ya existe una revisión distinta; use otra carpeta de salida para conservarla.')
        if any(sha256(final/name) != digest for name, digest in previous['reviewed_sha256'].items()):
            raise ValueError('La copia revisada existente cambió; no se sobrescribe.')
        return previous
    reviewed_root.parent.mkdir(parents=True, exist_ok=True)
    reviewed_at = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix='.revision_dataset_', dir=reviewed_root.parent) as tmp:
        stage = Path(tmp)/subject
        stage.mkdir()
        session_reports, range_exclusions = [], []
        for folder, original in sources:
            meta = copy.deepcopy(original)
            sid = meta['session_id']
            with (folder/'raw.csv').open() as source:
                rows = list(csv.DictReader(source))
            rows.sort(key=lambda row: int(row['sample_id']))
            if not rows or len({row['sample_id'] for row in rows}) != len(rows):
                raise ValueError(f'Sesión vacía o identificadores duplicados: {sid}')
            for row in rows:
                if (row['sujeto'], row['session_id'], row['segment_id'], row['label'], row['protocol'], row['fs_hz'], row['range_g'], row['mode'], row['source']) != (subject, sid, sid, meta['label'], 'UDP', '200', '8', 'parallel', 'sensor_real'):
                    raise ValueError(f'Etiquetas o parámetros inconsistentes: {sid}')
                if not all(math.isfinite(float(row[k])) for k in ('ax', 'ay', 'az')):
                    raise ValueError(f'Aceleraciones no finitas: {sid}')
            if any(int(b['t_us']) <= int(a['t_us']) for a, b in zip(rows, rows[1:])):
                raise ValueError(f'Timestamps no crecientes: {sid}')
            _, original_metrics = assess(rows, original)
            ds = meta['device_summary']
            counts = [ds.get(k) for k in ('samples_sent', 'acquired', 'attempted', 'queue_dropped')]
            if any(type(n) is not int or n < 0 for n in counts):
                raise ValueError(f'Contadores de cierre inválidos: {sid}')
            if not len(rows) <= ds['samples_sent'] <= ds['acquired'] <= ds['attempted'] <= meta['target_samples']:
                raise ValueError(f'Contadores de muestras inconsistentes: {sid}')
            if (ds['acquired']-ds['queue_dropped'] < ds['samples_sent']
                    or (ds.get('transport_ok') is True and ds['acquired']-ds['queue_dropped'] != ds['samples_sent'])):
                raise ValueError(f'La transmisión confirmada no cuadra con la adquisición: {sid}')
            for key, value in original['metrics'].items():
                actual = original_metrics[key]
                if isinstance(value, (int, float)):
                    same = math.isclose(actual, value, rel_tol=1e-9, abs_tol=1e-7)
                else:
                    same = actual == value
                if not same:
                    raise ValueError(f'Métricas inconsistentes: {sid}/{key}')
            meta['original_review'] = copy.deepcopy(meta['review'])
            evidence = recovery_evidence.get(sid)
            if evidence:
                meta['original_metrics'] = copy.deepcopy(original['metrics'])
                if ds.get('transport_ok') is not False or not isinstance(evidence,dict) or not evidence.get('basis'):
                    raise ValueError('La recuperación parcial requiere fallo original y evidencia explícita.')
                for name in ('trim_start_s','trim_end_s'):
                    if name in evidence:
                        value=evidence[name]
                        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or not evidence.get('activity_continued_until_failure'):
                            raise ValueError('Ajuste de recorte sin evidencia de la actividad.')
                        meta['review'][name]=value
                meta['partial_recovery'] = dict(version=1,status='verified_received_samples',session_id=sid,
                    original_transport_ok=False,raw_sha256=hashes[str((folder/'raw.csv').relative_to(source_root))],
                    received_samples=len(rows),first_sample_id=int(rows[0]['sample_id']),last_sample_id=int(rows[-1]['sample_id']),
                    first_received_us=int(rows[0]['t_us']),last_received_us=int(rows[-1]['t_us']),evidence=evidence,
                    not_received_samples_not_reconstructed=True)
            meta['review'].update(status='approved', reviewed_at=reviewed_at,
                scope='technical_review_authorized_by_user',
                note='Identidad y actividades según el registro y el usuario. Auditoría de integridad, tiempos y rango; se conservan recortes y exclusiones declarados. Sin interpolar huecos ni valores recortados.')
            if evidence:
                meta['review']['note'] += ' Recuperación parcial y ajuste de recorte según la evidencia explícita adjunta; el fallo de transporte se conserva.'
            meta['provenance'] = dict(original_session=f'dataset/{sid}',
                original_sha256={p.name: hashes[str(p.relative_to(source_root))] for p in folder.iterdir() if p.is_file()},
                review_policy=policy)
            annotated, metrics = assess(rows, meta)
            meta['metrics'] = metrics
            target = stage/'dataset'/sid
            target.mkdir(parents=True)
            shutil.copy2(folder/'raw.csv', target/'raw.csv')
            if (folder/'eventos.jsonl').exists():
                shutil.copy2(folder/'eventos.jsonl', target/'eventos.jsonl')
            with (target/'eventos.jsonl').open('a', encoding='utf8') as log:
                log.write(json.dumps(dict(event='technical_review_in_derived_copy', time=reviewed_at,
                    policy=policy, original_session=f'dataset/{sid}',partial_recovery=meta.get('partial_recovery')), ensure_ascii=False)+'\n')
            write_csv(target/'data.csv', FIELDS, annotated)
            atomic_json(target/'metadata.json', meta)
            flagged = exact = accepted = 0
            spans = Counter()
            for raw, row in zip(rows, annotated):
                # Physical observations and original timestamps are never replaced.
                if any(str(raw[k]) != str(row[k]) for k in RAW_FIELDS if k != 't_rel_s'):
                    raise ValueError('Una observación física cambió en la copia revisada.')
                peak = max(abs(float(row[k])) for k in ('ax', 'ay', 'az'))
                if peak >= 7.84:
                    clipped = math.isclose(peak, 8, abs_tol=1e-8)
                    flagged += 1
                    exact += clipped
                    if row['useful_validated'] or row['useful_candidate']:
                        raise ValueError('Una muestra de rango fue aceptada por error.')
                    range_exclusions.append(dict(session_id=sid, label=meta['label'],
                        sample_id=row['sample_id'], t_rel_s=row['t_rel_s'],
                        ax=row['ax'], ay=row['ay'], az=row['az'],
                        classification='recorte_en_fondo_de_escala' if clipped else 'umbral_preventivo_98pct',
                        treatment='Excluir muestra y toda ventana que la atraviese; sin interpolación.'))
                if row['useful_validated']:
                    accepted += 1
                    spans[row['valid_span_id']] += 1
            session_reports.append(dict(session_id=sid, label=meta['label'], metrics=metrics,
                accepted_rows=accepted, range_excluded_rows=flagged, exact_fullscale_rows=exact,
                excluded_rows=len(rows)-accepted,continuous_spans=len(spans),
                original_transport_ok=ds.get('transport_ok'),partial_recovery=meta.get('partial_recovery'),
                trim_start_s=meta['review']['trim_start_s'],trim_end_s=meta['review']['trim_end_s'],
                acquired_not_sent=ds['acquired']-ds['queue_dropped']-ds['samples_sent'],
                windows=sum(1+(n-400)//200 for n in spans.values() if n >= 400)))
        index = []
        for meta, window in iter_valid_windows(stage, kind='dataset', size=400, step=200):
            if len(window) != 400 or len({row['valid_span_id'] for row in window}) != 1:
                raise ValueError('Ventana inválida.')
            for a, b in zip(window, window[1:]):
                if int(b['sample_id']) != int(a['sample_id'])+1 or not 2500 <= int(b['t_us'])-int(a['t_us']) <= 7500:
                    raise ValueError('Una ventana atraviesa una discontinuidad.')
            if any(max(abs(float(row[k])) for k in ('ax', 'ay', 'az')) >= 7.84 for row in window):
                raise ValueError('Una ventana atraviesa un recorte.')
            index.append(dict(subject=subject, label=meta['label'], session_id=meta['session_id'],
                span_id=window[0]['valid_span_id'], data_path=f"dataset/{meta['session_id']}/data.csv",
                first_sample_id=window[0]['sample_id'], last_sample_id=window[-1]['sample_id'],
                t_start_us=window[0]['t_us'], t_end_us=window[-1]['t_us'], samples=400))
        if len(index) != sum(s['windows'] for s in session_reports):
            raise ValueError('El índice de ventanas no coincide con las sesiones revisadas.')
        activities = []
        for activity in ACTIVITIES:
            selected = [s for s in session_reports if s['label'] == activity]
            seconds = sum(s['metrics']['useful_s'] for s in selected)
            activities.append(dict(activity=activity, segments=len(selected), useful_s=seconds,
                recorded_s=sum(s['metrics']['recorded_s'] for s in selected),candidate_s=sum(s['metrics']['candidate_s'] for s in selected),
                missing_s=max(0,180-seconds),excluded_rows=sum(s['excluded_rows'] for s in selected),
                target_s=180, target_met=seconds >= 180,
                accepted_rows=sum(s['accepted_rows'] for s in selected),
                windows=sum(s['windows'] for s in selected),
                range_excluded_rows=sum(s['range_excluded_rows'] for s in selected),
                exact_fullscale_rows=sum(s['exact_fullscale_rows'] for s in selected),
                omitted_acquisition=sum(s['metrics']['omitted_samples'] or 0 for s in selected),
                lost_transport=sum(s['metrics']['lost_transport'] or 0 for s in selected)))
        if require_complete and not all(a['target_met'] for a in activities):
            raise ValueError('Faltante aprovechable: '+json.dumps({a['activity']:a['missing_s'] for a in activities if not a['target_met']}))
        write_csv(stage/'resumen.csv', list(activities[0]), activities)
        write_csv(stage/'exclusiones_rango.csv', ['session_id','label','sample_id','t_rel_s','ax','ay','az','classification','treatment'], range_exclusions)
        write_csv(stage/'ventanas.csv', ['subject','label','session_id','span_id','data_path','first_sample_id','last_sample_id','t_start_us','t_end_us','samples'], index)
        summary = ['# Revisión técnica cerrada — '+PEOPLE[subject], '',
            'Copias revisadas a 200 Hz, ±8 g y UDP. Los originales permanecen intactos.', '',
            '| Actividad | Segmentos | Segundos aprovechables | Ventanas de 400 muestras |',
            '|---|---:|---:|---:|']
        summary += [f"| {a['activity']} | {a['segments']} | {a['useful_s']:.6f} | {a['windows']} |" for a in activities]
        summary += ['', 'Se excluyen valores con cualquier eje ≥7,84 g en valor absoluto, incluidos los recortes en ±8 g. Se conservan los recortes y exclusiones originales salvo ajustes explícitamente justificados en la evidencia de recuperación parcial.',
            'Las ventanas conservan sujeto y sesión, no cruzan muestras excluidas, pérdidas o intervalos fuera de 2,5–7,5 ms. No se interpola ni se reconstruye el pico perdido.',
            'El tiempo aprovechable suma intervalos válidos; las ventanas se solapan y su duración no se suma para acreditar tiempo adicional.',
            'Identidad y actividad se apoyan en los registros y confirmación del usuario. La revisión técnica no afirma una observación presencial de toda la ejecución.',
            'Los metadatos originales pueden seguir pendientes: la aprobación técnica y los CSV utilizables están en esta copia. No usar los CSV crudos completos como entrada directa de entrenamiento.', '']
        if recovery_evidence:
            summary += ['## Recuperaciones parciales verificadas','',
                'El resumen, transport_ok=false, eventos y datos originales se conservan. Solo se acreditan observaciones realmente recibidas y continuas; no se reconstruyen muestras faltantes. Los ajustes de recorte se documentan por sesión.','']
            for s in session_reports:
                if s['partial_recovery']:
                    summary += [f"- {s['session_id']}: registrado {s['metrics']['recorded_s']:.6f} s; aprobado {s['metrics']['useful_s']:.6f} s; recortes {s['trim_start_s']}/{s['trim_end_s']} s. Evidencia: {s['partial_recovery']['evidence']}"]
        (stage/'RESUMEN.md').write_text('\n'.join(summary), encoding='utf8')
        if any(sha256(source_root/name) != digest for name, digest in hashes.items()):
            raise ValueError('Un original cambió durante la revisión; no se publica la copia.')
        report = dict(status='closed', subject=subject, person=PEOPLE[subject], reviewed_at=reviewed_at,
            scope='technical_review_authorized_by_user', policy=policy,
            dataset_complete=all(a['target_met'] for a in activities), activities=activities,
            sessions=session_reports, windows=len(index), original_sha256=hashes,
            reviewed_sha256=snapshot(stage), original_files_modified=False,recovery_evidence=recovery_evidence)
        report['classification_inputs']=['ax','ay','az']
        report['gyroscope_used_for_classification']=False
        atomic_json(stage/'revision.json', report)
        reviewed_root.mkdir(parents=True, exist_ok=True)
        os.rename(stage, final)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', required=True, choices=list(PEOPLE))
    parser.add_argument('--source-root', type=Path, default=PROJECT/'sensores')
    parser.add_argument('--reviewed-root', type=Path, default=PROJECT/'dataset_revisado')
    parser.add_argument('--recovery-evidence',type=Path,help='Evidencia por sesión; solo modifica copias revisadas.')
    parser.add_argument('--require-complete',action='store_true',help='No publicar revisión si falta tiempo de alguna actividad.')
    args = parser.parse_args()
    target = args.reviewed_root.resolve()
    if not target.is_relative_to(PROJECT) or target.is_relative_to(PROJECT/'sensores'):
        parser.error('La salida debe estar dentro de proyecto_captura y fuera de sensores.')
    try:
        evidence=json.loads(args.recovery_evidence.read_text()) if args.recovery_evidence else None
        report = close_review(args.source_root, target, args.subject,evidence,args.require_complete)
    except (ValueError, OSError) as error:
        parser.exit(1, str(error)+'\n')
    print(json.dumps({k:report[k] for k in ('status','subject','dataset_complete','activities','windows','original_files_modified')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
