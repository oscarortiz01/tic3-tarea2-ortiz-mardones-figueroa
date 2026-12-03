"""Informe medido sin ventanas entre sesiones; no elige protocolo sin evidencia."""
import csv, json, math, statistics
from collections import defaultdict
from pathlib import Path
from sessions import ROOT, PEOPLE, ACTIVITIES, catalog, atomic_json
from activity_labels import activity_name


def build_report(root=ROOT):
    root=Path(root);all_m=[m for m in catalog(root) if m['tipo_prueba']=='comparacion']
    groups=defaultdict(list)
    # Group by recorded acquisition parameters. Legacy free-text conditions
    # remain in their original metadata but are not an analysis dependency.
    for m in all_m:
        key=(m['sujeto'],m['fs_hz'],m['range_g'],m['mode'])
        groups[key].append(m)
    text=['COMPARACIÓN TCP/UDP · DATOS MEDIDOS',
          'Objetivo: ≥30 s útiles por actividad y protocolo, misma persona y parámetros de adquisición.',
          'Agrupación por persona, frecuencia, rango y modo. Las condiciones experimentales no se verifican automáticamente.',
          'Registrado y útil se suman por segmento; las pausas entre grabaciones NO se miden como pausas del sensor.',
          'Omisiones de adquisición: intentos menos adquiridas. Descartes de cola: adquiridas que no entraron a transmisión.',
          'Pérdidas de transmisión: enviadas menos recibidas, con porcentaje sobre las enviadas. Pérdidas totales: intentos menos recibidas.',
          'Reintentos: lecturas adicionales de data-ready; omitidas: intentos sin muestra adquirida. Los reintentos no son pérdidas.',
          'Frecuencia: suma de intervalos recibidos / suma de sus duraciones, sin unir sesiones.',
          'Calidad de captura se mide sobre cada segmento completo, incluidos márgenes; duración útil requiere revisión.',
          'Pausa: intervalo >1.5 veces el período configurado. Jitter: desviación de intervalos consecutivos entre 0.5 y 1.5 períodos.', '']
    output=[];recommendations=[]
    if not groups:text+=['Todavía no hay capturas reales de comparación. No corresponde recomendar un protocolo.']
    for key,items in groups.items():
        subject,fs,rng,mode=key;text += [f'{PEOPLE[subject]} · {fs} Hz · ±{rng}g · {mode}']
        approved=[m for m in items if m['review']['status']=='approved' and m.get('completed') and m['source']=='sensor_real' and m.get('device_summary',{}).get('transport_ok')]
        pending=len(items)-len(approved)
        protocol_stats={}
        for proto in ('TCP','UDP'):
            protocol_stats[proto]={}
            for activity in (*ACTIVITIES[:4],'TOTAL'):
                selected=[m for m in approved if m['protocol']==proto and (activity=='TOTAL' or m['label']==activity) and m['label']!='quieto']
                st=dict(persona=subject,fs_hz=fs,range_g=rng,mode=mode,protocol=proto,actividad=activity,
                    segmentos=len(selected),registrado_s=0.,util_s=0.,recibidas=0,intentos=0,adquiridas=0,enviadas=0,perdidas=0,perdidas_transporte=0,
                    duplicados=0,reordenados=0,pausas=0,pausa_max_ms=0.,cola_descartadas=0,errores_sensor=0,
                    plazo_incumplido=0,frecuencia_hz=0.,jitter_ms=0.,reintentos=None,omitidas_adquisicion=0,segmentos_con_reintentos=0)
                span=0.;intervals_n=0;deltas=[]
                for m in selected:
                    q=m['metrics'];ds=m['device_summary']
                    for to,fr in [('registrado_s','recorded_s'),('util_s','useful_s'),('recibidas','received'),('perdidas','lost_total'),('perdidas_transporte','lost_transport'),('duplicados','duplicates'),('reordenados','reordered'),('pausas','pauses')]:st[to]+=q.get(fr,0) or 0
                    st['intentos']+=ds['attempted'];st['cola_descartadas']+=ds['queue_dropped'];st['errores_sensor']+=ds['sensor_errors'];st['plazo_incumplido']+=ds['missed_deadlines']
                    st['adquiridas']+=ds['acquired'];st['enviadas']+=ds['samples_sent']
                    st['omitidas_adquisicion']+=ds.get('omitted_samples',ds['attempted']-ds['acquired'])
                    if 'ready_retries' in ds:
                        st['reintentos']=(st['reintentos'] or 0)+ds['ready_retries'];st['segmentos_con_reintentos']+=1
                    st['pausa_max_ms']=max(st['pausa_max_ms'],q['max_pause_ms']);span+=q['measurement_span_s'];intervals_n+=q['interval_count']
                    with (Path(m['_path'])/'data.csv').open() as f:r=list(csv.DictReader(f))
                    for a,b in zip(r,r[1:]):
                        dt=(int(b['t_us'])-int(a['t_us']))/1e6
                        if int(b['sample_id'])==int(a['sample_id'])+1 and .5/fs<=dt<=1.5/fs:deltas.append(dt)
                st['frecuencia_hz']=intervals_n/span if span>0 else 0
                st['jitter_ms']=statistics.pstdev(deltas)*1000 if len(deltas)>1 else 0
                st['perdida_pct']=100*st['perdidas']/st['intentos'] if st['intentos'] else None
                st['omision_adquisicion_pct']=100*st['omitidas_adquisicion']/st['intentos'] if st['intentos'] else None
                st['perdida_transporte_pct']=100*st['perdidas_transporte']/st['enviadas'] if st['enviadas'] else None
                st['descarte_cola_pct']=100*st['cola_descartadas']/st['adquiridas'] if st['adquiridas'] else None
                protocol_stats[proto][activity]=st;output.append(st)
                loss='sin medir' if st['perdida_pct'] is None else f"{st['perdida_pct']:.2f}%"
                acquisition='sin medir' if st['omision_adquisicion_pct'] is None else f"{st['omision_adquisicion_pct']:.2f}%"
                transport='sin medir' if st['perdida_transporte_pct'] is None else f"{st['perdida_transporte_pct']:.2f}%"
                retry_text=str(st['reintentos']) if st['reintentos'] is not None else 'sin registro'
                text.append(f"{proto:3} {activity_name(activity):8}: útil {st['util_s']:.2f}s; segmentos {st['segmentos']}; omitidas adquisición {st['omitidas_adquisicion']} ({acquisition}); descartes cola {st['cola_descartadas']}; pérdidas transmisión {st['perdidas_transporte']} ({transport}); pérdidas totales {st['perdidas']} ({loss}); dup {st['duplicados']}; Hz {st['frecuencia_hz']:.2f}; pausas {st['pausas']}; máx {st['pausa_max_ms']:.1f}ms; jitter {st['jitter_ms']:.2f}ms; reintentos {retry_text} ({st['segmentos_con_reintentos']}/{st['segmentos']} segmentos)")
        complete=all(protocol_stats[p][a]['util_s']>=30 for p in ('TCP','UDP') for a in ACTIVITIES[:4])
        matched=all(abs(protocol_stats['TCP'][a]['util_s']-protocol_stats['UDP'][a]['util_s'])<=2 and protocol_stats['TCP'][a]['segmentos']==protocol_stats['UDP'][a]['segmentos'] for a in ACTIVITIES[:4])
        if not complete:rec='Comparación incompleta: faltan 30 s útiles de alguna actividad/protocolo. Sin recomendación todavía.'
        elif not matched:rec='Datos completos, pero duración o segmentación difieren. Revisar comparabilidad antes de elegir protocolo.'
        else:
            # Compare transport loss independently from acquisition and queue loss.
            def quality(p):
                s=protocol_stats[p]['TOTAL'];return (round(s['perdida_transporte_pct'],4),
                    round(s['omision_adquisicion_pct'],4),round(s['descarte_cola_pct'],4),
                    s['pausas'],round(abs(s['frecuencia_hz']-fs),2))
            a,b=quality('TCP'),quality('UDP')
            if a==b:rec='Las medidas no muestran una ventaja de integridad/continuidad: conservar TCP por su recuperación y orden de entrega.'
            else:
                winner='TCP' if a<b else 'UDP'
                rec=f'Recomendación según estas medidas: {winner}, priorizando pérdidas de transmisión, omisiones de adquisición, descartes de cola, pausas y desviación de frecuencia, en ese orden.'
        if pending:rec+=f' Hay {pending} segmentos pendientes, rechazados o incompletos fuera del cómputo.'
        text += [rec,''];recommendations.append(dict(sujeto=subject,fs_hz=fs,range_g=rng,mode=mode,
            complete=complete,matched=matched,recommendation=rec))
    target=root.parent/'analisis';target.mkdir(exist_ok=True)
    report=dict(text='\n'.join(text),groups=recommendations,rows=output,hardware_result='measured_only_if_real_segments_present')
    atomic_json(target/'comparacion.json',report)
    if output:
        with (target/'comparacion.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    (target/'comparacion.txt').write_text(report['text'],encoding='utf8')
    return report

if __name__=='__main__':print(build_report()['text'])
