#!/usr/bin/env python3
"""Audita segmentos y genera inventario/comparación; NO entrena modelos."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'inferencia/raspberry_pi'))
from sessions import ROOT,catalog,iter_valid_windows,atomic_json
from comparison import build_report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    target=args.root.parent/'analisis';target.mkdir(exist_ok=True);rows=[]
    for m in catalog(args.root):
        q=m.get('metrics',{})
        rows.append(dict(session_id=m['session_id'],sujeto=m['sujeto'],label=m['label'],protocol=m['protocol'],tipo_prueba=m['tipo_prueba'],
            source=m['source'],review=m['review']['status'],fs_hz=m['fs_hz'],range_g=m['range_g'],mode=m['mode'],**q))
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (target/'inventario.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    counts={}
    for m,w in iter_valid_windows(args.root):counts[m['session_id']]=counts.get(m['session_id'],0)+1
    audit=dict(segments=len(rows),dataset_windows_2s=counts,note='Ventanas exclusivamente dentro de cada segmento y tramo validado. Sin entrenamiento.')
    atomic_json(target/'auditoria.json',audit);print(json.dumps(audit,ensure_ascii=False,indent=2));print(build_report(args.root)['text'])
if __name__=='__main__':main()
