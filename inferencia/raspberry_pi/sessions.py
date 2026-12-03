"""CSV crudo inmutable y revisión explícita. Los tiempos se suman por segmento.
Los intervalos útiles nunca cruzan saltos de ID, pausas, exclusiones ni sesiones.
"""
from __future__ import annotations
import csv, json, math, os, statistics, threading, uuid
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from settings import SUPPORTED_RATES, WINDOW_SECONDS, STEP_SECONDS
from review_evidence import verified_partial_recovery

G=9.80665
PEOPLE={'S01':'Gabriel — S01','S02':'Joaquín — S02','S03':'Oscar — S03'}
ACTIVITIES=('caminar','trotar','correr','saltar','quieto')
KINDS={'piloto':'Piloto','comparacion':'Comparación TCP/UDP','dataset':'Dataset definitivo'}
PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'sensores'
FIELDS=['timestamp','sujeto','session_id','segment_id','sample_id','t_us','t_rel_s','t_rx_monotonic_ns',
        'ax','ay','az','gyr_x_rads','gyr_y_rads','gyr_z_rads','label','fs_hz','range_g','mode','protocol',
        'tipo_prueba','source','useful_candidate','useful_validated','valid_span_id','quality_reason']
RAW_FIELDS=FIELDS[:21]

def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def exclusions(text):
    out=[]
    for item in text.replace(',',';').split(';'):
        if not item.strip():continue
        parts=item.strip().split('-')
        if len(parts)!=2:raise ValueError('Formato de exclusiones: 8-12; 20-23.5')
        a,b=map(float,parts)
        if not math.isfinite(a+b) or a<0 or b<=a:raise ValueError('Intervalo inválido.')
        out.append([a,b])
    return out

def assess(rows,meta):
    rows=sorted(rows,key=lambda r:int(r['sample_id']))
    fs=float(meta['fs_hz']);period=1/fs;review=meta.get('review',{})
    head=float(review.get('trim_start_s',2));tail=float(review.get('trim_end_s',2))
    excluded=review.get('excluded_intervals',[]);summary=meta.get('device_summary') or {}
    closed=meta.get('completed',False) and summary.get('transport_ok',False)
    partial=verified_partial_recovery(meta)
    eligible=closed or partial
    real=meta.get('source')=='sensor_real'
    approved=eligible and real and review.get('status')=='approved'
    n=len(rows)
    if not n:
        return [],dict(recorded_s=0,candidate_s=0,useful_s=0,received=0,lost_total=None,lost_transport=None,
                       observed_hz=0,typical_hz=0,max_pause_ms=0,jitter_ms=0,pauses=0,duplicates=meta.get('duplicates',0),
                       measurement_span_s=0,interval_count=0)
    t0=summary.get('start_us',int(rows[0]['t_us']));end=summary.get('end_us',int(rows[-1]['t_us']))
    recorded=max(0,(end-t0)/1e6);prev=None;prev_valid=False;span=0;useful=0.
    all_deltas=[];good=[];annotated=[]
    for original in rows:
        r=dict(original);t=(int(r['t_us'])-t0)/1e6;reasons=[]
        if t<head or t>recorded-tail:reasons.append('transicion')
        if any(a<=t<=b for a,b in excluded):reasons.append('excluido_operador')
        if max(abs(float(r[k])) for k in ('ax','ay','az'))>=.98*float(meta['range_g']):reasons.append('saturacion')
        if not real:reasons.append('fuente_no_real')
        if not eligible and meta.get('state')=='closed':reasons.append('cierre_incompleto')
        if partial:
            proof=meta['partial_recovery']
            if not (proof['first_received_us']<=int(r['t_us'])<=proof['last_received_us']
                    and proof['first_sample_id']<=int(r['sample_id'])<=proof['last_sample_id']):
                reasons.append('fuera_de_recuperacion_verificada')
        dt=(int(r['t_us'])-int(prev['t_us']))/1e6 if prev else 0
        consecutive=prev is not None and int(r['sample_id'])==int(prev['sample_id'])+1
        timing=consecutive and .5*period<=dt<=1.5*period
        # An exclusion between adjacent samples also splits continuity.
        crosses=prev is not None and any((int(prev['t_us'])-t0)/1e6<=a<=t or (int(prev['t_us'])-t0)/1e6<=b<=t for a,b in excluded)
        if prev:
            all_deltas.append(dt)
            if timing:good.append(dt)
        valid=not reasons
        if valid and (not prev_valid or not timing or crosses):span+=1
        if valid and prev_valid and timing and not crosses:useful+=dt
        r.update(t_rel_s=round(t,6),useful_candidate=int(valid),useful_validated=int(valid and approved),
                 valid_span_id=f"{meta['session_id']}_{span:04d}" if valid else '',quality_reason=';'.join(reasons))
        annotated.append(r);prev=r;prev_valid=valid
    attempted=summary.get('attempted');sent=summary.get('samples_sent')
    span_s=(int(rows[-1]['t_us'])-int(rows[0]['t_us']))/1e6
    metrics=dict(recorded_s=recorded,candidate_s=useful,useful_s=useful if approved else 0,received=n,
        lost_total=max(0,attempted-n) if attempted is not None else None,
        lost_transport=max(0,sent-n) if sent is not None else None,
        queue_dropped=summary.get('queue_dropped'),sensor_errors=summary.get('sensor_errors'),
        not_ready=summary.get('not_ready'),missed_deadlines=summary.get('missed_deadlines'),
        ready_retries=summary.get('ready_retries'),not_ready_checks=summary.get('not_ready_checks'),
        omitted_samples=summary.get('omitted_samples',attempted-summary['acquired'] if attempted is not None and 'acquired' in summary else None),
        observed_hz=(n-1)/span_s if span_s>0 else 0,typical_hz=1/statistics.median(good) if good else 0,
        max_pause_ms=max(all_deltas,default=0)*1000,jitter_ms=statistics.pstdev(good)*1000 if len(good)>1 else 0,
        pauses=sum(d>1.5*period for d in all_deltas),duplicates=meta.get('duplicates',0),reordered=meta.get('reordered',0),
        packets_received=meta.get('packets_received',0),
        packets_lost=max(0,summary.get('packets_sent',0)-meta.get('packets_received',0)) if closed else None,
        measurement_span_s=span_s,interval_count=max(0,n-1))
    return annotated,metrics

def write_assessment(path,rows,meta):
    annotated,metrics=assess(rows,meta);meta['metrics']=metrics;path=Path(path)
    tmp=path/'data.csv.tmp'
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(annotated)
    os.replace(tmp,path/'data.csv');atomic_json(path/'metadata.json',meta)
    return metrics

class Segment:
    def __init__(self,cfg,source,root=ROOT):
        if cfg['sujeto'] not in PEOPLE or cfg['label'] not in ACTIVITIES or cfg['tipo_prueba'] not in KINDS:raise ValueError('Selección inválida.')
        if cfg['protocol'] not in ('TCP','UDP') or cfg['fs_hz'] not in SUPPORTED_RATES:raise ValueError('Configuración inválida.')
        self.lock=threading.RLock();self.sid=datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:10]
        self.path=Path(root)/cfg['tipo_prueba']/self.sid;self.path.mkdir(parents=True,exist_ok=False)
        self.meta=dict(cfg,session_id=self.sid,segment_id=self.sid,source=source,created_at=datetime.now(timezone.utc).isoformat(),
            completed=False,state='recording',duplicates=0,reordered=0,packets_received=0,
            unit_acc='g',unit_gyr='rad/s',timestamp_note='UTC estimado desde primera recepción; t_us es adquisición ESP32 sin sincronización UTC.',
            review=dict(status='pending',trim_start_s=2,trim_end_s=2,excluded_intervals=[]))
        self.rows={};self.parts=set();self.last_id=-1;self.anchor_us=None;self.anchor_utc=None
        self.raw=(self.path/'raw.csv').open('x',newline='',encoding='utf8');self.writer=csv.DictWriter(self.raw,fieldnames=RAW_FIELDS)
        self.writer.writeheader();self.raw.flush();self.events=(self.path/'eventos.jsonl').open('a',encoding='utf8')
        atomic_json(self.path/'metadata.json',self.meta);self.event('created',cfg)
    def event(self,kind,data=None):
        if self.events.closed:return
        self.events.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=kind,data=data),ensure_ascii=False,allow_nan=False)+'\n');self.events.flush()
    def ingest(self,msg,rx_ns):
        with self.lock:
            if self.meta['state']!='recording' or msg.get('sid')!=self.sid:return
            part=(msg['block'],msg['part'])
            if part in self.parts:self.meta['duplicates']+=len(msg['samples']);return
            self.parts.add(part);self.meta['packets_received']+=1
            for s in msg['samples']:
                i=int(s[0]);us=int(s[1])
                if i in self.rows:self.meta['duplicates']+=1;continue
                if i<self.last_id:self.meta['reordered']+=1
                self.last_id=max(i,self.last_id)
                if self.anchor_us is None:self.anchor_us=us;self.anchor_utc=datetime.now(timezone.utc)
                r=dict(timestamp=(self.anchor_utc+timedelta(microseconds=us-self.anchor_us)).isoformat(timespec='microseconds'),
                    sujeto=self.meta['sujeto'],session_id=self.sid,segment_id=self.sid,sample_id=i,t_us=us,t_rel_s=0,
                    t_rx_monotonic_ns=rx_ns,ax=s[2]/G,ay=s[3]/G,az=s[4]/G,gyr_x_rads=s[5],gyr_y_rads=s[6],gyr_z_rads=s[7],
                    label=self.meta['label'],fs_hz=self.meta['fs_hz'],range_g=self.meta['range_g'],mode='parallel',
                    protocol=self.meta['protocol'],tipo_prueba=self.meta['tipo_prueba'],source=self.meta['source'])
                self.rows[i]=r;self.writer.writerow(r)
            self.raw.flush()
    def finish(self,summary=None,reason='completed'):
        with self.lock:
            if self.meta['state']!='recording':return
            if summary:self.meta['device_summary']=summary
            self.meta.update(completed=bool(summary),state='closed',finish_reason=reason,finished_at=datetime.now(timezone.utc).isoformat())
            self.raw.flush();os.fsync(self.raw.fileno());self.raw.close();self.event('closed',dict(reason=reason,summary=summary))
            write_assessment(self.path,list(self.rows.values()),self.meta);self.events.close()
    def snapshot(self):
        with self.lock:
            rows=sorted(self.rows.values(),key=lambda r:r['sample_id']);_,metrics=assess(rows,self.meta)
            return rows[-max(400,int(self.meta['fs_hz']*3)):],metrics

def catalog(root=ROOT):
    out=[]
    for p in Path(root).glob('*/*/metadata.json'):
        try:m=json.loads(p.read_text());m['_path']=str(p.parent);out.append(m)
        except (ValueError,OSError):continue
    return sorted(out,key=lambda m:m['created_at'])

def totals(root=ROOT,fs_hz=None):
    out=defaultdict(lambda:dict(recorded_s=0.,useful_s=0.,segments=0,pending=0))
    for m in catalog(root):
        if fs_hz is not None and m['fs_hz']!=fs_hz:continue
        a=out[(m['sujeto'],m['label'],m['protocol'],m['tipo_prueba'])];metrics=m.get('metrics',{})
        for k in ('recorded_s','useful_s'):a[k]+=metrics.get(k,0)
        a['segments']+=1;a['pending']+=m['review']['status']=='pending'
    return out

def review_segment(path,head,tail,exclude,approved,note):
    path=Path(path);m=json.loads((path/'metadata.json').read_text())
    if m['state']!='closed':raise ValueError('Espere el cierre del segmento.')
    if not all(math.isfinite(x) and x>=0 for x in (head,tail)):raise ValueError('Recortes inválidos.')
    if approved and (not m.get('completed') or m.get('source')!='sensor_real' or not (m.get('device_summary') or {}).get('transport_ok')):
        raise ValueError('Sin cierre confirmado del sensor real no puede sumarse tiempo validado.')
    with (path/'raw.csv').open() as f:rows=list(csv.DictReader(f))
    m['review']=dict(status='approved' if approved else 'rejected',trim_start_s=head,trim_end_s=tail,excluded_intervals=exclude,
                     note=note,reviewed_at=datetime.now(timezone.utc).isoformat())
    write_assessment(path,rows,m)
    with (path/'eventos.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(event='review',data=m['review']),ensure_ascii=False)+'\n')
    return m

def recover_open(root=ROOT):
    recovered=[]
    for m in catalog(root):
        if m['state']!='recording':continue
        path=Path(m.pop('_path'));m.update(state='closed',completed=False,finish_reason='recovered_after_interruption')
        with (path/'raw.csv').open() as f:
            # A power interruption can leave a partial final line; keep complete rows.
            rows=[r for r in csv.DictReader(f) if None not in r and all(r.get(k) is not None for k in RAW_FIELDS)]
        write_assessment(path,rows,m);recovered.append(str(path))
    return recovered

def iter_valid_windows(root=ROOT,kind='dataset',size=None,step=None):
    for m in catalog(root):
        if m['tipo_prueba']!=kind or m['review']['status']!='approved':continue
        window_size=int(m['fs_hz']*WINDOW_SECONDS) if size is None else size
        window_step=int(m['fs_hz']*STEP_SECONDS) if step is None else step
        if window_size<=0 or window_step<=0:raise ValueError('Ventana y paso deben ser positivos.')
        with (Path(m['_path'])/'data.csv').open() as f:rows=list(csv.DictReader(f))
        run=[];span=None
        for r in rows+[{}]:
            key=r.get('valid_span_id') if r.get('useful_validated')=='1' else None
            if key!=span:
                for i in range(0,len(run)-window_size+1,window_step):yield m,run[i:i+window_size]
                run=[];span=key
            if key:run.append(r)
