"""Software-only fixtures. NO constituyen una validación del BMI270 real."""
import csv, hashlib, io, json, os, socket, subprocess, sys, tempfile, time, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'inferencia/raspberry_pi'))
from sessions import Segment, review_segment, catalog, totals, iter_valid_windows, recover_open, assess, G
from network import CaptureServer
from comparison import build_report
from timing_diagnostics import COUNTERS, DURATIONS


def cfg(**kw):
    c=dict(sujeto='S01',label='caminar',tipo_prueba='piloto',protocol='TCP',fs_hz=50,range_g=8,
           target_samples=1000,useful_target_s=15,mode='parallel')
    c.update(kw);return c

def block(seg,start,count,part=1,block_id=0):
    return dict(type='block',sid=seg.sid,block=block_id,part=part,total_parts=1,protocol=seg.meta['protocol'],unit='m/s2',
                samples=[[i,1_000_000+int(1_000_000/seg.meta['fs_hz'])*i,0,0,G,0,0,0] for i in range(start,start+count)])

def summary(seg,n,**kw):
    d=dict(status='session_end',sid=seg.sid,attempted=n,acquired=n,queue_dropped=0,sensor_errors=0,not_ready=0,
           missed_deadlines=0,samples_sent=n,packets_sent=len(seg.parts),start_us=1_000_000,end_us=1_000_000+max(0,n-1)*int(1_000_000/seg.meta['fs_hz']),transport_ok=True,stopped=False)
    d.update(kw);return d

def timing_fixture(n=10):
    d=dict.fromkeys(COUNTERS+DURATIONS,0)
    d.update(version=1,fs_hz=200,slots_polled=n,reads=n,poll_ok=n,
             interval_count=max(0,n-1),interval_min_us=5000 if n>1 else 0,
             interval_max_us=5000 if n>1 else 0,trace=[])
    return d

class StorageTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)/'sensores'
    def tearDown(self):self.temp.cleanup()
    def segment(self,n=351,**kw):
        kw.setdefault('target_samples',max(1000,n))
        s=Segment(cfg(**kw),'sensor_real',self.root)
        for i in range(0,n,10):s.ingest(block(s,i,min(10,n-i),block_id=i//10),time.monotonic_ns())
        return s
    def test_pending_and_reviewed_duration_and_units(self):
        s=self.segment();s.finish(summary(s,351))
        self.assertEqual(s.meta['metrics']['useful_s'],0)
        m=review_segment(s.path,2,2,[],True,'fixture')
        self.assertAlmostEqual(m['metrics']['useful_s'],3,places=6)
        with (s.path/'data.csv').open() as f:r=list(csv.DictReader(f))
        self.assertAlmostEqual(float(r[0]['az']),1);self.assertEqual(r[0]['sujeto'],'S01');self.assertEqual(r[0]['tipo_prueba'],'piloto')
        self.assertEqual(r[0]['useful_validated'],'0')
    def test_duplicate_and_out_of_order_udp(self):
        s=Segment(cfg(protocol='UDP'),'sensor_real',self.root)
        m=block(s,10,10,block_id=1);s.ingest(m,1);s.ingest(m,2);s.ingest(block(s,0,10),3)
        s.finish(summary(s,20,packets_sent=2));q=s.meta['metrics']
        self.assertEqual(q['received'],20);self.assertEqual(q['duplicates'],10);self.assertEqual(q['reordered'],10)
        self.assertEqual(q['lost_total'],0);self.assertAlmostEqual(q['observed_hz'],50)
    def test_missing_tail_and_internal_loss(self):
        s=self.segment(10);s.ingest(block(s,20,5,block_id=2),1);s.finish(summary(s,30,packets_sent=3))
        q=s.meta['metrics'];self.assertEqual(q['lost_total'],15);self.assertEqual(q['lost_transport'],15);self.assertEqual(q['pauses'],1)
    def test_early_stop_preserves_partial_final_block(self):
        s=self.segment(57);s.finish(summary(s,57,stopped=True),'manual_stop')
        with (s.path/'raw.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),57)
        self.assertEqual(s.meta['metrics']['lost_total'],0)
    def test_no_windows_cross_rests_sessions_or_exclusions(self):
        for _ in range(2):
            s=self.segment(351,tipo_prueba='dataset');s.finish(summary(s,351));review_segment(s.path,0,0,[[2,3]],True,'fixture')
        windows=list(iter_valid_windows(self.root));self.assertTrue(windows)
        for m,w in windows:
            self.assertEqual(len({r['session_id'] for r in w}),1);self.assertEqual(len({r['valid_span_id'] for r in w}),1)
            self.assertTrue(all(not 2<=float(r['t_rel_s'])<=3 for r in w))
    def test_separate_accumulators_and_unique_ids(self):
        for subject,kind,proto in [('S01','piloto','TCP'),('S01','comparacion','UDP'),('S02','dataset','TCP')]:
            s=self.segment(sujeto=subject,tipo_prueba=kind,protocol=proto);s.finish(summary(s,351));review_segment(s.path,0,0,[],True,'fixture')
        self.assertEqual(len(totals(self.root)),3);self.assertEqual(len({m['session_id'] for m in catalog(self.root)}),3)
    def test_disconnect_partial_cannot_be_approved(self):
        s=self.segment(20);s.finish(None,'connection_lost')
        with self.assertRaises(ValueError):review_segment(s.path,0,0,[],True,'fixture')
        self.assertEqual(s.meta['metrics']['useful_s'],0);self.assertIsNone(s.meta['metrics']['lost_total'])
    def test_restart_recovers_flushed_rows(self):
        s=self.segment(23);s.raw.close();s.events.close();paths=recover_open(self.root)
        self.assertEqual(len(paths),1);m=catalog(self.root)[0]
        self.assertEqual(m['metrics']['received'],23);self.assertFalse(m['completed']);self.assertEqual(m['metrics']['useful_s'],0)
    def test_no_recommendation_without_real_complete_comparison(self):
        report=build_report(self.root);self.assertIn('Todavía no hay',report['text'])
        s=self.segment(tipo_prueba='comparacion');s.finish(summary(s,351));review_segment(s.path,0,0,[],True,'fixture')
        self.assertIn('Comparación incompleta',build_report(self.root)['text'])
    def test_excluded_gap_does_not_create_a_window_bridge(self):
        s=self.segment(151);s.finish(summary(s,151));review_segment(s.path,0,0,[[1.001,1.009]],True,'fixture')
        self.assertEqual(len(list(iter_valid_windows(self.root,kind='piloto',size=100))),1)
    def test_nonreal_source_never_validates(self):
        s=Segment(cfg(),'software_fixture',self.root);s.ingest(block(s,0,10),1);s.finish(summary(s,10))
        with self.assertRaises(ValueError):review_segment(s.path,0,0,[],True,'fixture')
    def test_recording_without_conditions_keeps_selected_parameters_and_ids(self):
        s=self.segment(10,sujeto='S02',label='saltar',tipo_prueba='comparacion',protocol='UDP',range_g=16)
        s.finish(summary(s,10));self.assertNotIn('conditions',s.meta)
        expected=dict(sujeto='S02',label='saltar',tipo_prueba='comparacion',protocol='UDP',fs_hz=50,range_g=16,
                      session_id=s.sid,segment_id=s.sid)
        with (s.path/'data.csv').open() as f:rows=list(csv.DictReader(f))
        for r in rows:
            for key,value in expected.items():self.assertEqual(r[key],str(value))
        for key,value in expected.items():self.assertEqual(s.meta[key],value)
    def test_analysis_reads_legacy_and_new_records_without_modifying_them(self):
        legacy=self.segment(tipo_prueba='comparacion',conditions='legacy_fixture_text')
        fresh=self.segment(tipo_prueba='comparacion')
        for s in (legacy,fresh):
            s.finish(summary(s,351));review_segment(s.path,0,0,[],True,'fixture')
        files=[f for f in self.root.rglob('*') if f.is_file()]
        before={f:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        report=build_report(self.root)
        self.assertEqual(len(report['groups']),1)
        row=next(r for r in report['rows'] if r['protocol']=='TCP' and r['actividad']=='caminar')
        self.assertEqual(row['segmentos'],2);self.assertEqual(row['recibidas'],702)
        self.assertNotIn('conditions',row)
        analyzer=Path(__file__).resolve().parents[2]/'entrenamiento/herramientas/analizar_capturas.py'
        result=subprocess.run([sys.executable,str(analyzer),'--root',str(self.root)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        with (self.root.parent/'analisis/inventario.csv').open() as f:
            reader=csv.DictReader(f);self.assertNotIn('conditions',reader.fieldnames)
            self.assertEqual(len(list(reader)),2)
        self.assertEqual(before,{f:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
        self.assertEqual(json.loads((legacy.path/'metadata.json').read_text())['conditions'],'legacy_fixture_text')
    def test_analysis_keeps_subject_and_range_separate(self):
        for subject,rng in [('S01',8),('S02',8),('S01',4)]:
            s=self.segment(10,sujeto=subject,range_g=rng,tipo_prueba='comparacion');s.finish(summary(s,10))
        groups=build_report(self.root)['groups']
        self.assertEqual({(g['sujeto'],g['range_g'],g['mode']) for g in groups},
                         {('S01',8,'parallel'),('S02',8,'parallel'),('S01',4,'parallel')})
    def test_200hz_duration_quality_and_window_length(self):
        s=self.segment(1401,fs_hz=200,tipo_prueba='dataset');s.finish(summary(s,1401))
        m=review_segment(s.path,2,2,[],True,'fixture 200 Hz')
        self.assertAlmostEqual(m['metrics']['recorded_s'],7);self.assertAlmostEqual(m['metrics']['useful_s'],3)
        self.assertAlmostEqual(m['metrics']['observed_hz'],200);self.assertAlmostEqual(m['metrics']['max_pause_ms'],5)
        self.assertEqual(m['metrics']['pauses'],0)
        windows=list(iter_valid_windows(self.root));self.assertTrue(windows)
        for _,w in windows:self.assertEqual(len(w),400)
    def test_retries_and_omissions_are_separate_from_transported_samples(self):
        s=self.segment(1401,fs_hz=200,tipo_prueba='comparacion')
        s.finish(summary(s,1401,ready_retries=250,not_ready_checks=250,omitted_samples=0,acquisition_revision=3))
        q=s.meta['metrics'];self.assertEqual(q['ready_retries'],250);self.assertEqual(q['omitted_samples'],0)
        self.assertEqual(q['lost_total'],0);self.assertEqual(q['lost_transport'],0)
        review_segment(s.path,0,0,[],True,'fixture')
        report=build_report(self.root);row=next(r for r in report['rows'] if r['protocol']=='TCP' and r['actividad']=='caminar')
        self.assertEqual(row['reintentos'],250);self.assertEqual(row['omitidas_adquisicion'],0)
    def test_legacy_summary_has_unknown_retry_counter(self):
        s=self.segment(10);s.finish(summary(s,12,acquired=10,samples_sent=10,not_ready=2))
        self.assertIsNone(s.meta['metrics']['ready_retries']);self.assertEqual(s.meta['metrics']['omitted_samples'],2)

    def test_comparison_separates_acquisition_queue_and_transport_losses(self):
        s=self.segment(10,fs_hz=200,tipo_prueba='comparacion')
        s.finish(summary(s,20,acquired=15,not_ready=5,queue_dropped=3,samples_sent=12))
        review_segment(s.path,0,0,[],True,'software fixture; not a hardware measurement')
        report=build_report(self.root)
        row=next(r for r in report['rows'] if r['protocol']=='TCP' and r['actividad']=='caminar')
        self.assertEqual((row['intentos'],row['adquiridas'],row['enviadas'],row['recibidas']),(20,15,12,10))
        self.assertEqual((row['omitidas_adquisicion'],row['cola_descartadas'],row['perdidas_transporte'],row['perdidas']),(5,3,2,10))
        self.assertAlmostEqual(row['omision_adquisicion_pct'],25)
        self.assertAlmostEqual(row['descarte_cola_pct'],20)
        self.assertAlmostEqual(row['perdida_transporte_pct'],100*2/12)
        self.assertAlmostEqual(row['perdida_pct'],50)
        self.assertIn('pérdidas transmisión 2',report['text'])
        self.assertIn('omitidas adquisición 5',report['text'])
        self.assertFalse(report['groups'][0]['complete'])

    def test_protocol_recommendation_prioritizes_transport_not_acquisition_loss(self):
        # Both protocols have enough reviewed time for all four activities.
        # TCP loses more acquisition slots, UDP loses sent samples in transit.
        for activity in ('caminar','trotar','correr','saltar'):
            for proto in ('TCP','UDP'):
                s=self.segment(7001,fs_hz=200,tipo_prueba='comparacion',protocol=proto,
                               label=activity,target_samples=7201)
                if proto=='TCP':s.finish(summary(s,7101,acquired=7001,samples_sent=7001,not_ready=100))
                else:s.finish(summary(s,7011,acquired=7011,samples_sent=7011))
                review_segment(s.path,2,2,[],True,'software fixture; not a hardware measurement')
        report=build_report(self.root);group=report['groups'][0]
        self.assertTrue(group['complete']);self.assertTrue(group['matched'])
        self.assertIn('Recomendación según estas medidas: TCP',group['recommendation'])
        tcp=next(r for r in report['rows'] if r['protocol']=='TCP' and r['actividad']=='TOTAL')
        udp=next(r for r in report['rows'] if r['protocol']=='UDP' and r['actividad']=='TOTAL')
        self.assertEqual((tcp['perdidas_transporte'],tcp['omitidas_adquisicion']),(0,400))
        self.assertEqual((udp['perdidas_transporte'],udp['omitidas_adquisicion']),(40,0))
        self.assertGreater(tcp['perdidas'],udp['perdidas'])
    def test_mixed_rates_keep_own_windows_reports_and_totals(self):
        for hz,n in [(50,351),(200,1401)]:
            s=self.segment(n,fs_hz=hz,tipo_prueba='dataset');s.finish(summary(s,n));review_segment(s.path,0,0,[],True,'fixture')
        for m,w in iter_valid_windows(self.root):self.assertEqual(len(w),2*m['fs_hz'])
        a=totals(self.root,fs_hz=200)[('S01','caminar','TCP','dataset')]
        self.assertEqual(a['segments'],1);self.assertAlmostEqual(a['useful_s'],7)
        for hz,n in [(50,351),(200,1401)]:
            s=self.segment(n,fs_hz=hz,tipo_prueba='comparacion');s.finish(summary(s,n));review_segment(s.path,0,0,[],True,'fixture')
        report=build_report(self.root);self.assertEqual({g['fs_hz'] for g in report['groups']},{50,200})
        fast=next(r for r in report['rows'] if r['fs_hz']==200 and r['protocol']=='TCP' and r['actividad']=='caminar')
        self.assertAlmostEqual(fast['frecuencia_hz'],200);self.assertEqual(fast['pausas'],0)
    def test_200hz_gap_splits_valid_windows(self):
        s=Segment(cfg(fs_hz=200,tipo_prueba='dataset',target_samples=1001),'sensor_real',self.root)
        for start,count in [(0,500),(510,491)]:
            for i in range(start,start+count,10):s.ingest(block(s,i,min(10,start+count-i),block_id=i),1)
        s.finish(summary(s,1001));review_segment(s.path,0,0,[],True,'fixture')
        self.assertEqual(s.meta['metrics']['lost_total'],10);self.assertEqual(s.meta['metrics']['pauses'],1)
        for _,w in iter_valid_windows(self.root):
            self.assertEqual(len(w),400)
            self.assertTrue(all(int(b['sample_id'])==int(a['sample_id'])+1 for a,b in zip(w,w[1:])))

class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.server=CaptureServer(0,Path(self.tmp.name)/'sensores');self.server.start()
        self.cli=socket.create_connection(('127.0.0.1',self.server.port));self.cli.settimeout(3)
        self.send(dict(status='ready',version=2,device='esp32_bmi270',source='sensor_real',sensor_ok=True));self.wait(lambda:self.server.ready)
    def tearDown(self):
        self.cli.close();self.wait(lambda:not self.server.current);self.server.close();self.tmp.cleanup()
    def send(self,obj,udp=False):
        data=(json.dumps(obj)+'\n').encode()
        if udp:
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:sock.sendto(data,('127.0.0.1',self.server.port))
        else:self.cli.sendall(data)
    def wait(self,predicate):
        end=time.monotonic()+5
        while time.monotonic()<end:
            if predicate():return
            time.sleep(.01)
        self.fail('timeout de fixture de software')
    def test_stop_drains_then_finalizes_udp_after_end(self):
        self.server.request_start(cfg(protocol='UDP'));self.wait(lambda:self.server.current is not None)
        self.cli.recv(4096);s=self.server.current
        self.send(dict(status='started',sid=s.sid,odr=50,range=8,protocol='UDP'));self.server.request_stop()
        self.wait(lambda:self.server.state=='draining');self.cli.recv(4096)
        self.send(block(s,0,10),udp=True);self.wait(lambda:len(s.rows)==10)
        self.send(summary(s,17,packets_sent=2,stopped=True))
        self.assertIsNotNone(self.server.current)
        self.send(block(s,10,7,block_id=1),udp=True)
        self.wait(lambda:self.server.current is None)
        self.assertEqual(self.server.last.meta['metrics']['received'],17);self.assertEqual(self.server.last.meta['metrics']['lost_total'],0)
    def test_fragmented_tcp_and_wrong_session_ignored(self):
        self.server.request_start(cfg());self.wait(lambda:self.server.current is not None);self.cli.recv(4096);s=self.server.current
        wrong=block(s,0,1);wrong['sid']='old_segment';self.send(wrong)
        m=block(s,0,10);data=(json.dumps(m)+'\n').encode();self.cli.sendall(data[:40]);self.cli.sendall(data[40:])
        self.wait(lambda:len(s.rows)==10);self.send(summary(s,10));self.wait(lambda:self.server.current is None)
        self.assertEqual(self.server.last.meta['metrics']['received'],10)
    def test_duplicate_start_does_not_truncate_active_segment(self):
        self.server.request_start(cfg());self.wait(lambda:self.server.current is not None);self.cli.recv(4096);s=self.server.current
        self.server.request_start(cfg());time.sleep(.1);self.assertIs(self.server.current,s)
        self.send(block(s,0,10));self.wait(lambda:len(s.rows)==10);self.send(summary(s,10));self.wait(lambda:self.server.current is None)
    def test_nan_rejected_without_closing_server(self):
        self.server.request_start(cfg());self.wait(lambda:self.server.current is not None);self.cli.recv(4096);s=self.server.current
        m=block(s,0,1);m['samples'][0][2]=float('nan');self.send(m);time.sleep(.1)
        self.assertEqual(len(s.rows),0);self.assertTrue(self.server.running)
        self.send(summary(s,0));self.wait(lambda:self.server.current is None)
    def test_200hz_udp_block_all_parts_and_pending_tail(self):
        self.server.request_start(cfg(protocol='UDP',fs_hz=200));self.wait(lambda:self.server.current is not None)
        self.cli.recv(4096);s=self.server.current
        self.send(dict(status='started',sid=s.sid,odr=200,range=8,protocol='UDP'))
        for i in range(0,200,10):
            m=block(s,i,10,part=i//10+1);m['total_parts']=20;self.send(m,udp=True)
        self.wait(lambda:len(s.rows)==200)
        self.server.request_stop();self.wait(lambda:self.server.state=='draining');self.cli.recv(4096)
        self.send(summary(s,207,packets_sent=21,stopped=True));self.send(block(s,200,7,block_id=1),udp=True)
        self.wait(lambda:self.server.current is None)
        self.assertEqual(self.server.last.meta['metrics']['received'],207)
        self.assertEqual(self.server.last.meta['metrics']['lost_total'],0)
    def test_invalid_retry_counter_rejected_and_valid_summary_preserved(self):
        self.server.request_start(cfg(fs_hz=200));self.wait(lambda:self.server.current is not None)
        self.cli.recv(4096);s=self.server.current
        self.send(block(s,0,10));self.wait(lambda:len(s.rows)==10)
        self.send(summary(s,10,ready_retries=-1,omitted_samples=0));time.sleep(.1)
        self.assertIs(self.server.current,s)
        self.send(summary(s,10,ready_retries=4,not_ready_checks=4,omitted_samples=0,acquisition_revision=3))
        self.wait(lambda:self.server.current is None)
        self.assertEqual(self.server.last.meta['metrics']['ready_retries'],4)
        self.assertEqual(self.server.last.meta['device_info']['source'],'sensor_real')

    def test_timing_diagnostics_rejected_if_invalid_and_preserved_on_close(self):
        self.server.request_start(cfg(fs_hz=200));self.wait(lambda:self.server.current is not None)
        self.cli.recv(4096);s=self.server.current
        self.send(block(s,0,10));self.wait(lambda:len(s.rows)==10)
        bad=timing_fixture();bad['read_call_max_us']=-1
        self.send(summary(s,10,timing_diagnostics=bad));time.sleep(.1)
        self.assertIs(self.server.current,s)
        diag=timing_fixture()
        self.send(summary(s,10,timing_diagnostics=diag))
        self.wait(lambda:self.server.current is None)
        saved=json.loads((s.path/'metadata.json').read_text())
        self.assertEqual(saved['device_summary']['timing_diagnostics'],diag)
        self.assertEqual(saved['metrics']['received'],10)
        self.assertEqual(saved['review']['status'],'pending')

if __name__=='__main__':unittest.main(verbosity=2)
