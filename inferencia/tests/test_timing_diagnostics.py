"""Synthetic fixtures for schema validation and read-only timing analysis."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'inferencia/raspberry_pi'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sessions import Segment
from timing_diagnostics import valid_timing_diagnostics
from test_capture import block, cfg, summary, timing_fixture


class TimingDiagnosticsTests(unittest.TestCase):
    def test_schema_and_trace_reject_malformed_or_inconsistent_values(self):
        good=timing_fixture()
        self.assertTrue(valid_timing_diagnostics(good,200,1000))
        changes=[('version',2),('version',True),('fs_hz',50),('reads',-1),
                 ('read_call_max_us',-1),('poll_total_us',True),('slots_polled',9),
                 ('interval_count',10),('interval_min_us',6000),('trace_stored',1),
                 ('trace_overflow',1),('trace',[{}]*33)]
        for key,value in changes:
            with self.subTest(key=key,value=value):
                bad=copy.deepcopy(good);bad[key]=value
                self.assertFalse(valid_timing_diagnostics(bad,200,1000))
        event=dict(sample_id=3,previous_sample_id=2,result='ok',schedule_late_us=3000,
                   read_max_us=50,poll_us=50,retries=0,interval_us=8000)
        traced=dict(good,trace=[event],trace_total=1,trace_stored=1)
        self.assertTrue(valid_timing_diagnostics(traced,200,1000))
        for key,value in [('sample_id',1000),('previous_sample_id',-2),('result','unknown'),
                          ('retries',False),('poll_us',-1),('interval_us',float('inf'))]:
            with self.subTest(event_key=key):
                bad=copy.deepcopy(traced);bad['trace'][0][key]=value
                self.assertFalse(valid_timing_diagnostics(bad,200,1000))

    def test_analyzer_handles_old_and_new_sessions_without_modification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'sensores';segments=[]
            for diagnostic in (False,True):
                seg=Segment(cfg(fs_hz=200),'software_fixture',root)
                seg.ingest(block(seg,0,10),1)
                extra={'timing_diagnostics':timing_fixture()} if diagnostic else {}
                seg.finish(summary(seg,10,**extra));segments.append(seg)
            files=[p for p in root.rglob('*') if p.is_file()]
            before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            tool=Path(__file__).resolve().parents[2]/'entrenamiento/herramientas/analizar_temporizacion.py'
            result=subprocess.run([sys.executable,'-B',str(tool),*(str(s.path) for s in segments)],
                                  capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            reports=json.loads(result.stdout)['sessions']
            self.assertFalse(reports[0]['diagnostics_available'])
            self.assertTrue(reports[1]['diagnostics_available'])
            self.assertTrue(reports[1]['firmware_intervals_match_csv'])
            self.assertEqual(reports[1]['csv_intervals']['median_us'],5000)
            self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
            bad_output=subprocess.run([sys.executable,'-B',str(tool),str(segments[1].path),
                                      '--output',str(segments[1].path/'raw.csv')],capture_output=True,text=True)
            self.assertNotEqual(bad_output.returncode,0)
            self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


if __name__=='__main__':
    unittest.main()
