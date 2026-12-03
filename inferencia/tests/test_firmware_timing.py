"""Compila y ejercita la misma política C que usa el firmware, sin hardware."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path

class FirmwareTimingTests(unittest.TestCase):
    def test_shared_c_policy(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            executable=Path(d)/'timing_test'
            command=['gcc','-std=c11','-Wall','-Wextra','-Werror','-fsanitize=undefined',
                     '-I',str(root/'esp32_firmware/main'),str(root/'tests/test_acquisition_wait.c'),
                     str(root/'esp32_firmware/main/acquisition_wait.c'),'-o',str(executable)]
            built=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            result=subprocess.run([str(executable)],capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('software fixtures',result.stdout)

    def test_diagnostics_counters_trace_and_bounded_json(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            executable=Path(d)/'diagnostics_test'
            command=['gcc','-std=c11','-Wall','-Wextra','-Werror','-fsanitize=undefined',
                     '-I',str(root/'esp32_firmware/main'),str(root/'tests/test_timing_diagnostics.c'),
                     str(root/'esp32_firmware/main/capture_diagnostics.c'),'-o',str(executable)]
            built=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            result=subprocess.run([str(executable)],capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,0,result.stderr)
            sys.path.insert(0,str(root/'raspberry_pi'))
            from timing_diagnostics import valid_timing_diagnostics
            valid_payload=json.loads(result.stdout.splitlines()[0])
            counters=dict(attempted=40,acquired=0,not_ready=40,missed_deadlines=0,sensor_errors=0)
            self.assertTrue(valid_timing_diagnostics(valid_payload,200,1000,counters))
            payload=json.loads(result.stdout.splitlines()[1])
            self.assertEqual(payload['version'],1)
            self.assertEqual(len(payload['trace']),32)
            self.assertEqual(payload['trace_overflow'],8)
            self.assertEqual(payload['poll_timeout'],40)
            self.assertEqual(payload['trace'][0]['schedule_late_us'],2**64-1)
            self.assertIn('software fixtures OK',result.stdout)
