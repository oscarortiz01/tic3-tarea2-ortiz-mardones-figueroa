"""Pruebas Qt de temporización, sin sensor y sin captura física."""
import os,sys,tempfile,unittest,queue,time
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'inferencia/raspberry_pi'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from PyQt5.QtTest import QTest
from PyQt5 import QtCore
from gui_captura import CaptureDashboard,build_app
from dataset_tracking import DatasetTracker
from dataset_table import COMPLETE_GREEN, present_progress
from dataset_tracking import DatasetProgress
from test_dataset_tracking import make_segment, row_for, close_review
from sessions import review_segment

class FakeServer:
    ready=True;current=None;last=None
    def __init__(self):self.events=queue.Queue();self.starts=[];self.device={'supported_rates':[50,200]}
    def request_start(self,cfg):self.starts.append(cfg)
    def close(self):pass

class CountdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=build_app()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.win=CaptureDashboard(0,Path(self.tmp.name)/'sensores')
        self.win.server.close();self.win.server=FakeServer()
    def tearDown(self):
        self.win.phase='idle';self.win.close();self.tmp.cleanup()
    def test_cancel_preparation_creates_no_segment(self):
        self.win._on_start();self.assertEqual(self.win.phase,'countdown');self.assertIn('3',self.win.countdown.text())
        self.win._on_stop();self.assertEqual(self.win.phase,'idle');self.assertFalse(self.win.server.starts)
        self.assertFalse(list(self.win.root.glob('*/*/metadata.json')))
    def test_no_start_until_three_seconds(self):
        self.win._on_start();QTest.qWait(2200);self.assertFalse(self.win.server.starts)
        QTest.qWait(1050);self.assertEqual(len(self.win.server.starts),1)
        c=self.win.server.starts[0];self.assertEqual(c['sujeto'],'S01');self.assertEqual(c['label'],'caminar')
        self.assertNotIn('conditions',c);self.assertNotIn('comparison_plan',c)
        self.assertEqual(c['fs_hz'],200)
        self.assertGreaterEqual(c['target_samples']/200,c['useful_target_s']+4)
    def test_no_conditions_field_and_selected_parameters_preserved(self):
        self.assertFalse(hasattr(self.win,'conditions'))
        self.assertFalse(hasattr(self.win,'pw_gyr'))
        self.assertFalse(hasattr(self.win,'curves_gyr'))
        self.assertFalse(hasattr(self.win,'btn_report'))
        self.win.person.setCurrentIndex(1);self.win.activity.setCurrentIndex(self.win.activity.findData('saltar'))
        self.win.kind.setCurrentIndex(self.win.kind.findData('comparacion'))
        self.win.protocol.setCurrentText('UDP');self.win.range.setCurrentText('±16g')
        self.win._on_start();self.assertEqual(self.win.phase,'countdown')
        expected=dict(sujeto='S02',label='saltar',tipo_prueba='comparacion',protocol='UDP',fs_hz=200,range_g=16,mode='parallel')
        for key,value in expected.items():self.assertEqual(self.win.pending_cfg[key],value)
        self.win._on_stop()
    def test_old_firmware_does_not_create_mislabeled_200hz_recording(self):
        self.win.server.device={'supported_rates':[50]};self.win._on_start()
        self.assertEqual(self.win.phase,'idle');self.assertFalse(self.win.server.starts)
        self.assertIn('200 Hz',self.win.toast.text())

    def wait_for(self, condition, timeout=3):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline and not condition():QTest.qWait(10)
        self.assertTrue(condition(), 'La GUI no se actualizó automáticamente a tiempo.')

    def test_capitalized_activity_names_keep_internal_labels_and_start_parameters(self):
        expected=['Caminar','Trotar','Correr','Saltar','Quieto']
        self.assertEqual([self.win.activity.itemText(i) for i in range(5)], expected)
        for i,label in enumerate(expected):
            self.win.activity.setCurrentIndex(i);self.win._on_start()
            self.assertEqual(self.win.pending_cfg['label'],label.lower())
            self.assertEqual(self.win.pending_cfg['target_samples'],3822)
            self.win._on_stop()

    def test_table_shows_only_dataset_all_subjects_independent_of_capture_selectors(self):
        make_segment(self.win.root,kind='piloto');make_segment(self.win.root,kind='comparacion')
        make_segment(self.win.root,subject='S02',label='quieto')
        self.win.dataset_monitor.timer.setInterval(50)
        self.wait_for(lambda:row_for(self.win.dataset_progress,'S02','quieto').segments==1)
        self.win.kind.setCurrentIndex(self.win.kind.findData('piloto'))
        self.win.protocol.setCurrentText('TCP')
        self.assertEqual(self.win.totals_table.rowCount(),3)
        self.assertEqual(sum(r.segments for r in self.win.dataset_progress.activities),1)
        self.assertEqual([self.win.totals_table.horizontalHeaderItem(i).text() for i in range(6)],
                         ['Persona','Caminar','Trotar','Correr','Saltar','Quieto'])
        self.assertEqual(self.win.totals_table.columnCount(),6)
        self.assertEqual(self.win.totals_table.item(1,0).text(),'S02 — Joaquín')
        self.assertEqual(self.win.totals_table.item(1,5).text(),'Pendiente')
        self.assertNotIn('183',self.win.total_label.text())

    def test_finished_event_refreshes_recorded_and_pending_without_periodic_wait(self):
        self.wait_for(lambda:not self.win.dataset_monitor._busy)
        self.win.dataset_monitor.timer.stop()
        seg=make_segment(self.win.root,subject='S01')
        self.win.server.events.put(dict(kind='finished',path=str(seg.path),metrics=seg.meta['metrics']))
        self.win._poll()
        self.wait_for(lambda:row_for(self.win.dataset_progress,'S01').segments==1)
        row=row_for(self.win.dataset_progress,'S01')
        self.assertEqual((row.recorded_s,row.approved_s,row.pending),(10,0,1))
        self.assertEqual(self.win.countdown.text(),'GUARDADO · REVISAR')

    def test_external_review_creation_updates_approval_while_gui_keeps_recording(self):
        make_segment(self.win.root)
        self.win.dataset_monitor.timer.setInterval(50)
        self.wait_for(lambda:row_for(self.win.dataset_progress).pending==1)
        self.win.phase='recording'
        close_review(self.win.root,self.win.root.parent/'dataset_revisado','S03')
        self.wait_for(lambda:row_for(self.win.dataset_progress).approved_s>0)
        self.assertEqual(self.win.phase,'recording')
        self.assertEqual(self.win.totals_table.item(2,1).text(),'Pendiente')
        self.assertEqual(row_for(self.win.dataset_progress).segments,1)

    def test_original_review_updates_automatically_without_changing_selection(self):
        seg=make_segment(self.win.root,subject='S02')
        self.win.dataset_monitor.timer.setInterval(50)
        self.wait_for(lambda:row_for(self.win.dataset_progress,'S02').pending==1)
        review_segment(seg.path,2,2,[],True,'fixture de software')
        self.wait_for(lambda:row_for(self.win.dataset_progress,'S02').approved_s>0)
        self.assertEqual(self.win.person.currentData(),'S01')
        self.assertEqual(row_for(self.win.dataset_progress,'S02').pending,0)

    def test_reading_on_worker_does_not_block_gui_events(self):
        self.wait_for(lambda:not self.win.dataset_monitor._busy)
        self.win.dataset_monitor.timer.stop()
        tracker=self.win.dataset_monitor.worker.tracker
        original=tracker.refresh
        threads=[]
        def slow_read(force=False):
            threads.append(QtCore.QThread.currentThread())
            time.sleep(.3)
            return original(force)
        tracker.refresh=slow_read
        beats=[]
        heartbeat=QtCore.QTimer(self.win,interval=10)
        heartbeat.timeout.connect(lambda:beats.append(time.monotonic()))
        heartbeat.start();self.win.dataset_monitor.refresh(force=True)
        self.wait_for(lambda:bool(threads) and not self.win.dataset_monitor._busy)
        heartbeat.stop()
        self.assertIsNot(threads[0],self.app.thread())
        self.assertGreater(len(beats),10)
        self.assertLess(max(b-a for a,b in zip(beats,beats[1:])),.1)

    def test_only_approved_minimum_colors_whole_row_and_resets(self):
        report=DatasetProgress()
        for seconds,expected in ((179.9999,False),(180,True),(179,False)):
            for row in report.activities:row.approved_s=seconds
            present_progress(self.win.totals_table,self.win.total_label,report)
            self.assertEqual(self.win.totals_table.item(0,1).text(),'✓ 3 min' if expected else 'Pendiente')
            for col in range(6):
                item=self.win.totals_table.item(0,col)
                self.assertEqual(item.background().color().name()==COMPLETE_GREEN,expected)
                if expected:
                    self.assertEqual(item.foreground().color().name(),'#ffffff')
                    self.assertTrue(item.font().bold())
        self.assertEqual(self.win.totals_table.item(2,0).text(),'S03 — Oscar')

    def test_green_row_updates_from_real_review_fixture_and_reverts_on_damage(self):
        seg=make_segment(self.win.root,count=36841)
        self.win.dataset_monitor.timer.setInterval(50)
        self.wait_for(lambda:row_for(self.win.dataset_progress).pending==1)
        close_review(self.win.root,self.win.root.parent/'dataset_revisado','S03')
        self.wait_for(lambda:row_for(self.win.dataset_progress).completed,timeout=8)
        self.assertEqual(self.win.totals_table.item(2,1).background().color().name(),COMPLETE_GREEN)
        self.assertNotEqual(self.win.totals_table.item(2,0).background().color().name(),COMPLETE_GREEN)
        self.assertEqual(self.win.totals_table.item(2,1).text(),'✓ 3 min')
        data=self.win.root.parent/'dataset_revisado/S03/dataset'/seg.sid/'data.csv'
        with data.open('a') as target:target.write('\n')
        self.wait_for(lambda:not row_for(self.win.dataset_progress).completed,timeout=8)
        self.assertEqual(self.win.totals_table.item(2,1).text(),'Pendiente')
        for col in range(6):self.assertNotEqual(self.win.totals_table.item(2,col).background().color().name(),COMPLETE_GREEN)

    def test_small_window_fits_compact_subject_activity_matrix(self):
        self.win.resize(1100,650);self.win.show();QTest.qWait(30)
        table=self.win.totals_table
        self.assertEqual(table.horizontalScrollBar().maximum(),0)
        self.assertGreaterEqual(table.viewport().height(),3*22)
        self.assertLessEqual(table.height(),100)
        self.assertEqual(table.verticalScrollBar().maximum(),0)

if __name__=='__main__':unittest.main()
