"""Recuperación de muestras recibidas: fixtures, sin validar un sensor físico."""
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inferencia/raspberry_pi'))
sys.path.insert(0,str(ROOT/'entrenamiento/herramientas'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sessions import Segment,assess,review_segment,G
from cerrar_revision_dataset import close_review,iter_reviewed_windows,snapshot
from dataset_tracking import DatasetTracker
from review_evidence import verified_partial_recovery
from test_capture import cfg,block,summary


class PartialReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'sensores';self.dest=self.root.parent/'dataset_revisado'
        self.seg=Segment(cfg(sujeto='S01',label='correr',tipo_prueba='dataset',protocol='UDP',fs_hz=200,target_samples=2001),'sensor_real',self.root)
        for start in range(0,1970,10):
            if start==700:continue
            message=block(self.seg,start,10,block_id=start//10)
            if start==900:message['samples'][0][2]=8*G
            self.seg.ingest(message,1)
        self.seg.finish(summary(self.seg,2001,samples_sent=1970,packets_sent=197,transport_ok=False,stopped=True))
        self.evidence={self.seg.sid:dict(basis='Confirmación del operador de la fixture: actividad hasta el fallo.',
            activity_continued_until_failure=True,trim_end_s=0)}

    def tearDown(self):self.tmp.cleanup()

    def test_default_rejection_is_preserved_and_partial_is_explicit(self):
        before=snapshot(self.root)
        self.assertEqual(self.seg.meta['metrics']['candidate_s'],0)
        with self.assertRaises(ValueError):close_review(self.root,self.dest,'S01')
        with self.assertRaises(ValueError):review_segment(self.seg.path,2,0,[],True,'no permitir en original')
        report=close_review(self.root,self.dest,'S01',self.evidence)
        revised=json.loads((self.dest/'S01/dataset'/self.seg.sid/'metadata.json').read_text())
        self.assertFalse(revised['device_summary']['transport_ok'])
        self.assertTrue(revised['device_summary']['stopped'])
        self.assertTrue(verified_partial_recovery(revised))
        self.assertGreater(revised['metrics']['useful_s'],7)
        self.assertLess(revised['metrics']['useful_s'],8)
        self.assertEqual(revised['metrics']['lost_transport'],10)
        self.assertEqual(report['sessions'][0]['acquired_not_sent'],31)
        self.assertEqual(snapshot(self.root),before)
        self.assertEqual(json.loads((self.seg.path/'metadata.json').read_text())['review']['status'],'pending')
        windows=list(iter_reviewed_windows(self.dest))
        self.assertTrue(windows)
        for meta,window in windows:
            ids=[int(r['sample_id']) for r in window]
            self.assertEqual(len(ids),400)
            self.assertEqual(ids,list(range(ids[0],ids[0]+400)))
            self.assertTrue(all(i not in range(700,710) and i!=900 and i<1970 for i in ids))
            self.assertTrue(all(abs(float(r['ax']))<7.84 for r in window))
        row=next(r for r in DatasetTracker(self.root).refresh().activities if r.subject=='S01' and r.activity=='correr')
        self.assertAlmostEqual(row.approved_s,revised['metrics']['useful_s'])
        self.assertEqual(row.pending,0)

    def test_invalid_evidence_cannot_remove_transitions(self):
        wrong=copy.deepcopy(self.evidence);wrong[self.seg.sid].pop('activity_continued_until_failure')
        with self.assertRaises(ValueError):close_review(self.root,self.dest,'S01',wrong)
        self.assertFalse((self.dest/'S01').exists())

    def test_require_complete_does_not_publish_short_review(self):
        with self.assertRaises(ValueError):close_review(self.root,self.dest,'S01',self.evidence,require_complete=True)
        self.assertFalse((self.dest/'S01').exists())

    def test_cannot_reuse_review_with_different_recovery_evidence(self):
        close_review(self.root,self.dest,'S01',self.evidence)
        changed=copy.deepcopy(self.evidence);changed[self.seg.sid]['trim_end_s']=1
        with self.assertRaises(ValueError):close_review(self.root,self.dest,'S01',changed)

    def test_unverified_marker_never_admits_the_original(self):
        meta=copy.deepcopy(self.seg.meta);meta['partial_recovery']={'status':'verified_received_samples','version':1}
        self.assertFalse(verified_partial_recovery(meta))
        with (self.seg.path/'raw.csv').open() as source:rows=list(csv.DictReader(source))
        self.assertEqual(assess(rows,meta)[1]['candidate_s'],0)


if __name__=='__main__':unittest.main()
