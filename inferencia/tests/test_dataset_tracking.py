"""Progreso y revisiones con fixtures de software y lectura de datos existentes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'inferencia/raspberry_pi'))
sys.path.insert(0, str(PROJECT/'entrenamiento/herramientas'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_tracking import CAPTURE_TARGET_S, DatasetTracker
from cerrar_revision_dataset import close_review, snapshot
from sessions import Segment, review_segment
from test_capture import block, cfg, summary


def make_segment(root, subject='S03', label='caminar', kind='dataset', protocol='UDP',count=2001):
    seg = Segment(cfg(sujeto=subject, label=label, fs_hz=200, protocol=protocol,
                      tipo_prueba=kind, target_samples=count), 'sensor_real', root)
    for start in range(0, count, 10):
        seg.ingest(block(seg, start, min(10, count-start), block_id=start//10), 1)
    seg.finish(summary(seg, count))
    return seg


def row_for(report, subject='S03', activity='caminar'):
    return next(row for row in report.activities if (row.subject, row.activity) == (subject, activity))


class DatasetTrackingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)/'sensores'
        self.reviews = self.root.parent/'dataset_revisado'
        self.tracker = DatasetTracker(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_table_has_all_people_and_activities(self):
        report = self.tracker.refresh()
        self.assertEqual(len(report.activities), 15)
        self.assertEqual({r.subject for r in report.activities}, {'S01','S02','S03'})
        self.assertTrue(all(r.missing_s == 180 and r.pending == 0 for r in report.activities))
        self.assertIsNone(self.tracker.refresh())

    def test_pending_capture_counts_recorded_but_never_candidate_or_stale_useful(self):
        seg = make_segment(self.root)
        meta = json.loads((seg.path/'metadata.json').read_text())
        meta['metrics']['useful_s'] = 999  # Un estado pendiente no aprueba por tener esta métrica.
        (seg.path/'metadata.json').write_text(json.dumps(meta))
        row = row_for(self.tracker.refresh())
        self.assertEqual((row.recorded_s, row.approved_s, row.pending, row.segments), (10, 0, 1, 1))
        self.assertFalse(row.completed)

    def test_derived_review_is_read_once_without_double_counting_or_writing(self):
        seg = make_segment(self.root)
        before = snapshot(self.root)
        self.tracker.refresh()
        close_review(self.root, self.reviews, 'S03')
        sealed = snapshot(self.reviews)
        report = self.tracker.refresh()
        row = row_for(report)
        self.assertFalse(report.issues)
        self.assertEqual(row.segments, 1)
        self.assertEqual(row.recorded_s, 10)
        self.assertAlmostEqual(row.approved_s, 6)
        self.assertEqual(row.pending, 0)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(snapshot(self.reviews), sealed)
        self.assertEqual(json.loads((seg.path/'metadata.json').read_text())['review']['status'], 'pending')
        with patch('dataset_reviews.hashlib.sha256', side_effect=AssertionError('Hash innecesario')):
            self.assertIsNone(self.tracker.refresh())
            self.assertAlmostEqual(row_for(self.tracker.refresh(force=True)).approved_s, 6)

    def test_original_approval_and_rejection_detected_without_restart(self):
        seg = make_segment(self.root, subject='S01', protocol='TCP')
        self.tracker.refresh()
        review_segment(seg.path, 2, 2, [], True, 'fixture de software')
        self.assertAlmostEqual(row_for(self.tracker.refresh(), 'S01').approved_s, 6)
        review_segment(seg.path, 2, 2, [], False, 'fixture rechazada')
        row = row_for(self.tracker.refresh(), 'S01')
        self.assertEqual((row.approved_s, row.pending, row.segments), (0, 0, 1))

    def test_newer_explicit_original_rejection_overrides_old_copy(self):
        seg = make_segment(self.root)
        close_review(self.root, self.reviews, 'S03')
        review_segment(seg.path, 2, 2, [], False, 'revision posterior de fixture')
        row = row_for(self.tracker.refresh())
        self.assertEqual((row.approved_s, row.pending, row.segments), (0, 0, 1))

    def test_pilot_comparison_nonreal_and_legacy_rate_do_not_mix(self):
        make_segment(self.root, kind='piloto')
        make_segment(self.root, kind='comparacion')
        real = make_segment(self.root, subject='S02')
        meta = json.loads((real.path/'metadata.json').read_text())
        meta['fs_hz'] = 50
        (real.path/'metadata.json').write_text(json.dumps(meta))
        fake = make_segment(self.root)
        meta = json.loads((fake.path/'metadata.json').read_text())
        meta['source'] = 'software_fixture'
        (fake.path/'metadata.json').write_text(json.dumps(meta))
        before = snapshot(self.root)
        report = self.tracker.refresh()
        self.assertTrue(all(r.segments == 0 for r in report.activities))
        self.assertEqual(len(report.issues), 1)
        self.assertIn('50 Hz', report.issues[0])
        self.assertEqual(snapshot(self.root), before)

    def test_180_is_approval_threshold_and_183_is_total_capture_target(self):
        seg = make_segment(self.root)
        meta = json.loads((seg.path/'metadata.json').read_text())
        meta['metrics']['recorded_s'] = CAPTURE_TARGET_S
        for status, useful, completed in [('pending', 183, False), ('approved', 179.9999, False), ('approved', 180, True)]:
            meta['review']['status'] = status
            meta['metrics']['useful_s'] = useful
            (seg.path/'metadata.json').write_text(json.dumps(meta))
            row = row_for(self.tracker.refresh())
            self.assertEqual(row.completed, completed)
            self.assertEqual(row.recorded_s, 183)
            if status == 'pending': self.assertEqual(row.approved_s, 0)
        self.assertEqual(CAPTURE_TARGET_S, 183)

    def test_damaged_or_deleted_review_removes_credit_and_keeps_capture_pending(self):
        seg = make_segment(self.root)
        close_review(self.root, self.reviews, 'S03')
        self.assertGreater(row_for(self.tracker.refresh()).approved_s, 0)
        data = self.reviews/'S03/dataset'/seg.sid/'data.csv'
        with data.open('a') as target: target.write('\n')
        report = self.tracker.refresh()
        self.assertTrue(report.issues)
        self.assertEqual((row_for(report).approved_s, row_for(report).pending), (0, 1))
        (self.reviews/'S03/revision.json').unlink()
        self.assertEqual(row_for(self.tracker.refresh()).approved_s, 0)

    def test_changed_original_raw_cannot_borrow_approval(self):
        seg = make_segment(self.root)
        close_review(self.root, self.reviews, 'S03')
        self.tracker.refresh()
        with (seg.path/'raw.csv').open('a') as target: target.write('\n')
        report = self.tracker.refresh()
        self.assertTrue(report.issues)
        self.assertEqual((row_for(report).approved_s, row_for(report).pending), (0, 1))

    def test_invalid_metadata_and_unconfirmed_approval_fail_without_crash(self):
        seg = make_segment(self.root)
        meta = json.loads((seg.path/'metadata.json').read_text())
        meta['review']['status'] = 'approved'
        meta['completed'] = False
        (seg.path/'metadata.json').write_text(json.dumps(meta))
        self.assertEqual(row_for(self.tracker.refresh()).pending, 1)
        (seg.path/'metadata.json').write_text('{')
        report = self.tracker.refresh()
        self.assertTrue(report.issues)
        self.assertTrue(all(r.approved_s == 0 for r in report.activities))

    def test_existing_oscar_review_and_all_originals_are_compatible_read_only(self):
        # Regresión con los archivos ya existentes: no crea ni aprueba capturas.
        source = PROJECT/'sensores'
        reviews = PROJECT/'dataset_revisado'
        if not (reviews/'S03/revision.json').exists():
            self.skipTest('No está instalada la revisión real de Oscar en este equipo.')
        before = snapshot(source), snapshot(reviews)
        report = DatasetTracker(source).refresh()
        self.assertFalse(report.issues)
        expected = {'caminar':190.069104, 'trotar':180.258721, 'correr':180.316944,
                    'saltar':180.402942, 'quieto':189.758338}
        self.assertGreaterEqual(sum(r.segments for r in report.activities if r.subject == 'S03'), 18)
        for activity, value in expected.items():
            row = row_for(report, activity=activity)
            self.assertAlmostEqual(row.approved_s, value, places=5)
            self.assertTrue(row.completed)
            self.assertEqual((row.pending, row.missing_s), (0, 0))
        self.assertEqual((snapshot(source), snapshot(reviews)), before)


if __name__ == '__main__':
    unittest.main()
