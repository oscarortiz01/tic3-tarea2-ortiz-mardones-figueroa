"""Technical review with synthetic fixtures, never physical validation."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'entrenamiento/herramientas'))
sys.path.insert(0, str(PROJECT/'inferencia/raspberry_pi'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cerrar_revision_dataset import close_review, iter_reviewed_windows, snapshot
from sessions import G, Segment
from test_capture import block, cfg, summary


class ReviewedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = Path(self.tmp.name)/'sensores'
        self.dest = Path(self.tmp.name)/'dataset_revisado'

    def tearDown(self):
        self.tmp.cleanup()

    def make_segment(self, subject='S03', label='saltar', exclusions=True):
        n = 2001
        seg = Segment(cfg(sujeto=subject, label=label, fs_hz=200, protocol='UDP',
                          tipo_prueba='dataset', target_samples=n), 'sensor_real', self.source)
        for start in range(0, n, 10):
            msg = block(seg, start, min(10, n-start), block_id=start//10)
            if exclusions:
                msg['samples'] = [s for s in msg['samples'] if not 1200 <= s[0] < 1210]
                for sample in msg['samples']:
                    if sample[0] == 700:
                        sample[3] = -8*G
                    if sample[0] == 701:
                        sample[3] = -7.9*G
            if msg['samples']:
                seg.ingest(msg, 1)
        seg.finish(summary(seg, n))
        return seg

    def test_review_preserves_originals_and_cuts_clipping_and_packet_gaps(self):
        seg = self.make_segment()
        before = snapshot(self.source)
        report = close_review(self.source, self.dest, 'S03')
        self.assertEqual(snapshot(self.source), before)
        self.assertEqual(json.loads((seg.path/'metadata.json').read_text())['review']['status'], 'pending')
        revised = self.dest/'S03/dataset'/seg.sid
        meta = json.loads((revised/'metadata.json').read_text())
        self.assertEqual(meta['review']['status'], 'approved')
        self.assertEqual(meta['original_review']['status'], 'pending')
        self.assertEqual(meta['metrics']['lost_transport'], 10)
        self.assertEqual(meta['metrics']['omitted_samples'], 0)
        self.assertEqual((seg.path/'raw.csv').read_bytes(), (revised/'raw.csv').read_bytes())
        self.assertNotEqual((seg.path/'raw.csv').stat().st_ino, (revised/'raw.csv').stat().st_ino)
        with (revised/'data.csv').open() as source:
            data = {int(r['sample_id']):r for r in csv.DictReader(source)}
        self.assertEqual(float(data[700]['ay']), -8)
        self.assertEqual(data[700]['useful_validated'], '0')
        self.assertEqual(data[701]['useful_validated'], '0')
        with (self.dest/'S03/exclusiones_rango.csv').open() as source:
            ranges = list(csv.DictReader(source))
        self.assertEqual([r['classification'] for r in ranges],
                         ['recorte_en_fondo_de_escala', 'umbral_preventivo_98pct'])
        windows = list(iter_reviewed_windows(self.dest))
        self.assertEqual(len(windows), report['windows'])
        self.assertGreater(len(windows), 0)
        for meta, window in windows:
            ids = [int(r['sample_id']) for r in window]
            self.assertEqual(len(ids), 400)
            self.assertEqual(ids, list(range(ids[0], ids[0]+400)))
            self.assertTrue(all(i not in (700,701) and not 1200 <= i < 1210 for i in ids))
            self.assertEqual(len({r['valid_span_id'] for r in window}), 1)
        self.assertFalse(report['dataset_complete'])  # Short fixtures cannot satisfy 180 s.

    def test_second_subject_and_idempotence_keep_reviews_separate(self):
        self.make_segment()
        self.make_segment(subject='S01', label='quieto', exclusions=False)
        before = snapshot(self.source)
        first = close_review(self.source, self.dest, 'S03')
        sealed = snapshot(self.dest/'S03')
        self.assertEqual(close_review(self.source, self.dest, 'S03'), first)
        close_review(self.source, self.dest, 'S01')
        self.assertEqual(snapshot(self.dest/'S03'), sealed)
        self.assertEqual(snapshot(self.source), before)
        self.assertEqual({m['sujeto'] for m,w in iter_reviewed_windows(self.dest)}, {'S01','S03'})
        self.assertEqual({m['sujeto'] for m,w in iter_reviewed_windows(self.dest,['S01'])}, {'S01'})
        with self.assertRaises(ValueError):
            close_review(self.source, self.dest, 'S02')
        self.assertFalse((self.dest/'S02').exists())

    def test_corrupt_review_and_modified_sources_are_not_silently_reused(self):
        seg = self.make_segment()
        close_review(self.source, self.dest, 'S03')
        data = self.dest/'S03/dataset'/seg.sid/'data.csv'
        with data.open('a') as target:
            target.write('\n')
        with self.assertRaises(ValueError):
            list(iter_reviewed_windows(self.dest))
        with self.assertRaises(ValueError):
            close_review(self.source, self.dest, 'S03')
        with (seg.path/'eventos.jsonl').open('a') as target:
            target.write('{"event":"software_fixture_change"}\n')
        with self.assertRaises(ValueError):
            close_review(self.source, self.dest, 'S03')

    def test_nested_output_and_wrong_parameters_are_rejected(self):
        seg = self.make_segment()
        with self.assertRaises(ValueError):
            close_review(self.source, self.source/'derivados', 'S03')
        meta = json.loads((seg.path/'metadata.json').read_text())
        meta['range_g'] = 16
        (seg.path/'metadata.json').write_text(json.dumps(meta))
        before = snapshot(self.source)
        with self.assertRaises(ValueError):
            close_review(self.source, self.dest, 'S03')
        self.assertEqual(snapshot(self.source), before)
        self.assertFalse((self.dest/'S03').exists())


if __name__ == '__main__':
    unittest.main()
