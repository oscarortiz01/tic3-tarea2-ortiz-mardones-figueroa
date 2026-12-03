import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'inferencia/raspberry_pi'));sys.path.insert(0,str(ROOT/'entrenamiento/herramientas'))
from classification_inputs import acceleration_window
from preparar_dataset_parte_a import partition_plan


class AccelerationPreparationTests(unittest.TestCase):
    def test_gyroscope_is_not_an_input(self):
        rows=[dict(ax=.1,ay=.2,az=1,gyr_x_rads=0,gyr_y_rads=0,gyr_z_rads=0) for _ in range(400)]
        baseline=acceleration_window(rows)
        for row in rows:row.update(gyr_x_rads=float('nan'),gyr_y_rads=1e30,gyr_z_rads=-1e30)
        self.assertTrue(np.array_equal(acceleration_window(rows),baseline))
        self.assertEqual(baseline.shape,(400,3))
        with self.assertRaises(ValueError):acceleration_window(rows[:399])
        rows[0]['ax']=float('nan')
        with self.assertRaises(ValueError):acceleration_window(rows)

    def test_grouped_random_and_subject_partitions_never_split_overlapping_sessions(self):
        subjects=[];sessions=[];labels=[]
        for person in ('S01','S02','S03'):
            for label in ('caminar','correr','quieto'):
                subjects.extend([person]*5);sessions.extend([person+'_'+label]*5);labels.extend([label]*5)
        plan=partition_plan(subjects,sessions,labels)
        self.assertEqual(plan,partition_plan(subjects,sessions,labels))
        for fold in [plan['random_grouped_by_session']]+plan['leave_one_subject_out']:
            self.assertFalse(set(fold['train_sessions'])&set(fold['test_sessions']))
            self.assertEqual(set(fold['train_indices'])|set(fold['test_indices']),set(range(len(subjects))))
            self.assertTrue(all(counts['train'] and counts['test'] for counts in fold['class_counts'].values()))
        for fold in plan['leave_one_subject_out']:
            self.assertEqual(fold['test_subjects'],[fold['held_out_subject']])
            self.assertNotIn(fold['held_out_subject'],fold['train_subjects'])


if __name__=='__main__':unittest.main()
