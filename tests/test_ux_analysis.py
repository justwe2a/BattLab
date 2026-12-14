"""Run the diagnosis actions against a disposable, real feature-table import."""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from battlab.analysis import RunData
from battlab.ingestion.service import ImportConfig, Ingestion
from battlab.metrics import read_predictions, recompute
from battlab.reliability import perturbed_inputs
from battlab.schemas import ExperimentConfig
from battlab.storage import Store
from battlab.tools import Context, Registry


class FeatureAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix='battlab_ux_analysis_')
        cls.addClassCleanup(tmp.cleanup)
        store = Store(tmp.name)
        cls.registry = Registry(store)
        ingestion = Ingestion(store)
        table = pd.read_csv(ROOT / 'data/samples/synthetic_features.csv')
        # All-numeric IDs exercise accidental CSV coercion on the interval readback.
        table['cell_id'] = [str(i + 10) for i in range(len(table))]
        held = np.random.RandomState(0).permutation(len(table))[:3]
        table.loc[held, 'cell_id'] = ['01', '1', '001']
        content = io.BytesIO(table.to_csv(index=False).encode())
        iid = ingestion.upload('features.csv', content)['import_id']
        config = ImportConfig.model_validate(ingestion.preview(iid)['inferred'])
        cls.card = ingestion.confirm(iid, config)
        exp = store.create_experiment('导入特征诊断', 'local')
        store.execute('UPDATE experiments SET dataset_id=? WHERE id=?', (cls.card['dataset_id'], exp['id']))
        cls.ctx = Context(exp['id'], exp['active_branch_id'])
        cfg = ExperimentConfig(dataset_id=cls.card['dataset_id'], models=['ridge', 'xgboost'],
                               eval_mode='cv5_and_test')
        cls.ridge, cls.tree = cls.registry.engine.run(cls.ctx.experiment_id, cls.ctx.branch_id, cfg)

    def assess(self, module, evaluation='cv5_oof', **kwargs):
        args = dict(run_ids=[self.ridge.run_id], module=module, evaluation=evaluation, literature=False, **kwargs)
        return self.registry.call('run_reliability', args, self.ctx)

    def test_feature_noise_selects_only_observed_columns(self):
        column = self.card['feature_columns'][0]
        for invalid in ([], ['y_true'], ['cell_id'], [column, column]):
            with self.assertRaisesRegex(ValueError, '特征列'):
                self.assess('perturbation', feature_columns=invalid)
        data = RunData(self.registry, self.ridge.run_id, self.ctx)
        changed = perturbed_inputs(self.registry, data, data.test, 'noise', .01, 0, [column])
        pd.testing.assert_frame_equal(changed.drop(columns=column), data.test.drop(columns=column))
        self.assertFalse(changed[column].equals(data.test[column]))
        result = self.assess('perturbation', feature_columns=[column])
        self.assertEqual(result['conformal'], [])
        self.assertIn(self.card['feature_names'][column], result['note'])
        self.assertEqual(result['protocol']['feature_columns'], [column])
        self.assertEqual({p['kind'] for p in result['perturbation']}, {'noise'})
        folder = Path(result['artifacts'][0]['path']).parent
        self.assertTrue((folder / 'perturbation.png').is_file())
        baseline = self.ridge.metrics['cv5_oof'].model_dump()
        self.assertEqual(result['perturbation'][0]['metrics'], baseline)
        for row in result['perturbation']:
            path = folder / row['predictions_file']
            self.assertEqual(recompute(path)['cv5_oof'], row['metrics'])
            if row['strength']:
                self.assertNotEqual(row['metrics']['RMSE'], baseline['RMSE'])

    def test_interval_without_noise_preserves_entity_ids_and_training_protocol(self):
        with self.assertRaisesRegex(ValueError, '独立校准'):
            self.assess('conformal')
        result = self.assess('conformal', 'test')
        self.assertEqual(result['perturbation'], [])
        self.assertEqual([r['target_coverage'] for r in result['conformal']], [.8, .9])
        folder = Path(result['artifacts'][0]['path']).parent
        for row in result['conformal']:
            intervals = read_predictions(folder / row['intervals_file'])
            subset = intervals[intervals.coverage == row['target_coverage']]
            self.assertTrue({'01', '1', '001'} <= set(subset.cell_id))
            self.assertEqual(row['n_cells'], self.card['test_cells'])
            self.assertEqual(row['empirical_coverage'], subset.y_true.between(subset.lower, subset.upper).mean())
        audit = result['calibration_audit'][0]
        self.assertEqual(len(audit['calibration_cell_ids']), 10)
        trained = set(audit['calibration_cell_ids']) | set(audit['fit_cell_ids'])
        self.assertTrue(trained.isdisjoint(audit['evaluation_cell_ids']))

    def test_optional_shap_only_needed_for_interventional_tree_method(self):
        with patch.dict(sys.modules, {'shap': None}):
            with self.assertRaisesRegex(ValueError, '可选依赖 shap'):
                self.registry.call('explain_run', dict(run_id=self.tree.run_id, literature=False), self.ctx)
        result = self.registry.call('explain_run', dict(run_id=self.ridge.run_id, evaluation='test',
                                                       cell_id='001', literature=False), self.ctx)
        self.assertEqual(result['method'], 'exact_linear_interventional')
        self.assertEqual(result['local']['cell_id'], '001')
        self.assertLess(result['additivity_max_error'], 1e-8)
