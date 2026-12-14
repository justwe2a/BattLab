"""User-selected models and evaluation scope survive planning, edits and execution."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from battlab.ingestion.service import ImportConfig, Ingestion
from battlab.metrics import recompute
from battlab.orchestration.agent import Agent, adjust
from battlab.schemas import ChatInput, CreateExperiment, ExperimentConfig, PlanUpdate
from battlab.storage import Store


class PlanConstraints(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='battlab_constraints_')
        self.addCleanup(self.folder.cleanup)
        self.store = Store(self.folder.name)
        self.agent = Agent(self.store)

    def test_scoped_exclusions_and_opt_in(self):
        base = ExperimentConfig(models=['ridge', 'xgboost', 'lightgbm'],
                                despike_capacity=True, eval_mode='cv5_and_test')
        for text in ('别用 XGBoost 和 LightGBM，测试集先不要用',
                     'Ridge，排除 XGBoost、LightGBM，不评估留出测试',
                     'Ridge 保留，不要选择 XGBoost，不使用留出的测试集',
                     'Ridge only, skip XGBoost and LightGBM, CV only',
                     'Ridge, cross-validation only',
                     'Ridge, do not evaluate on the test set'):
            with self.subTest(text=text):
                cfg = adjust(base, text)
                self.assertEqual(cfg.models, ['ridge'])
                self.assertEqual(cfg.eval_mode, 'cv5')
                self.assertTrue(cfg.despike_capacity)
        only = adjust(base, 'Ridge 只做五折')
        for text in ('运行 Ridge，别把 XGBoost 加进来，不要在测试集上评估',
                     '运行 Ridge，XGBoost 不要用，别看留出集'):
            self.assertEqual(adjust(base, text), only)
        for text in ('不要开启容量去尖峰','别用去尖峰','禁止做去尖峰'):
            self.assertFalse(adjust(base, text).despike_capacity)
        for text in ('现在加上留出测试', 'include the test set', 'cv5_and_test'):
            self.assertEqual(adjust(only, text).eval_mode, 'cv5_and_test')
        self.assertEqual(adjust(only, '再加 XGBoost').models, ['ridge', 'xgboost'])
        self.assertEqual(adjust(only, '测试一个新方法').eval_mode, 'cv5')
        with self.assertRaisesRegex(ValueError, '至少一个'):
            adjust(only, '去掉 Ridge')

    def test_actual_csv_run_has_no_test_predictions_and_branch_inherits_scope(self):
        ingestion = Ingestion(self.store)
        sample = ROOT / 'data/samples/synthetic_features.csv'
        with sample.open('rb') as source:
            iid = ingestion.upload(sample.name, source)['import_id']
        card = ingestion.confirm(iid, ImportConfig.model_validate(ingestion.preview(iid)['inferred']))
        eid = self.agent.create(CreateExperiment(mode='local', dataset_id=card['dataset_id']))['id']
        mixed = self.agent.chat(eid, ChatInput(message='请用 Ridge 做寿命预测，不要专家评审')).plan
        self.assertEqual(mixed.config.models, ['ridge'])
        self.assertFalse(mixed.auto_review)
        for text in ('Ridge 只做五折，不要看测试集', 'Ridge，别用 XGBoost，只做 CV'):
            plan = self.agent.chat(eid, ChatInput(message=text)).plan
            self.assertEqual(plan.config.eval_mode, 'cv5')
            self.assertEqual(plan.config.models, ['ridge'])
            self.assertNotIn('测试', plan.goal)
        self.agent.confirm(eid, branch_id=plan.branch_id, plan_version=plan.version)
        run, = self.store.snapshot(eid)['runs']
        path = Path(run['path'])
        self.assertEqual(run['model'], 'ridge')
        self.assertEqual(set(recompute(path / 'predictions.csv')), {'cv5_oof'})
        self.assertIsNone(json.loads((path / 'run.json').read_text(encoding='utf-8'))['test_fit'])
        child = self.agent.chat(eid, ChatInput(message='新建分支，调整目标变换为 log_zscore')).plan
        self.assertNotEqual(child.branch_id, plan.branch_id)
        self.assertEqual(child.config.models, ['ridge'])
        self.assertEqual(child.config.eval_mode, 'cv5')
        self.assertEqual(len(self.store.snapshot(eid)['runs']), 1)
        self.assertEqual(self.store.rows('SELECT * FROM llm_calls'), [])

    def test_cloud_planner_contract_and_form_edits(self):
        # Supply contradictory planner JSON to exercise the post-response contract offline.
        eid = self.agent.create(CreateExperiment(mode='local'))['id']
        self.store.execute("UPDATE experiments SET mode='deepseek' WHERE id=?", (eid,))
        proposed = {'goal': 'stale', 'config': {'models': ['xgboost'], 'eval_mode': 'cv5_and_test'}}
        self.agent._llm = SimpleNamespace(call=lambda *a, **kw: SimpleNamespace(content=json.dumps(proposed)))
        plan = self.agent._plan(eid, '深度档，Ridge，不用 XGBoost，不看测试集，不要专家评审')
        self.assertFalse(plan.auto_review)
        plan = self.agent._plan(eid, '模型保持不变，开启去尖峰', plan)
        self.assertTrue(plan.config.despike_capacity)
        plan = self.agent._plan(eid, '只做 CV，继续用 Ridge', plan)
        self.assertTrue(plan.config.despike_capacity)
        self.assertEqual(plan.config.eval_mode, 'cv5')
        self.assertEqual(plan.config.models, ['ridge'])
        changed = self.agent._plan(eid, '改用 XGBoost，加上留出测试', plan)
        self.assertIn('留出测试', changed.goal)
        self.assertIn('XGBoost', changed.goal)
        self.assertNotIn('Ridge', changed.goal)
        form = self.agent.update_plan(eid, PlanUpdate(branch_id=changed.branch_id,
            plan_version=changed.version, config=plan.config))
        self.assertEqual(form.goal, plan.goal)
        self.assertEqual(self.store.snapshot(eid)['pending_plan']['goal'], form.goal)
        self.assertFalse(self.store.snapshot(eid)['runs'])
