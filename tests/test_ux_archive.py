"""Historical answers use the requested models, split and verifiable run locations."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from battlab.archive import ArchiveInput, query_archive
from battlab.ingestion.service import ImportConfig, Ingestion
from battlab.metrics import recompute
from battlab.orchestration.agent import Agent
from battlab.routing.service import Router
from battlab.schemas import ChatInput, CreateExperiment
from battlab.storage import Store
from battlab.tools import Context


class ReadOnlyArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix='battlab_archive_')
        cls.addClassCleanup(tmp.cleanup)
        cls.store = Store(tmp.name)
        service = Ingestion(cls.store)
        source = ROOT / 'data/samples/synthetic_features.csv'
        with source.open('rb') as stream:
            iid = service.upload(source.name, stream)['import_id']
        inferred = service.preview(iid)['inferred']
        cls.sid = service.confirm(iid, ImportConfig.model_validate(inferred))['dataset_id']
        cls.agent = Agent(cls.store)
        cls.exp = cls.agent.create(CreateExperiment(mode='local', dataset_id=cls.sid))
        ctx = Context(cls.exp['id'],cls.exp['active_branch_id'])
        config = dict(dataset_id=cls.sid, models=['dummy','ridge'], eval_mode='cv5_and_test')
        cls.agent.registry.call('run_experiment', {'config':config}, ctx)
        cls.original = cls.store.snapshot(cls.exp['id'])['runs']
        cls.agent.registry.call('create_branch', {'description':'仅做折外验证'}, ctx)
        cls.agent.registry.call('run_experiment', {'config':dict(config,models=['ridge'],eval_mode='cv5')},ctx)

    def setUp(self):
        # Exercise rule-only fallback, including machines without a router installation.
        self.enterContext(patch('battlab.routing.service.ROUTER',Router()))
        self.enterContext(patch('battlab.routing.service.router_installed',return_value=False))

    def test_test_only_query_covers_both_models_and_preserves_state(self):
        eid = self.exp['id']
        other = self.agent.create(CreateExperiment(mode='local',dataset_id=self.sid))
        plan = self.agent.recommend(other['id'],other['active_branch_id']).plan
        before = self.store.snapshot(other['id'])
        answer = self.agent.chat(other['id'],ChatInput(message='只比较历史 dummy 和 ridge 测试结果，不重跑'))
        self.assertIn('Dummy',answer.message)
        self.assertIn('Ridge',answer.message)
        self.assertNotIn('五折',answer.message)
        self.assertEqual(len(answer.citations),2)
        self.assertEqual({c['model'] for c in answer.citations},{'dummy','ridge'})
        for c in answer.citations:
            self.assertEqual(c['experiment_id'],eid)
            self.assertEqual(c['branch_id'],self.exp['active_branch_id'])
            self.assertEqual(c['branch_description'],'初始分支')
            self.assertEqual(c['evaluation'],'test')
            self.assertNotIn('五折',c['excerpt'])
        after = self.store.snapshot(other['id'])
        self.assertEqual(after['pending_plan']['version'],plan.version)
        for key in ('runs','artifacts','branches','state','active_branch_id','pending_plan'):
            self.assertEqual(after[key],before[key])
        self.assertEqual(self.store.rows('SELECT id FROM llm_calls'),[])
        for run in after['messages'][-1]['payload']['metric_runs']:
            row = self.store.get('runs',run['run_id'])
            actual = recompute(Path(row['path'])/'predictions.csv')
            self.assertEqual(run['metrics'],{'test':actual['test']})

    def test_filter_before_limit_and_report_unavailable_split(self):
        request = ArchiveInput(dataset_id=self.sid,model='ridge',evaluation='test',limit=1)
        out = query_archive(self.store, request)
        self.assertEqual([r['run_id'] for r in out.runs],[r['id'] for r in self.original if r['model']=='ridge'])
        q = ChatInput(message='只查当前分支历史 Ridge 和 Dummy 的留出测试成绩，不训练')
        answer = self.agent.readonly_chat(self.exp['id'],q)
        self.assertIn('未找到',answer.message)
        self.assertIn('Ridge · 留出测试',answer.message)
        self.assertIn('Dummy · 留出测试',answer.message)
        self.assertFalse(answer.citations)
        self.assertNotIn('五折',answer.message)

    def test_cv_only_does_not_substitute_holdout(self):
        msg = '只比较历史 Ridge 和 XGBoost 五折结果，不重跑'
        answer = self.agent.chat(self.exp['id'],ChatInput(message=msg))
        self.assertIn('XGBoost · 五折交叉验证',answer.message)
        self.assertNotIn('留出测试',answer.message)
        self.assertEqual({c['evaluation'] for c in answer.citations},{'cv5_oof'})
        self.assertEqual({c['branch_description'] for c in answer.citations},{'初始分支','仅做折外验证'})
        self.assertIsNone(answer.plan)
