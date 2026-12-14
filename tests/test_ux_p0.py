"""Workbench requests must respect local-only mode, consent and analysis scope."""
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from battlab.llm import LLM, available
from battlab.metrics import recompute
from battlab.schemas import ExperimentConfig, Plan
from battlab.storage import Store
from battlab.tools import Context


class WorkbenchScope(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, DEEPSEEK_API_KEY='offline-test-key',
                                     DEEPSEEK_BASE_URL='http://127.0.0.1:1'))
        self.assertTrue(available())
        # TestClient uses its in-process ASGI transport. No SDK request may leave it.
        self.transport = self.enterContext(patch('openai.OpenAI.request',
                                                  side_effect=AssertionError('unexpected SDK request')))
        self.enterContext(patch('battlab.knowledge.runtime.qdrant_online', return_value=False))
        self.enterContext(patch('battlab.routing.service.ROUTER.ensure', side_effect=ImportError))
        self.store = Store(self.enterContext(TemporaryDirectory(prefix='battlab_p0_')))
        # main.py creates its default app on import. Bind even that instance to the test store.
        with patch('battlab.storage.Store', return_value=self.store), patch.object(sys, 'path', sys.path.copy()):
            app = runpy.run_path(str(ROOT / 'apps/api/main.py'))['app']
        self.client = self.enterContext(TestClient(app))
        self.registry = app.state.agent.registry
        self.agent = app.state.agent
        sample = ROOT / 'data/samples/synthetic_features.csv'
        with sample.open('rb') as source:
            iid = self.client.post('/api/imports', files={'file': (sample.name, source)}).json()['import_id']
        inferred = self.client.get(f'/api/imports/{iid}/preview').json()['inferred']
        card = self.client.post(f'/api/imports/{iid}/confirm', json=inferred).json()
        self.sid = card['dataset_id']
        exp = self.client.post('/api/experiments', json={'dataset_id': self.sid}).json()
        self.assertEqual(exp['mode'], 'local')
        self.eid, self.bid = exp['id'], exp['active_branch_id']
        self.url = '/api/experiments/' + self.eid

    def tearDown(self):
        self.transport.assert_not_called()
        self.assertEqual(self.store.rows('SELECT id FROM llm_calls'), [])
        self.assertEqual(self.store.rows('SELECT id FROM background_tasks'), [])

    def test_local_blocks_llm_review_and_custom_code_before_submission(self):
        with self.assertRaisesRegex(ValueError, '本地'):
            LLM(self.store).call(self.eid, [{'role': 'user', 'content': 'hello'}])
        with self.assertRaisesRegex(ValueError, '本地'):
            self.registry.call('run_expert_review', {}, Context(self.eid, self.bid))
        self.assertEqual(self.client.post(self.url + '/review', json={}).status_code, 400)
        reply = self.client.post(self.url + '/chat', json={'message': '请发起专家评审'}).json()
        self.assertIn('本地', reply['message'])
        plan = self.client.post(self.url + '/chat', json={'message': 'Ridge 对比自定义随机森林，深度档'}).json()['plan']
        self.assertTrue(plan['custom_request'])
        self.assertFalse(plan['auto_review'])
        for suffix in ('/confirm', '/confirm?background=false'):
            result = self.client.post(self.url + suffix, json={'branch_id': self.bid, 'plan_version': plan['version']})
            self.assertEqual(result.status_code, 400)
            self.assertIn('本地', result.json()['detail'])
        exp = self.store.snapshot(self.eid)
        self.assertEqual(exp['runs'], [])
        self.assertEqual(exp['pending_plan'], plan)

    def test_review_mentions_in_cloud_mode_do_not_authorize_actions(self):
        result = self.client.patch(self.url + '/mode', json={'mode': 'deepseek', 'cloud_consent': True})
        self.assertEqual(result.json()['mode'], 'deepseek')
        for text in ('不要启动专家评审', '专家评审，暂时不要执行', '专家评审 暂时不要做',
                     '介绍一下专家评审', '专家评审怎么收费？', 'What is expert review?'):
            with self.subTest(text=text):
                body = self.client.post(self.url + '/chat', json={'message': text}).json()
                self.assertIsNone(body['plan'])
                self.assertEqual(body['events'], [])
                self.assertIn('评审', body['message'])
        self.assertEqual(self.store.snapshot(self.eid)['runs'], [])
        plan = self.agent.save_plan(self.eid, Plan(goal='对比基线', tier='deep', auto_review=True,
            config=ExperimentConfig(dataset_id=self.sid, models=['ridge', 'xgboost'])))
        updated = self.client.post(self.url + '/chat', json={'message': '不要专家评审，只查历史'}).json()
        self.assertIn('历史已核验实验数据', updated['message'])
        self.assertFalse(updated['plan']['auto_review'])
        self.assertGreater(updated['plan']['version'], plan.version)
        edit = self.client.post(self.url + '/chat', json={'message': '去掉 XGBoost，只做 CV，不要专家评审'}).json()
        self.assertEqual(edit['plan']['config']['models'], ['ridge'])
        self.assertFalse(edit['plan']['auto_review'])

    def test_post_training_interpretation_cannot_request_new_work(self):
        self.client.patch(self.url + '/mode', json={'mode':'deepseek','cloud_consent':True})
        plan = self.agent.save_plan(self.eid, Plan(goal='单次训练',
            config=ExperimentConfig(dataset_id=self.sid, models=['ridge'])))
        denied = {'run_experiment', 'run_custom_code', 'create_branch', 'run_expert_review', 'run_reliability'}
        # A model can emit a function name not in its tool list. Exercise both boundaries.
        from openai.types.chat.chat_completion_message_function_tool_call import ChatCompletionMessageFunctionToolCall
        calls = [ChatCompletionMessageFunctionToolCall(id=str(i), type='function',
                 function={'name':name, 'arguments':'{}'}) for i,name in enumerate(sorted(denied))]
        responses = [SimpleNamespace(content=None,tool_calls=calls), SimpleNamespace(content='仅解读。',tool_calls=[])]
        with patch.object(self.agent.llm, 'call', side_effect=responses) as llm:
            response = self.agent.confirm(self.eid, branch_id=self.bid, plan_version=plan.version)
        offered = {t['function']['name'] for t in llm.call_args_list[0].kwargs['tools']}
        self.assertFalse(offered & denied)
        self.assertEqual([e['tool'] for e in response.events if e['status']=='started'],
                         ['run_experiment', 'plot_artifacts', 'plot_artifacts'])
        self.assertEqual(len(self.store.snapshot(self.eid)['runs']), 1)
        self.assertEqual(len(self.store.snapshot(self.eid)['branches']), 1)

    def test_upload_consent_required_on_create_and_every_switch_to_cloud(self):
        payload = {'dataset_id': self.sid, 'mode': 'deepseek'}
        denied = self.client.post('/api/experiments', json=payload)
        self.assertEqual(denied.status_code, 400)
        self.assertEqual(len(self.client.get('/api/experiments').json()), 1)
        created = self.client.post('/api/experiments', json={**payload, 'cloud_consent': True})
        self.assertEqual(created.json()['mode'], 'deepseek')
        url = self.url + '/mode'
        for invalid in ({}, {'cloud_consent': False}, {'cloud_consent': 'false'}):
            self.assertEqual(self.client.patch(url, json={'mode': 'deepseek', **invalid}).status_code, 400)
            self.assertEqual(self.store.snapshot(self.eid)['mode'], 'local')
        self.assertEqual(self.client.patch(url, json={'mode': 'deepseek', 'cloud_consent': True}).status_code, 200)
        self.assertEqual(self.client.patch(url, json={'mode': 'local'}).status_code, 200)
        self.assertEqual(self.client.patch(url, json={'mode': 'deepseek'}).status_code, 400)

    def test_analysis_uses_selected_run_and_split_or_refuses_stale_selection(self):
        def fit(model, mode):
            cfg = ExperimentConfig(dataset_id=self.sid, models=[model], eval_mode=mode)
            return self.registry.engine.run(self.eid, self.bid, cfg)[0]

        ridge = fit('ridge', 'cv5_and_test')
        dummy = fit('dummy', 'cv5')
        path = Path(self.store.get('runs', ridge.run_id)['path']) / 'predictions.csv'
        metrics = recompute(path)['test']
        choice = dict(message='结合文献解释这个模型', branch_id=self.bid,
                      analysis_run_id=ridge.run_id, analysis_evaluation='test')
        url = self.url + '/chat'
        body = self.client.post(url, json=choice).json()
        self.assertIn('Ridge', body['message'])
        self.assertIn('留出测试', body['message'])
        self.assertIn(f"| {metrics['RMSE']:.4g} | {metrics['MAE']:.4g} |", body['message'])
        self.assertNotIn('Dummy', body['message'])
        self.assertNotIn('五折交叉验证', body['message'])
        self.assertTrue(any(e.get('result', {}).get('degraded') for e in body['events']))
        for invalid in ({'analysis_evaluation': None}, {'analysis_run_id': None}, {'analysis_run_id': dummy.run_id}):
            self.assertEqual(self.client.post(url, json={**choice, **invalid}).status_code, 400)
        child = self.client.post(self.url + '/branches', json={'description': '新分支'}).json()['branch_id']
        self.assertEqual(self.client.post(url, json=choice).status_code, 409)
        self.assertEqual(self.client.post(url, json={**choice, 'branch_id': child}).status_code, 400)
        exp = self.store.snapshot(self.eid)
        self.assertEqual(exp['active_branch_id'], child)
        self.assertEqual(len(exp['runs']), 2)
        user, = [m['payload'] for m in exp['messages'] if m['role'] == 'user']
        self.assertEqual((user['run_id'], user['evaluation']), (ridge.run_id, 'test'))
