"""A terminal task is immutable. Retrying only prepares a new, editable plan."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from battlab.metrics import recompute
from battlab.schemas import ExperimentConfig, Plan
from battlab.storage import Store, now, dumps


class RetryUX(unittest.TestCase):
    def setUp(self):
        self.store = Store(self.enterContext(tempfile.TemporaryDirectory(prefix='battlab_retry_')))
        with patch('battlab.storage.Store', return_value=self.store), patch.object(sys,'path',sys.path.copy()):
            app = runpy.run_path(str(ROOT / 'apps/api/main.py'))['app']
        self.client = self.enterContext(TestClient(app))
        self.tasks, self.agent = app.state.tasks, app.state.agent

    def setup_experiment(self, sid='MATR'):
        exp = self.client.post('/api/experiments', json={'mode':'local','dataset_id':sid}).json()
        self.eid = exp['id']
        self.url = '/api/experiments/'+self.eid
        return exp['active_branch_id']

    def test_undo_soft_delete_preserves_history(self):
        bid = self.setup_experiment()
        self.store.add_message(self.eid,bid,'user',{'content':'只读记录'})
        original = self.store.snapshot(self.eid)
        self.assertTrue(self.client.delete(self.url).json()['retained_artifacts'])
        self.assertNotIn(self.eid,[e['id'] for e in self.client.get('/api/experiments').json()])
        self.client.post(self.url+'/restore').raise_for_status()
        self.assertIn(self.eid,[e['id'] for e in self.client.get('/api/experiments').json()])
        self.assertEqual(original,self.store.snapshot(self.eid))

    def settle(self, tid):
        deadline = time.monotonic()+30
        while time.monotonic()<deadline:
            task = self.tasks.get(tid)
            if task['status'] in ('failed', 'cancelled', 'completed') and task['events'][-1]['stage']==task['status']:
                return task
            time.sleep(.04)
        self.fail('等待本地任务结束超时')

    def retry(self, tid, bid):
        return self.client.post(f'{self.url}/tasks/{tid}/retry', json={'branch_id':bid})

    def test_failed_window_restore_retry_and_preserve_parent(self):
        sample = ROOT/'data/samples/synthetic_cycles.xlsx'
        with sample.open('rb') as stream:
            iid = self.client.post('/api/imports',files={'file':(sample.name,stream)}).json()['import_id']
        route = '/api/imports/'+iid
        mapping = self.client.get(route+'/preview?sheet=cycles').json()['inferred']
        card = self.client.post(route+'/confirm',json=dict(mapping,nominal_capacity_ah=1.1)).json()
        root = self.setup_experiment(card['dataset_id'])
        config = ExperimentConfig(dataset_id=card['dataset_id'],models=['dummy'],despike_capacity=True)
        plan = self.agent.save_plan(self.eid,Plan(config=config,goal='验证原分支'))
        self.agent.confirm(self.eid,branch_id=root,plan_version=plan.version)
        parent = self.store.snapshot(self.eid)['runs'][0]
        prediction = Path(parent['path'])/'predictions.csv'
        original = prediction.read_bytes()
        child = self.client.post(self.url+'/branches',json={'description':'调整窗口'}).json()['branch_id']
        config.observation_n = 9999
        faulty = self.agent.save_plan(self.eid,Plan(config=config,goal='无效观测窗'))
        request = dict(branch_id=child, plan_version=faulty.version, modifications='只用 Ridge')
        tid = self.client.post(self.url+'/confirm',json=request).json()['task_id']
        failure = self.settle(tid)
        self.assertEqual(failure['status'],'failed')
        self.assertIn('观测窗',failure['error'])
        self.assertEqual(self.client.post(self.url+'/confirm',json=request).json()['task_id'],tid)
        # A pre-fix switch could restore the *executed* version instead of the
        # request version. That must not schedule this terminal task again.
        stale = self.store.rows("SELECT payload FROM messages WHERE branch_id=? AND role='plan' ORDER BY rowid DESC LIMIT 1",(child,))[0]['payload']
        self.store.execute("UPDATE experiments SET state='awaiting_confirmation',pending_plan=? WHERE id=?",(stale,self.eid))
        old_confirm = dict(branch_id=child,plan_version=json.loads(stale)['version'])
        self.assertEqual(self.client.post(self.url+'/confirm',json=old_confirm).json()['task_id'],tid)
        self.assertEqual(self.client.post(self.url+'/confirm?background=false',json=old_confirm).status_code,409)
        self.assertIsNone(self.client.post(self.url+f'/branches/{root}/select').json()['retry_task'])
        self.assertEqual(self.retry(tid,child).status_code,409)
        restored = self.client.post(self.url+f'/branches/{child}/select').json()
        self.assertIsNone(restored['pending_plan'])
        self.assertEqual(restored['state'],'failed')
        self.assertEqual(self.client.get(self.url).json()['retry_task']['error'],failure['error'])
        recovered = self.retry(tid,child).json()
        self.assertEqual(recovered['retry_of'],tid)
        self.assertEqual(recovered['config'],recovered['base_config'])
        self.assertEqual(recovered['config']['models'],['ridge'])
        self.assertTrue(recovered['config']['despike_capacity'])
        self.assertEqual(recovered['config']['observation_n'],9999)
        self.assertGreater(recovered['version'],faulty.version)
        self.assertEqual(self.retry(tid,child).json(),recovered)
        self.assertEqual(self.client.post(self.url+'/confirm',json=request).status_code,409)
        self.assertIsNone(self.tasks.active(self.eid))
        self.assertEqual(len(self.store.rows('SELECT id FROM background_tasks')),1)
        edited = self.client.patch(self.url+'/plan',json=dict(branch_id=child,plan_version=recovered['version'],
            config=dict(recovered['config'],observation_n=100))).json()
        self.assertEqual(edited['retry_of'],tid)
        self.client.post(self.url+f'/branches/{root}/select')
        returned = self.client.post(self.url+f'/branches/{child}/select').json()
        self.assertEqual(returned['pending_plan'],edited)
        self.assertIsNone(returned['retry_task'])
        confirm = dict(branch_id=child,plan_version=edited['version'])
        second = self.client.post(self.url+'/confirm',json=confirm).json()['task_id']
        self.assertNotEqual(tid,second)
        self.assertEqual(self.client.post(self.url+'/confirm',json=confirm).json()['task_id'],second)
        self.assertEqual(self.settle(second)['status'],'completed')
        self.assertEqual(self.retry(tid,child).status_code,409)
        current = self.client.get(self.url).json()
        self.assertIsNone(current['retry_task'])
        self.assertIsNone(current['pending_plan'])
        self.assertEqual(self.tasks.get(tid),failure)
        self.assertEqual(original,prediction.read_bytes())
        runs = [run for run in current['runs'] if run['branch_id']==child and run['status']=='completed']
        self.assertEqual(len(runs),1)
        folder = Path(runs[0]['path'])
        self.assertEqual(recompute(folder/'predictions.csv'),json.loads((folder/'metrics.json').read_text()))

    def import_feature_sample(self):
        iid = self.client.post('/api/imports/sample').json()['import_id']
        url = '/api/imports/'+iid
        mapping = self.client.get(url+'/preview').json()['inferred']
        return self.client.post(url+'/confirm',json=mapping).json()['dataset_id']

    def test_cancelled_retry_waits_for_confirmation(self):
        # A fresh installation has no MATR cache. Cancel a real, locally available task.
        sid = self.import_feature_sample()
        bid = self.setup_experiment(sid)
        config = ExperimentConfig(dataset_id=sid,models=['xgboost','ridge'],window='provided_features')
        plan = self.agent.save_plan(self.eid,Plan(config=config,goal='可停止的实验'))
        tid = self.client.post(self.url+'/confirm',json=dict(branch_id=bid,plan_version=plan.version)).json()['task_id']
        self.client.post('/api/tasks/'+tid+'/cancel')
        self.assertEqual(self.settle(tid)['status'],'cancelled')
        previous = self.client.get(self.url).json()
        self.assertEqual(previous['retry_task']['status'],'cancelled')
        self.assertIsNone(previous['pending_plan'])
        self.assertEqual(self.retry(tid,bid).json()['config'],plan.config.model_dump())
        new = self.client.get(self.url).json()
        self.assertIsNone(new['active_task'])
        self.assertEqual(new['state'],'awaiting_confirmation')
        self.assertEqual(previous['runs'],new['runs'])

    def test_restart_and_legacy_stale_pending_are_recoverable(self):
        bid = self.setup_experiment()
        plan = self.agent.save_plan(self.eid,Plan(goal='定制实验',custom_request='自定义鲁棒损失',
            custom_observation_input='raw_history',tier='deep'))
        # Persist an orphaned worker exactly as after an unexpected process exit.
        self.store.execute("INSERT INTO background_tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ('orphan', self.eid, bid, plan.version, 'running',0,'[]',None,None,now(),now()))
        self.tasks.recover_interrupted()
        snapshot = self.client.get(self.url).json()
        self.assertEqual(snapshot['retry_task']['status'],'interrupted')
        self.assertIn('服务重启',snapshot['retry_task']['error'])
        # Old branch switching could leave this same version marked pending.
        self.store.execute("UPDATE experiments SET state='awaiting_confirmation',pending_plan=? WHERE id=?",
            (dumps(plan.model_dump()),self.eid))
        self.assertIsNone(self.client.get(self.url).json()['pending_plan'])
        self.assertIsNotNone(self.store.get('experiments',self.eid)['pending_plan'])
        retry = self.retry('orphan',bid).json()
        self.assertEqual(retry['version'],plan.version+1)
        for key in ('custom_request','custom_observation_input','tier','config'):
            self.assertEqual(retry[key],plan.model_dump()[key])
        self.assertEqual(self.store.rows('SELECT id FROM llm_calls'),[])

    def test_legacy_invalid_feature_despike_is_explicitly_corrected_on_retry(self):
        sid = self.import_feature_sample()
        bid = self.setup_experiment(sid)
        # This older failed configuration cannot be created by the current planner.
        config = ExperimentConfig(dataset_id=sid,models=['ridge'],window='provided_features',despike_capacity=True)
        prior = Plan(goal='历史去尖峰方案',config=config,branch_id=bid,version=1)
        self.store.execute("UPDATE experiments SET state='failed',plan_version=1 WHERE id=?",(self.eid,))
        self.store.add_message(self.eid,bid,'plan',prior.model_dump())
        self.store.execute("INSERT INTO background_tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ('legacy',self.eid,bid,1,'failed',0,'[]',None,'没有原始容量',now(),now()))
        new = self.retry('legacy',bid).json()
        self.assertEqual(new['base_config'],prior.config.model_dump())
        self.assertEqual(new['config'],dict(prior.config.model_dump(),despike_capacity=False))
        exp = self.client.get(self.url).json()
        self.assertTrue(any('关闭去尖峰' in m['payload'].get('content','') for m in exp['messages']))
        self.assertIsNone(exp['active_task'])
        self.assertFalse(exp['runs'])
