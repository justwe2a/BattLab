"""Single-process background workers; one SQLite row holds an ordered event journal."""
import json
import threading
import time
from types import SimpleNamespace
from .storage import uid, now, dumps
from .execution import execution, Cancelled, checkpoint

TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}
RETRYABLE = {'failed', 'cancelled', 'interrupted'}


def retry_source(store, eid, bid):
    """Return a terminal training task and its actual plan, never a review or older attempt."""
    with store.connect() as db:
        # Standalone CLI experiments do not necessarily have an async journal.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='background_tasks'").fetchone():
            return None
        args = (eid, bid)
        task = db.execute("""SELECT id AS task_id,branch_id,plan_version,status,error FROM background_tasks
            WHERE experiment_id=? AND branch_id=? AND plan_version IS NOT NULL ORDER BY rowid DESC LIMIT 1""",args).fetchone()
        if not task or task['status'] not in RETRYABLE:
            return None
        latest = db.execute("""SELECT role,payload FROM messages WHERE experiment_id=? AND branch_id=?
            AND role IN ('plan','plan_cancelled') ORDER BY rowid DESC LIMIT 1""",args).fetchone()
        if not latest or latest['role']!='plan':
            return None
        plan = json.loads(latest['payload'])
        if not {'version','config'} <= plan.keys():
            return None
        if plan['version'] != task['plan_version']:
            # Confirm may include a last-minute edit, with its own executed version.
            matched = db.execute("""SELECT 1 FROM messages WHERE experiment_id=? AND branch_id=? AND role='event'
                AND json_extract(payload,'$.stage')='user_confirmed'
                AND json_extract(payload,'$.plan_version')=? AND json_extract(payload,'$.executed_plan_version')=?""",
                (*args,task['plan_version'],plan['version'])).fetchone()
            if not matched:
                return None
        return dict(task), plan

class Tasks:
    def __init__(self, store):
        self.store = store
        self.lock = threading.RLock()
        self.controls = {}
        store.execute('''CREATE TABLE IF NOT EXISTS background_tasks(
            id TEXT PRIMARY KEY, experiment_id TEXT, branch_id TEXT, plan_version INTEGER,
            status TEXT, cancel_requested INTEGER, events TEXT, result TEXT, error TEXT,
            created_at TEXT, updated_at TEXT)''')

    def get(self, tid):
        rows = self.store.rows('SELECT * FROM background_tasks WHERE id=?', (tid,))
        if not rows: raise KeyError(tid)
        row = rows[0]
        row['task_id'] = row['id']
        row['events'] = json.loads(row['events'])
        row['result'] = json.loads(row['result']) if row['result'] else None
        return row

    def active(self, eid):
        rows = self.store.rows("SELECT id FROM background_tasks WHERE experiment_id=? AND status IN ('queued','running','cancelling') ORDER BY rowid DESC LIMIT 1", (eid,))
        return self.get(rows[0]['id']) if rows else None

    def snapshot(self, eid):
        result = self.store.snapshot(eid)
        result['active_task'] = self.active(eid)
        result['retry_task'] = None
        if not result['active_task']:
            source = retry_source(self.store, eid, result['active_branch_id'])
            if source:
                # Also present old, incorrectly re-opened plans without rewriting history.
                result.update(retry_task=source[0], state=source[0]['status'], pending_plan=None)
        return result

    def retry(self, agent, eid, bid, tid):
        """Clone an attempt for editing. Only an explicit new confirmation starts work."""
        from .orchestration.agent import PlanConflict, _locks
        from .schemas import Plan
        with self.lock:
            if self.active(eid):
                raise PlanConflict('已有任务在运行，请等待任务结束')
            with _locks[eid]:
                exp = self.store.get('experiments', eid)
                if exp['active_branch_id'] != bid or exp.get('deleted'):
                    raise PlanConflict('实验或分支已改变，请刷新')
                if exp['pending_plan']:
                    pending = Plan.model_validate_json(exp['pending_plan'])
                    if pending.retry_of == tid:
                        return pending
                source = retry_source(self.store, eid, bid)
                if not source or source[0]['task_id'] != tid:
                    raise PlanConflict('任务已失效或已有更新的方案，请刷新')
                plan = Plan.model_validate(source[1])
                plan.retry_of = tid
                plan.base_config = plan.config.model_copy(deep=True)
                if plan.config.despike_capacity and exp['dataset_id'] not in ('MATR', 'ev_zhang2023'):
                    card = agent.registry.engine.datasets.card(exp['dataset_id'])
                    if card['table_type']=='feature_table' or not card['config'].get('nominal_capacity_ah'):
                        plan.config.despike_capacity = False
                        self.store.add_message(eid,bid,'assistant',{'content':
                            '原方案的去尖峰需要逐圈容量与额定容量，此快照未提供完整信息。新方案已关闭去尖峰，请检查后再确认。'})
                saved = agent.save_plan(eid,plan,summarize=True)
                self.store.add_message(eid,bid,'event',dict(stage='retry_planned',task_id=tid,
                    source_version=source[1]['version'],plan_version=saved.version))
                return saved

    def recover_interrupted(self):
        """Called once by API lifespan; a killed process cannot resume its old thread."""
        for row in self.store.rows("SELECT id,experiment_id,branch_id,plan_version FROM background_tasks WHERE status IN ('queued','running','cancelling')"):
            self.store.execute("UPDATE background_tasks SET status='interrupted',error='服务重启中断了任务' WHERE id=?",(row['id'],))
            self.append(row['id'],'interrupted',error='服务重启中断了任务，已完成的产物保留。')
            if row['plan_version'] is None:continue
            branch = row['experiment_id'],row['branch_id']
            self.store.execute("UPDATE experiments SET state='interrupted',pending_plan=NULL WHERE id=? AND active_branch_id=?",branch)
            self.store.execute("UPDATE runs SET status='interrupted' WHERE experiment_id=? AND branch_id=? AND status='running'",branch)
            tables=self.store.rows("SELECT name FROM sqlite_master WHERE type='table' AND name='code_nodes'")
            if tables:self.store.execute("UPDATE code_nodes SET status='interrupted' WHERE experiment_id=? AND branch_id=? AND status='running'",branch)

    def append(self, tid, stage, **details):
        with self.store.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            events = json.loads(c.execute('SELECT events FROM background_tasks WHERE id=?', (tid,)).fetchone()[0])
            events.append(dict(seq=len(events)+1, stage=stage, at=now(), **details))
            c.execute('UPDATE background_tasks SET events=?,updated_at=? WHERE id=?', (dumps(events), now(), tid))

    def submit(self, agent, eid, body):
        # Do not take the agent's long-running experiment lock for repeated submits.
        with self.lock:
            exp = self.store.get('experiments', eid)
            plan = json.loads(exp['pending_plan']) if exp['pending_plan'] else None
            bid = body.branch_id or exp['active_branch_id']
            version = body.plan_version if body.plan_version is not None else (plan or {}).get('version')
            from .orchestration.agent import PlanConflict
            if bid != exp['active_branch_id'] or (plan and plan['version'] != version):
                raise PlanConflict('方案版本或分支已改变，请刷新')
            prior = self.store.rows('SELECT id FROM background_tasks WHERE experiment_id=? AND branch_id=? AND plan_version=?', (eid, bid, version))
            if prior: return self.get(prior[-1]['id'])
            if self.active(eid): raise PlanConflict('已有任务运行中；可查看结果或停止运行')
            if not plan or plan['version'] != version or bid != exp['active_branch_id']:
                raise PlanConflict('方案版本或分支已改变，请刷新')
            # An old client might submit a failed, edited-on-confirm version which
            # was incorrectly restored as pending. It still belongs to the old task.
            source=retry_source(self.store,eid,bid)
            if source:return self.get(source[0]['task_id'])
            if plan.get('custom_request'):
                from .llm import require_cloud_mode
                require_cloud_mode(self.store,eid)
            tid = uid('task')
            self.store.execute('INSERT INTO background_tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (tid,eid,bid,version,'queued',0,'[]',None,None,now(),now()))
            cancel = threading.Event()
            self.controls[tid] = cancel
            self.append(tid, 'queued')
            thread = threading.Thread(target=self._work, args=(agent,tid,eid,bid,version,body.modifications,cancel), daemon=True, name=tid)
            thread.start()
            return self.get(tid)

    def _work(self, agent, tid, eid, bid, version, modifications, cancel):
        start = time.perf_counter()
        control = SimpleNamespace(cancel=cancel, emit=lambda stage,**kw:self.append(tid,stage,elapsed_seconds=round(time.perf_counter()-start,3),**kw))
        status, result, error = 'completed', None, None
        try:
            with execution(control):
                checkpoint()
                self.store.execute('UPDATE background_tasks SET status=? WHERE id=?', ('running',tid))
                result = agent.confirm(eid,modifications,branch_id=bid,plan_version=version).model_dump(mode='json')
                checkpoint()
                if any(e.get('tool')=='run_custom_code' and e.get('status')=='completed' and e.get('result',{}).get('status')!='completed' for e in result.get('events',[])):
                    status,error='failed','自定义代码未完成（修复耗尽、超时或隔离边界限制）；已完成的基线与调试记录保留。'
        except Cancelled as exc:
            status, error = 'cancelled', str(exc)
        except Exception as exc:
            status, error = 'failed', f'{type(exc).__name__}: {exc}'
        finally:
            with self.lock:
                if status != 'completed':
                    self.store.execute('UPDATE experiments SET state=?,pending_plan=NULL WHERE id=?', (status,eid))
                    self.store.add_message(eid,bid,'assistant',{'content':error,'task_id':tid})
                self.store.execute('UPDATE background_tasks SET status=?,result=?,error=?,updated_at=? WHERE id=?',
                    (status,dumps(result) if result else None,error,now(),tid))
                self.append(tid,status,elapsed_seconds=round(time.perf_counter()-start,3),error=error)
                self.controls.pop(tid,None)

    def submit_review(self, agent, eid, bid):
        with self.lock:
            from .orchestration.agent import PlanConflict
            if self.active(eid):raise PlanConflict('当前已有后台任务')
            self.store.scoped('branches',bid,eid)
            tid=uid('task');cancel=threading.Event();self.controls[tid]=cancel
            self.store.execute('INSERT INTO background_tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)',(tid,eid,bid,None,'queued',0,'[]',None,None,now(),now()))
            self.append(tid,'queued')
            threading.Thread(target=self._review_work,args=(agent,tid,eid,bid,cancel),daemon=True).start()
            return self.get(tid)

    def _review_work(self,agent,tid,eid,bid,cancel):
        from .tools import Context
        start=time.perf_counter();status='completed';result=None;error=None
        control=SimpleNamespace(cancel=cancel,emit=lambda stage,**kw:self.append(tid,stage,elapsed_seconds=round(time.perf_counter()-start,3),**kw))
        try:
            with execution(control):
                checkpoint();self.store.execute('UPDATE background_tasks SET status=? WHERE id=?',('running',tid))
                result=agent.registry.call('run_expert_review',{},Context(eid,bid));checkpoint()
                if result['status']!='completed':status='failed';error=result['summary']
        except Cancelled as exc:status,error='cancelled',str(exc)
        except Exception as exc:status,error='failed',str(exc)
        finally:
            self.store.execute('UPDATE background_tasks SET status=?,result=?,error=?,updated_at=? WHERE id=?',(status,dumps(result) if result else None,error,now(),tid))
            self.append(tid,status,elapsed_seconds=round(time.perf_counter()-start,3),error=error)
            self.controls.pop(tid,None)

    def cancel(self, tid):
        with self.lock:
            row = self.get(tid)
            if row['status'] in TERMINAL: return row
            self.store.execute("UPDATE background_tasks SET cancel_requested=1,status='cancelling' WHERE id=?",(tid,))
            if tid in self.controls: self.controls[tid].set()
            self.append(tid,'cancelling')
            return self.get(tid)
