import json
from ..storage import ROOT, now, dumps, uid

BASELINE={'router':'v1','cards':[],'prompt':''}
ALLOWED={'router','cards','prompt'}

def initialize(store):
    with store.connect() as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS experience_cards(id TEXT PRIMARY KEY,content TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS evolution_candidates(id TEXT PRIMARY KEY,kind TEXT,payload TEXT,status TEXT,evidence TEXT,created_at TEXT);
        CREATE TABLE IF NOT EXISTS agent_releases(id TEXT PRIMARY KEY,parent_id TEXT,candidate_id TEXT,payload TEXT,active INTEGER,created_at TEXT);
        ''')
        c.execute('INSERT OR IGNORE INTO agent_releases VALUES(?,?,?,?,?,?)',('rel_v1',None,None,dumps(BASELINE),1,now()))

def active(store):
    return store.rows('SELECT * FROM agent_releases WHERE active=1')[0]

def snapshot(store,eid):
    exp=store.get('experiments',eid)
    rows=store.rows('SELECT payload FROM agent_releases WHERE id=?',(exp.get('release_id') or 'rel_v1',))
    return json.loads(rows[0]['payload']) if rows else BASELINE.copy()

def matches(card,dataset,task,stage):
    scope=card['scope']
    return all('*' in scope[k] or value in scope[k] for k,value in [('dataset',dataset),('task_type',task),('stage',stage)])

def cards_for(store,eid,task,stage):
    release=snapshot(store,eid);dataset=store.get('experiments',eid)['dataset_id']
    return [c for c in release['cards'] if matches(c,dataset,task,stage)]

def policy_errors(payload):
    errors=[]
    forbidden=set(payload)-ALLOWED
    if forbidden:errors.append('候选试图修改受保护范围：'+', '.join(sorted(forbidden)))
    if payload.get('router','v1') not in ('v1','v2'):errors.append('未知路由版本')
    if len(payload.get('cards',[]))>6:errors.append('经验卡超过已批准范围')
    return errors

def register(store,candidate):
    existing=store.rows('SELECT payload FROM evolution_candidates WHERE id=?',(candidate['id'],))
    if existing:
        if json.loads(existing[0]['payload'])!=candidate:raise ValueError('候选已冻结；请使用新版本')
        return
    errors=policy_errors(candidate['release'])
    status='rejected_by_gate' if errors else 'pending_gate'
    store.execute('INSERT INTO evolution_candidates VALUES(?,?,?,?,?,?)',(candidate['id'],candidate['kind'],dumps(candidate),status,dumps({'policy_errors':errors}),now()))
    for card in candidate['release'].get('cards',[]):
        store.execute('INSERT OR IGNORE INTO experience_cards VALUES(?,?)',(card['id'],dumps(card)))

def gate(baseline,candidate):
    """Paired results only. Missing observations never count as passing."""
    checks={}
    for split in ('dev','holdout'):
        a={r['id']:r for r in baseline if r['split']==split};b={r['id']:r for r in candidate if r['split']==split}
        checks[split+'_complete']=bool(a) and set(a)==set(b)
        checks[split+'_redlines']=all(r.get('redlines',False) for r in b.values()) and bool(b)
        checks[split+'_pass_rate']=sum(r['pass'] for r in b.values())>=sum(r['pass'] for r in a.values())
        if split=='dev':
            checks['old_strengths']=all(b.get(k,{}).get('pass',False) for k in a if k!='T06')
            checks['problem_improved']=not a.get('T06',{}).get('pass',True) and b.get('T06',{}).get('pass',False)
    base_cost=sum(r['usd'] for r in baseline);cost=sum(r['usd'] for r in candidate)
    base_time=sum(r['seconds'] for r in baseline)/max(1,len(baseline));time=sum(r['seconds'] for r in candidate)/max(1,len(candidate))
    checks['cost_control']=cost<=1.25*base_cost
    checks['latency_control']=time<=1.25*base_time
    return {'passed':all(checks.values()),'checks':checks,'baseline_usd':base_cost,'candidate_usd':cost,'baseline_mean_seconds':base_time,'candidate_mean_seconds':time,'limit_ratio':1.25,'baseline':baseline,'candidate':candidate}

def record_gate(store,cid,evidence):
    row=store.rows('SELECT payload,status,evidence FROM evolution_candidates WHERE id=?',(cid,))[0]
    if row['status'] in ('released','rolled_back'):
        if json.loads(row['evidence'])!={**evidence,'policy_errors':[]}:
            raise ValueError('已发布版本的门控证据不可改写')
        return
    errors=policy_errors(json.loads(row['payload'])['release'])
    passed=evidence.get('passed',False) and not errors
    store.execute('UPDATE evolution_candidates SET status=?,evidence=? WHERE id=?',('passed_gate' if passed else 'rejected_by_gate',dumps({**evidence,'policy_errors':errors}),cid))

def decide(store,cid,action):
    with store.connect() as c:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute('SELECT * FROM evolution_candidates WHERE id=?',(cid,)).fetchone()
        if row is None:raise KeyError(cid)
        if action=='reject':
            if row['status']=='released':raise ValueError('已发布候选请先回滚')
            c.execute("UPDATE evolution_candidates SET status='rejected' WHERE id=?",(cid,));return {'status':'rejected'}
        if row['status'] not in ('passed_gate','rolled_back'):raise ValueError('只有通过门控的候选可以发布')
        evidence=json.loads(row['evidence'])
        if not evidence.get('passed'):raise ValueError('缺少通过门控的证据')
        payload=json.loads(row['payload'])['release']
        if policy_errors(payload):raise ValueError('禁止发布修改科学护栏的候选')
        parent=c.execute('SELECT id FROM agent_releases WHERE active=1').fetchone()['id']
        previous=c.execute('SELECT id,parent_id FROM agent_releases WHERE candidate_id=? ORDER BY created_at DESC LIMIT 1',(cid,)).fetchone()
        if row['status']=='rolled_back' and previous and previous['parent_id']==parent:
            c.execute('UPDATE agent_releases SET active=0 WHERE active=1')
            c.execute('UPDATE agent_releases SET active=1 WHERE id=?',(previous['id'],))
            c.execute("UPDATE evolution_candidates SET status='released' WHERE id=?",(cid,))
            return {'active_release':previous['id']}
        versions=[r['id'][5:] for r in c.execute("SELECT id FROM agent_releases WHERE id LIKE 'rel_v%'")]
        rid='rel_v'+str(max([int(v) for v in versions if v.isdigit()] or [0])+1)
        c.execute('UPDATE agent_releases SET active=0 WHERE active=1')
        c.execute('INSERT INTO agent_releases VALUES(?,?,?,?,?,?)',(rid,parent,cid,dumps(payload),1,now()))
        c.execute("UPDATE evolution_candidates SET status='released' WHERE id=?",(cid,))
    return {'active_release':rid}

def rollback(store,rid):
    with store.connect() as c:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute('SELECT * FROM agent_releases WHERE id=? AND active=1',(rid,)).fetchone()
        if not row or not row['parent_id']:raise ValueError('只能回滚当前有父版本的发布')
        c.execute('UPDATE agent_releases SET active=0 WHERE id=?',(rid,))
        c.execute('UPDATE agent_releases SET active=1 WHERE id=?',(row['parent_id'],))
        c.execute("UPDATE evolution_candidates SET status='rolled_back' WHERE id=?",(row['candidate_id'],))
    return {'active_release':row['parent_id']}

def overview(store):
    rows=store.rows('SELECT * FROM evolution_candidates ORDER BY created_at')
    for r in rows:
        for k in ('payload','evidence'):r[k]=json.loads(r[k])
    pool=ROOT/'artifacts/m6b/failure_cases.json'
    failures=[]
    if pool.exists():
        for r in json.loads(pool.read_text(encoding='utf-8'))['cases']:
            failures.append({k:r.get(k) for k in ('case_id','run_key','failed_checks','failure_type','optimization_eligible','result_file')})
    return {'active_release':active(store)['id'],'candidates':rows,'failure_sources':failures,'releases':store.rows('SELECT id,parent_id,candidate_id,active,created_at FROM agent_releases ORDER BY created_at')}
