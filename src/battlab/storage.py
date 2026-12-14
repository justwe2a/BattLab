"""Six SQLite tables, short transactions, immutable run/artifact identities."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def uid(prefix):
    return f'{prefix}_{uuid.uuid4().hex[:12]}'

def now():
    return datetime.now(timezone.utc).isoformat()

def dumps(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False)

class Store:
    def __init__(self, directory=None):
        self.directory = Path(directory or ROOT/'artifacts/m2a').resolve()
        self.directory.mkdir(parents=True,exist_ok=True)
        self.path = self.directory/'battlab.sqlite'
        with self.connect() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY,title TEXT,mode TEXT,state TEXT,active_branch_id TEXT,pending_plan TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS branches(id TEXT PRIMARY KEY,experiment_id TEXT REFERENCES experiments(id),parent_branch_id TEXT REFERENCES branches(id),description TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY,experiment_id TEXT REFERENCES experiments(id),branch_id TEXT REFERENCES branches(id),role TEXT,payload TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,experiment_id TEXT REFERENCES experiments(id),branch_id TEXT REFERENCES branches(id),model TEXT,status TEXT,config TEXT,result TEXT,path TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY,experiment_id TEXT REFERENCES experiments(id),branch_id TEXT REFERENCES branches(id),run_id TEXT REFERENCES runs(id),kind TEXT,path TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS llm_calls(id TEXT PRIMARY KEY,experiment_id TEXT REFERENCES experiments(id),model TEXT,returned_model TEXT,input_tokens INTEGER,output_tokens INTEGER,cached_tokens INTEGER,estimated_usd REAL,pricing_basis TEXT,status TEXT,error TEXT,created_at TEXT);
            ''')
            c.executescript('''
            CREATE TABLE IF NOT EXISTS imports(id TEXT PRIMARY KEY,filename TEXT,path TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS dataset_snapshots(id TEXT PRIMARY KEY,import_id TEXT REFERENCES imports(id),name TEXT,path TEXT,card TEXT,created_at TEXT);
            ''')
            columns={row['name'] for row in c.execute('PRAGMA table_info(experiments)')}
            for name,kind in [('dataset_id',"TEXT DEFAULT 'MATR'"),('plan_version','INTEGER DEFAULT 0'),('archived','INTEGER DEFAULT 0'),('deleted','INTEGER DEFAULT 0'),('release_id',"TEXT DEFAULT 'rel_v1'")]:
                if name not in columns:c.execute(f'ALTER TABLE experiments ADD COLUMN {name} {kind}')
            if 'source_info' not in {r['name'] for r in c.execute('PRAGMA table_info(imports)')}:
                c.execute("ALTER TABLE imports ADD COLUMN source_info TEXT DEFAULT '{}'")

        from .evolution.service import initialize
        initialize(self)

    @contextmanager
    def connect(self):
        connection=sqlite3.connect(self.path,timeout=30)
        connection.row_factory=sqlite3.Row
        connection.execute('PRAGMA foreign_keys=ON')
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def execute(self,sql,values=()):
        with self.connect() as c:c.execute(sql,values)

    def rows(self,sql,values=()):
        with self.connect() as c:return [dict(row) for row in c.execute(sql,values)]

    def get(self,table,id):
        if table not in ('experiments','branches','runs','artifacts','imports','dataset_snapshots'):raise ValueError(table)
        rows=self.rows(f'SELECT * FROM {table} WHERE id=?',(id,))
        if not rows:raise KeyError(f'{table}: {id}')
        return rows[0]

    def create_experiment(self,title,mode):
        from .evolution.service import active
        release=active(self)['id']
        eid,bid=uid('exp'),uid('branch')
        with self.connect() as c:
            c.execute('INSERT INTO experiments(id,title,mode,state,active_branch_id,pending_plan,created_at) VALUES(?,?,?,?,?,?,?)',(eid,title,mode,'new',bid,None,now()))
            c.execute('INSERT INTO branches VALUES(?,?,?,?,?)',(bid,eid,None,'初始分支',now()))
            c.execute('UPDATE experiments SET release_id=? WHERE id=?',(release,eid))
        return self.get('experiments',eid)

    def add_message(self,eid,bid,role,payload):
        self.execute('INSERT INTO messages VALUES(?,?,?,?,?,?)',(uid('msg'),eid,bid,role,dumps(payload),now()))

    def add_artifact(self,eid,bid,kind,path,run_id=None):
        aid=uid('artifact')
        self.execute('INSERT INTO artifacts VALUES(?,?,?,?,?,?,?)',(aid,eid,bid,run_id,kind,str(Path(path).resolve()),now()))
        return {'artifact_id':aid,'branch_id':bid,'kind':kind,'path':str(Path(path).resolve())}

    def scoped(self,table,id,eid):
        item=self.get(table,id)
        if item['experiment_id']!=eid:raise ValueError('记录不属于当前实验')
        return item

    def snapshot(self,eid):
        result=self.get('experiments',eid)
        if result.get('deleted'):raise KeyError('实验已删除')
        result['pending_plan']=json.loads(result['pending_plan']) if result['pending_plan'] else None
        for table in ('branches','runs','artifacts'):
            result[table]=self.rows(f'SELECT * FROM {table} WHERE experiment_id=? ORDER BY created_at',(eid,))
        for run in result['runs']:
            run['config']=json.loads(run['config']);run['result']=json.loads(run['result']) if run['result'] else None
        result['messages']=self.rows('SELECT * FROM messages WHERE experiment_id=? ORDER BY rowid',(eid,))
        for message in result['messages']:message['payload']=json.loads(message['payload'])
        return result
