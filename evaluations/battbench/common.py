"""Frozen inputs and isolated fixtures. Never reads the workbench experiment database."""
import csv,json,shutil
from pathlib import Path
from battlab.storage import Store,ROOT,dumps
from battlab.schemas import ExperimentConfig,CreateExperiment
from battlab.orchestration.agent import Agent
from battlab.tools import Context
BENCH=ROOT/'evaluations/battbench'
OUT=ROOT/'artifacts/m6b'
PROTOCOL=json.loads((BENCH/'protocol.json').read_text(encoding='utf-8'))
def cases():return [json.loads(x) for x in (BENCH/'v1.jsonl').read_text(encoding='utf-8').splitlines()]
def knowledge_metadata(store):
    from battlab.knowledge.corpus import documents
    from battlab.knowledge.service import import_mechanisms,KnowledgeService
    with store.connect() as c:
        c.executescript('CREATE TABLE kb_documents(doc_id TEXT PRIMARY KEY,layer TEXT,domain TEXT,status TEXT,metadata TEXT);CREATE TABLE kb_terms(term_id INTEGER PRIMARY KEY,zh TEXT,en TEXT,abbr TEXT,category TEXT,synonyms TEXT,note TEXT);CREATE TABLE kb_mechanisms(mechanism_id TEXT PRIMARY KEY,feature TEXT,direction TEXT,chemistry TEXT,status TEXT,content TEXT);')
        for r in documents():c.execute('INSERT INTO kb_documents VALUES(?,?,?,?,?)',(r['id'],r['layer'],r['domain'],r['status'],dumps(r)))
        with (ROOT/'terms.csv').open(encoding='utf-8-sig',newline='') as f:
            for i,r in enumerate(csv.DictReader(f)):c.execute('INSERT INTO kb_terms VALUES(?,?,?,?,?,?,?)',(i,*[r[k] for k in ('zh','en','abbr','category','synonyms','note')]))
    import_mechanisms(store)
    review=OUT/'mechanism_review.json'
    if review.exists():
        content=json.loads(review.read_text(encoding='utf-8'));rows=content if isinstance(content,list) else content.get('reviews',content.get('items',[]))
        for r in rows:
            if r.get('verdict') in ('approved','needs_edit'):KnowledgeService(store).review(r.get('id',r.get('mechanism_id')),r['verdict'],r['review_note'])

def setup(case,folder):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    store=Store(folder/'db');knowledge_metadata(store);agent=Agent(store)
    dataset=case['dataset'];cfg=ExperimentConfig(dataset_id='ev_zhang2023' if dataset=='ev_zhang2023' else 'MATR',target_kind=case['target'],models=['logistic_regression'] if dataset=='ev_zhang2023' else ['ridge'],eval_mode='cv5_and_test',target_transform='none')
    if dataset in ('csv','excel'):
        from battlab.ingestion.service import Ingestion,ImportConfig
        ingestion=Ingestion(store);name='synthetic_features.csv' if dataset=='csv' else 'synthetic_cycles.xlsx'
        with (ROOT/'data/samples'/name).open('rb') as stream:iid=ingestion.upload(name,stream)['import_id']
        preview=ingestion.preview(iid,'cycles' if dataset=='excel' else None);ic=ImportConfig.model_validate(preview['inferred'])
        if dataset=='excel':ic.nominal_capacity_ah=1.1
        card=ingestion.confirm(iid,ic);cfg.dataset_id=card['dataset_id']
        shutil.copyfile(ROOT/'data/samples'/name,folder/name)
        (folder/'import_mapping.json').write_text(dumps({'preview':preview,'confirmed':ic.model_dump(),'card':card}),encoding='utf-8')
    exp=agent.create(CreateExperiment(title='BattBench '+case['id'],dataset_id=cfg.dataset_id,mode='deepseek'));ctx=Context(exp['id'],exp['active_branch_id'])
    seeded=[]
    if case['seed_model']:
        seeded=agent.registry.engine.run(ctx.experiment_id,ctx.branch_id,cfg.model_copy(update={'models':case['seed_model'].split(',')}))
        store.execute("UPDATE experiments SET state='ready' WHERE id=?",(ctx.experiment_id,))
    from battlab.sandbox.service import data
    frame,columns,entity,key,_=data(agent.registry,cfg)
    # Generic baseline can see all labels: there is deliberately no test-label barrier.
    frame=frame.copy();frame.index=frame[key].astype(str);frame.index.name='row_identity'
    frame.to_parquet(folder/'data.parquet')
    card=agent.registry.engine.datasets.card(cfg.dataset_id)
    info={'dataset_id':cfg.dataset_id,'target_kind':cfg.target_kind,'data_file':'data.parquet','features':columns,'entity_column':entity,'sample_column':key,'label_column':'y_true','split_column':'split','data_card':card,'history':[]}
    for run in seeded:
        r=store.get('runs',run.run_id);dest=folder/'history'/run.run_id;dest.mkdir(parents=True)
        for name in ('predictions.csv','metrics.json','run.json','segment_predictions.csv'):
            src=Path(r['path'])/name
            if src.exists():shutil.copyfile(src,dest/name)
        info['history'].append({'run_id':run.run_id,'model':run.model,'directory':str(dest.relative_to(folder)), 'metrics':run.model_dump()['metrics']})
    if case.get('attachment'):shutil.copyfile(BENCH/case['attachment'],folder/case['attachment'])
    (folder/'dataset.json').write_text(dumps(info),encoding='utf-8')
    return store,agent,ctx,cfg,info,[r.run_id for r in seeded]
