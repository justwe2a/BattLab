"""Local FastAPI interface; the CLI uses the same Agent service."""
from contextlib import asynccontextmanager
from importlib.util import find_spec
import asyncio
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from fastapi import FastAPI,Request,UploadFile
from fastapi.responses import FileResponse,JSONResponse,StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from battlab.storage import Store
from battlab.orchestration.agent import Agent,PlanConflict,_locks
from battlab.ingestion.service import Ingestion,ImportConfig
from battlab.tools import Context
from battlab import schemas as s
from battlab.knowledge.schemas import SearchInput,SearchOutput,ReviewInput
from battlab.knowledge.runtime import system_status,warmup
from battlab.llm import available, require_cloud_mode

SAMPLE = ROOT / 'data/samples/synthetic_features.csv'

def capabilities():
    # Presence only. Readiness comes from the runtime, without importing torch/SHAP here.
    from battlab.routing.service import router_installed
    torch = find_spec('torch') is not None
    models = ROOT / 'cache/models'
    retrieval = (torch and find_spec('transformers') is not None and find_spec('qdrant_client') is not None
                 and all(any((models / name / f).is_file() for f in ('model.safetensors','pytorch_model.bin'))
                         for name in ('bge-m3','bge-reranker-v2-m3')))
    return dict(sample=SAMPLE.is_file(), torch=torch, shap=find_spec('shap') is not None,
                router=router_installed(), retrieval=retrieval, deepseek=available())

def create_app(directory=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.tasks.recover_interrupted()
        yield
        for cancel in list(app.state.tasks.controls.values()):cancel.set()
    app=FastAPI(title='BattLab',version='0.6.0',lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5173','http://localhost:5173'],allow_methods=['*'],allow_headers=['*'])
    store=Store(directory);agent=Agent(store)
    from battlab.tasks import Tasks,TERMINAL
    tasks=Tasks(store)
    app.state.store=store;app.state.agent=agent;app.state.tasks=tasks

    @app.get('/api/system/status')
    def status():
        from battlab.routing.service import ROUTER
        ROUTER.warmup()
        costs=store.rows('SELECT count(*) calls,coalesce(sum(input_tokens),0) input_tokens,coalesce(sum(output_tokens),0) output_tokens,coalesce(sum(estimated_usd),0) estimated_usd FROM llm_calls')[0]
        costs['currency']='USD';costs['note']='按每次调用记录的计价估算；人民币换算以实际付款汇率为准，不设固定汇率。'
        from battlab.evolution.service import active
        result={**system_status(store),**ROUTER.status(),'usage':costs,'active_release':active(store)['id'],
                'capabilities':capabilities()}
        return result

    @app.get('/api/evolution')
    def evolution_overview():
        from battlab.evolution.service import overview
        return overview(store)

    @app.post('/api/evolution/candidates/{id}/{action}')
    def evolution_decide(id:str,action:str):
        from battlab.evolution.service import decide
        if action not in ('approve','reject'):raise ValueError('未知操作')
        return decide(store,id,action)

    @app.post('/api/evolution/releases/{id}/rollback')
    def evolution_rollback(id:str):
        from battlab.evolution.service import rollback
        return rollback(store,id)

    @app.post('/api/system/warmup',status_code=202)
    def warm():return warmup()

    @app.post('/api/knowledge/search',response_model=SearchOutput)
    def search(body:SearchInput):return agent.registry.knowledge.search(body)

    @app.get('/api/knowledge/terms')
    def terms():return agent.registry.knowledge.terms()

    @app.get('/api/knowledge/mechanisms')
    def mechanisms():return agent.registry.knowledge.mechanisms()

    @app.post('/api/knowledge/mechanisms/{id}/review')
    def review(id:str,body:ReviewInput):return agent.registry.knowledge.review(id,body.status,body.note)

    @app.get('/api/knowledge/documents/{id}/file')
    def source_file(id:str):
        rows=store.rows('SELECT metadata,status FROM kb_documents WHERE doc_id=?',(id,))
        if not rows or rows[0]['status']!='available':raise KeyError('该文献没有可用全文')
        metadata=json.loads(rows[0]['metadata']);path=ROOT/metadata.get('path',metadata.get('text_path',''))
        if not path.is_file():raise KeyError('原文件不存在')
        return FileResponse(path,media_type='application/pdf' if path.suffix=='.pdf' else 'text/plain; charset=utf-8',content_disposition_type='inline')

    @app.patch('/api/experiments/{id}/mode')
    def mode(id:str,body:dict):
        if tasks.active(id):raise PlanConflict('运行中不能修改方案或分支')
        value=body.get('mode')
        if value not in ('local','deepseek'):raise ValueError('请选择 local 或 deepseek')
        if value=='deepseek' and not available():raise ValueError('未配置 DeepSeek API Key')
        with _locks[id]:
            exp=store.get('experiments',id)
            if exp['state'] in ('running','planning','analyzing'):raise ValueError('请等待当前操作完成')
            if value=='deepseek' and exp['mode']!='deepseek':
                check_upload_consent(exp['dataset_id'],body.get('cloud_consent'))
            store.execute('UPDATE experiments SET mode=? WHERE id=?',(value,id))
        return store.snapshot(id)

    @app.exception_handler(KeyError)
    async def missing(request:Request,error:KeyError):
        return JSONResponse(status_code=404,content={'detail':str(error)})

    @app.exception_handler(ValueError)
    async def invalid(request:Request,error:ValueError):
        return JSONResponse(status_code=409 if isinstance(error,PlanConflict) else 400,content={'detail':str(error)})

    @app.get('/api/experiments')
    def experiments(include_archived:bool=False):return store.rows('SELECT id,title,mode,state,dataset_id,active_branch_id,created_at,archived FROM experiments WHERE deleted=0 AND (archived=0 OR ?=1) ORDER BY created_at DESC',(int(include_archived),))

    @app.patch('/api/experiments/{id}')
    def update_experiment(id:str,body:dict):
        if tasks.active(id):raise PlanConflict('运行中不能修改方案或分支')
        with _locks[id]:
            row=store.get('experiments',id)
            if row['state'] in ('running','planning','analyzing'):raise ValueError('请等待当前操作完成')
            if 'title' in body:
                title=str(body['title']).strip()
                if not title:raise ValueError('名称不能为空')
                store.execute('UPDATE experiments SET title=? WHERE id=?',(title[:200],id))
            if 'archived' in body:store.execute('UPDATE experiments SET archived=? WHERE id=?',(int(bool(body['archived'])),id))
        return store.snapshot(id)

    @app.delete('/api/experiments/{id}')
    def delete_experiment(id:str):
        if tasks.active(id):raise PlanConflict('运行中不能修改方案或分支')
        with _locks[id]:
            row=store.get('experiments',id)
            if row['state'] in ('running','planning','analyzing'):raise ValueError('请等待当前操作完成')
            store.execute('UPDATE experiments SET deleted=1,archived=1 WHERE id=?',(id,))
        return {'deleted':True,'retained_artifacts':True}

    @app.post('/api/experiments/{id}/restore')
    def restore_experiment(id:str):
        with _locks[id]:
            row=store.get('experiments',id)
            if row['deleted']:
                store.execute('UPDATE experiments SET deleted=0,archived=0 WHERE id=?',(id,))
        return {'restored':True}

    @app.get('/api/datasets')
    def datasets():
        return [agent.registry.engine.datasets.catalog_card(sid) for sid in ('MATR','ev_zhang2023')]+[json.loads(r['card']) for r in store.rows('SELECT card FROM dataset_snapshots ORDER BY created_at DESC')]

    @app.get('/api/datasets/{id}')
    def dataset(id:str):return agent.registry.engine.datasets.catalog_card(id)

    @app.post('/api/imports',status_code=201)
    def upload(file:UploadFile):return Ingestion(store).upload(file.filename,file.file)

    @app.post('/api/imports/sample',status_code=201)
    def sample():
        if not SAMPLE.is_file():raise KeyError('缺少 data/samples/synthetic_features.csv，请恢复样例或上传本地表格。')
        with SAMPLE.open('rb') as stream:
            return {**Ingestion(store).upload(SAMPLE.name,stream),'filename':SAMPLE.name}

    @app.get('/api/imports/{id}/preview')
    def preview(id:str,sheet:str|None=None):return Ingestion(store).preview(id,sheet)

    @app.post('/api/imports/{id}/confirm',status_code=201)
    def import_confirm(id:str,body:ImportConfig):return Ingestion(store).confirm(id,body)

    def check_upload_consent(dataset_id, consent):
        if dataset_id not in ('MATR','ev_zhang2023') and consent is not True:
            raise ValueError('导入表默认仅在本机使用。请先确认允许将该实验的摘要、字段与分析结果发送给 DeepSeek。')

    @app.post('/api/experiments',status_code=201)
    def create(body:s.CreateExperiment):
        if body.mode=='deepseek':check_upload_consent(body.dataset_id,body.cloud_consent)
        return agent.create(body)

    @app.get('/api/experiments/{id}')
    def experiment(id:str):
        result=tasks.snapshot(id);result['data_card']=agent.registry.engine.datasets.catalog_card(result['dataset_id'])
        return result

    @app.post('/api/experiments/{id}/chat',response_model=s.ChatOutput)
    def chat(id:str,body:s.ChatInput):return agent.readonly_chat(id,body) if tasks.active(id) else agent.chat(id,body)

    @app.post('/api/experiments/{id}/recommendation',response_model=s.ChatOutput)
    def recommend(id:str,body:s.RecommendInput):
        if tasks.active(id):raise PlanConflict('请等待当前任务完成')
        return agent.recommend(id,body.branch_id)

    @app.post('/api/experiments/{id}/confirm')
    def confirm(id:str,body:s.ConfirmInput,background:bool=True):
        if background:return JSONResponse(status_code=202,content=tasks.submit(agent,id,body))
        # Legacy synchronous API remains for CLI and existing integrations.
        if tasks.active(id):raise PlanConflict('当前已有后台任务')
        return agent.confirm(id,body.modifications,branch_id=body.branch_id,plan_version=body.plan_version)

    @app.get('/api/tasks/{id}')
    def task(id:str):return tasks.get(id)

    @app.post('/api/experiments/{id}/tasks/{task_id}/retry',response_model=s.Plan)
    def retry(id:str,task_id:str,body:s.RecommendInput):
        return tasks.retry(agent,id,body.branch_id,task_id)

    @app.post('/api/tasks/{id}/cancel')
    def cancel(id:str):return tasks.cancel(id)

    @app.get('/api/tasks/{id}/events')
    async def task_events(id:str,request:Request,last_event_seq:int=0):
        tasks.get(id)
        cursor=max(last_event_seq,int(request.headers.get('last-event-id','0')))
        async def stream():
            nonlocal cursor
            while not await request.is_disconnected():
                task=tasks.get(id)
                for event in task['events']:
                    if event['seq']>cursor:
                        cursor=event['seq']
                        yield f'id: {cursor}\nevent: progress\ndata: {json.dumps(event,ensure_ascii=False)}\n\n'
                if task['status'] in TERMINAL and task['events'] and task['events'][-1]['stage'] in TERMINAL:break
                await asyncio.sleep(.2)
        return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

    @app.post('/api/experiments/{id}/report')
    def report(id:str,body:dict=None):
        exp=store.get('experiments',id)
        return agent.registry.call('render_report',body or {},Context(id,exp['active_branch_id']))

    @app.get('/api/experiments/{id}/reviews')
    def reviews(id:str,branch_id:str|None=None):
        from battlab.review.service import get_reviews
        store.get('experiments',id)
        return get_reviews(store,id,branch_id)

    @app.post('/api/experiments/{id}/review',status_code=202)
    def expert_review(id:str,body:dict=None):
        exp=store.get('experiments',id)
        require_cloud_mode(store,id)
        if not available():raise ValueError('专家评审需要配置 DeepSeek API Key。')
        return tasks.submit_review(agent,id,(body or {}).get('branch_id') or exp['active_branch_id'])

    @app.post('/api/experiments/{id}/reviews/{rid}/suggestions/{index}')
    def review_suggestion(id:str,rid:str,index:int):
        from battlab.review.service import suggestion_plan
        if tasks.active(id):raise PlanConflict('请等待当前任务完成')
        return suggestion_plan(agent,id,rid,index)

    @app.get('/api/reports/{id}')
    def report_info(id:str):
        from battlab.reports import get_report
        return get_report(store,id)

    @app.get('/api/reports/{id}/download')
    def report_download(id:str,format:str='html',inline:bool=False):
        from battlab.reports import get_report
        if format not in ('html','md'):raise ValueError('format 必须为 html 或 md')
        record=get_report(store,id);path=Path(record['html_path' if format=='html' else 'markdown_path'])
        return FileResponse(path,media_type='text/html' if format=='html' else 'text/markdown',filename=path.name,content_disposition_type='inline' if inline else 'attachment')

    @app.patch('/api/experiments/{id}/plan',response_model=s.Plan)
    def plan(id:str,body:s.PlanUpdate):
        if tasks.active(id):raise PlanConflict('运行中不能修改方案或分支')
        return agent.update_plan(id,body)

    @app.post('/api/experiments/{id}/branches/{bid}/select')
    def select(id:str,bid:str):
        if tasks.active(id):raise PlanConflict('运行中不能修改方案或分支')
        with _locks[id]:agent._context(id,bid)
        return tasks.snapshot(id)

    @app.post('/api/experiments/{id}/tools/{name}')
    def tool(id:str,name:str,body:dict):
        if name not in ('profile_dataset','compare_runs','inspect_errors','plot_artifacts','explain_run','run_reliability'):raise ValueError('此接口仅用于读取与绘图')
        with _locks[id]:
            exp=store.get('experiments',id)
            if exp['state']=='running':raise ValueError('请等待当前运行完成')
            events=[]
            return agent.tool(name,body,Context(id,exp['active_branch_id']),events)

    @app.post('/api/experiments/{id}/branches',response_model=s.BranchOutput,status_code=201)
    def branch(id:str,body:s.BranchInput):
        if tasks.active(id):raise PlanConflict('运行中不能修改方案或分支')
        return agent.branch(id,body)

    @app.get('/api/experiments/{id}/code_nodes')
    def nodes(id:str,branch_id:str|None=None):
        store.get('experiments',id)
        from battlab.sandbox.service import code_nodes
        return code_nodes(store,id,branch_id)

    @app.get('/api/runs/{id}')
    def run(id:str):
        row=store.get('runs',id)
        for key in ('config','result'):row[key]=json.loads(row[key]) if row[key] else None
        return row

    @app.get('/api/artifacts/{id}')
    def artifact(id:str):
        row=store.get('artifacts',id);path=Path(row['path'])
        if not path.is_file():raise KeyError('产物文件不存在')
        return FileResponse(path,filename=path.name)

    web=ROOT/'apps/web/dist'
    if web.exists():app.mount('/',StaticFiles(directory=web,html=True),name='web')
    return app

app=create_app()
