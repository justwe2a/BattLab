"""Immutable reports assembled from verified files, never LLM-written metrics."""
import html
import json
import subprocess
from pathlib import Path
from pydantic import Field
from .schemas import PlotInput, Schema
from .storage import ROOT, uid, now, dumps
from .metrics import recompute

class ReportInput(Schema):
    branch_ids: list[str] = Field(default_factory=list)

class ReportOutput(Schema):
    report_id: str
    title: str
    html_url: str
    markdown_url: str
    manifest: dict

def get_report(store, rid):
    row = store.get('artifacts',rid)
    if row['kind'] != 'report_manifest': raise KeyError('不是实验报告')
    return json.loads(Path(row['path']).read_text(encoding='utf-8'))

def git_metadata():
    """A source archive has no revision, even inside another Git checkout."""
    revision, modified = 'unavailable', None
    if (ROOT / '.git').exists():
        try:
            head = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, capture_output=True)
            if head.returncode == 0:
                revision = head.stdout.decode('ascii').strip()
                status = subprocess.run(['git','--no-optional-locks','status','--porcelain'], cwd=ROOT, capture_output=True)
                if status.returncode == 0:
                    modified = bool(status.stdout)
        except OSError:
            # Git is optional for local installs. Unknown must not imply a clean tree.
            pass
    return {'code_version': revision, 'working_tree_modified': modified}

def report_goals(exp, selected):
    """Resolve the version actually executed, including edits made on confirmation."""
    plans, latest, goals = {}, {}, []
    for message in exp['messages']:
        bid, role, data = message['branch_id'], message['role'], message['payload']
        if bid not in selected:
            continue
        if role == 'plan':
            plans[bid, data.get('version')] = data.get('goal')
            latest[bid] = message
        elif role == 'plan_cancelled':
            latest.pop(bid, None)
        elif role == 'confirmation' or (role == 'event' and data.get('stage') == 'user_confirmed'):
            version = data.get('executed_plan_version') or data.get('plan_version')
            plan = latest.pop(bid, None)
            goal = plans.get((bid, version))
            if not goal and plan and (version is None or plan['payload'].get('version') is None):
                goal = plan['payload'].get('goal')
            if goal:
                goals.append(goal)
    # Older branches may only have a plan followed by a run, without confirmation messages.
    for bid, plan in latest.items():
        if any(r['branch_id'] == bid and r['created_at'] >= plan['created_at'] for r in exp['runs']):
            goals.append(plan['payload'].get('goal'))
    return list(dict.fromkeys(g for g in goals if g))

def render_report(registry, request, ctx):
    store=registry.store; exp=store.snapshot(ctx.experiment_id)
    selected=request.branch_ids or [b['id'] for b in exp['branches']]
    for bid in selected: store.scoped('branches',bid,ctx.experiment_id)
    folder=store.directory/ctx.experiment_id/'reports'/uid('report');folder.mkdir(parents=True)
    card=registry.engine.datasets.card(exp['dataset_id'])
    manifest={'created_at':now(),'experiment_id':ctx.experiment_id,'title':exp['title'],
        'branch_ids':selected,'data_card':card,'runs':[],'artifact_manifest':[],
        'evidence':{'A':[],'B':[],'C':[]},'code_nodes':[],'failures':[]}
    manifest['goals']=report_goals(exp,selected)
    manifest.update(git_metadata())
    for run in exp['runs']:
        if run['branch_id'] not in selected:continue
        if run['status']!='completed':
            manifest['failures'].append({'run_id':run['id'],'status':run['status'],'result':run['result']});continue
        path=Path(run['path']);metrics=json.loads((path/'metrics.json').read_text(encoding='utf-8'))
        if metrics!=recompute(path/'predictions.csv'):raise ValueError(f"运行 {run['id']} 的落盘指标与独立重算不符")
        meta=json.loads((path/'run.json').read_text(encoding='utf-8'))
        item={'run_id':run['id'],'branch_id':run['branch_id'],'model':run['model'],'config':run['config'],
            'metrics':metrics,'protocol':meta.get('task_protocol',{}),'metrics_source':str(path/'metrics.json'),
            'predictions_source':str(path/'predictions.csv'),'segment_metrics':meta.get('segment_metrics')}
        if meta.get('code_node_id'):
            node=store.rows('SELECT source FROM code_nodes WHERE id=?',(meta['code_node_id'],))
            if node and 'def engineer_observations(' in node[0]['source']:
                item['protocol']={**item['protocol'],'custom_observation_input':'raw capacity prefix before default despiking',
                    'comparison_boundary':'自定义代码额外处理原始容量历史；不能视为仅替换模型或损失函数的单因素对照。'}
        if item['segment_metrics'] is not None and item['segment_metrics']!=recompute(path/'segment_predictions.csv'):
            raise ValueError('片段级指标独立重算不一致')
        manifest['runs'].append(item)
        manifest['evidence']['A'].append({'run_id':run['id'],'source':item['metrics_source'],'verified':True})
    from .sandbox.service import code_nodes
    for node in code_nodes(store,ctx.experiment_id):
        if node['branch_id'] in selected:
            manifest['code_nodes'].append({k:node[k] for k in ('id','parent_id','branch_id','source','diff','status','log')})
            if node['status']!='completed':manifest['failures'].append({'code_node_id':node['id'],'status':node['status'],'log':node['log']})
    if store.rows("SELECT name FROM sqlite_master WHERE type='table' AND name='background_tasks'"):
        for task in store.rows("SELECT id,branch_id,status,error FROM background_tasks WHERE experiment_id=? AND status IN ('failed','cancelled','interrupted')",(ctx.experiment_id,)):
            if task['branch_id'] in selected:manifest['failures'].append({'task_id':task['id'],'status':task['status'],'error':task['error']})
    seen=set()
    for message in exp['messages']:
        if message['branch_id'] not in selected:continue
        payload=message['payload']
        for citation in payload.get('citations',payload.get('result',{}).get('citations',[])):
            key=dumps(citation)
            if citation.get('grade')=='A':continue
            if key in seen:continue
            seen.add(key)
            grade='C' if citation.get('mechanism_status') in ('draft_grounded','needs_edit') or citation.get('grade')=='C' else 'B'
            if citation.get('doc_id') or citation.get('source'):manifest['evidence'][grade].append(citation)
    manifest['evidence']['C'].append({'text':'模型关联与特征贡献不等于已证实的电化学因果。'})
    images=[]
    for artifact in exp['artifacts']:
        if artifact['branch_id'] not in selected or artifact['kind'].startswith('report_'):continue
        p=Path(artifact['path'])
        manifest['artifact_manifest'].append({k:artifact[k] for k in ('id','branch_id','run_id','kind','path')})
        if p.suffix=='.png' and p.is_file():images.append((artifact,p))
    # Re-render the core comparisons from immutable predictions with explicit
    # evaluation provenance. Earlier PNGs often lacked this metadata.
    from .tools import Context
    from .presentation import EVALUATIONS
    core={'model_comparison','pred_vs_true','roc_pr_curve','confusion_matrix'}
    images=[(a,p) for a,p in images if a['kind'] not in core]
    for bid in selected:
        branch_runs=[r for r in manifest['runs'] if r['branch_id']==bid]
        for target in dict.fromkeys(r['config']['target_kind'] for r in branch_runs):
            group=[r for r in branch_runs if r['config']['target_kind']==target]
            evaluation='test' if all('test' in r['metrics'] for r in group) else 'cv5_oof'
            kinds=('roc_pr_curve','confusion_matrix') if target=='fault_presence' else ('model_comparison','pred_vs_true')
            for kind in kinds:
                plot=PlotInput(kind=kind,dataset_id=exp['dataset_id'],run_ids=[r['run_id'] for r in group],evaluation=evaluation)
                path=folder/(kind+'_'+uid('fig')+'.png')
                registry.draw_plot(plot,Context(ctx.experiment_id,bid),path)
                item={'id':path.stem,'scope':'report','branch_id':bid,'run_id':None,'run_ids':plot.run_ids,
                      'kind':kind,'path':str(path),'evaluation_label':EVALUATIONS[evaluation]}
                images.append((item,path))
                manifest['artifact_manifest'].append(item)
    for a,p in images:
        if a.get('evaluation_label'):continue
        analysis=p.parent/'analysis.json'
        if analysis.exists():
            info=json.loads(analysis.read_text(encoding='utf-8'))
            evaluation=info.get('evaluation') or info.get('config',{}).get('evaluation')
            if evaluation:a['evaluation_label']=EVALUATIONS.get(evaluation,evaluation)
    from .report_view import views
    from .evolution.service import active
    manifest['experiment_release']=exp.get('release_id') or 'rel_v1'
    manifest['active_release']=active(store)['id']
    from .review.service import get_reviews
    manifest['expert_reviews']=[r for bid in selected for r in get_reviews(store,ctx.experiment_id,bid)[:1]]
    body,md=views(exp,manifest,images)
    esc=lambda x:html.escape(str(x))
    (folder/'report.md').write_text('\n\n'.join(md),encoding='utf-8')
    (folder/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+esc(exp['title'])+'</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:24px;color:#183239}h1+p{background:#eaf4f1;padding:18px;border-left:4px solid #27816e;border-radius:8px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:8px;border-bottom:1px solid #d8e3e4;text-align:left;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6f6;padding:16px;font-size:12px}img{max-width:100%}h2{margin-top:40px}details{margin:12px 0}figcaption{color:#4a6565;font-size:14px}summary{cursor:pointer;padding:14px;background:#edf2f2}</style>'+''.join(body)+'</html>',encoding='utf-8')
    for kind in ('html','md'):store.add_artifact(ctx.experiment_id,ctx.branch_id,'report_'+kind,folder/f'report.{kind}')
    report_id=store.add_artifact(ctx.experiment_id,ctx.branch_id,'report_manifest',folder/'manifest.json')['artifact_id']
    manifest.update(report_id=report_id,html_path=str(folder/'report.html'),markdown_path=str(folder/'report.md'))
    (folder/'manifest.json').write_text(dumps(manifest),encoding='utf-8')
    return ReportOutput(report_id=report_id,title=exp['title'],html_url=f'/api/reports/{report_id}/download?format=html',markdown_url=f'/api/reports/{report_id}/download?format=md',manifest=manifest)
