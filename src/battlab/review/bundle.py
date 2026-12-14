"""Rebuild an allowlisted CV-only view; never use conversation or full result JSON."""
import json
from pathlib import Path
import pandas as pd
from ..storage import dumps
from ..metrics import read_predictions, recompute

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def cv_rows(path):
    # Held-out rows never leave this reader. No test data is saved in the review workspace.
    return pd.concat([part.loc[part['split'].eq('cv5_oof')].copy() for part in read_predictions(path,chunksize=4096,float_precision="round_trip")],ignore_index=True)

def evidence_map(bundle):
    result={}
    def walk(value,prefix):
        result[prefix]=value
        if isinstance(value,dict):
            for k,v in value.items():walk(v,prefix+'.'+k)
        elif isinstance(value,list):
            for i,v in enumerate(value):walk(v,prefix+'.'+str(i))
    for key in ('data_card','runs','mechanisms'):walk(bundle.get(key,{}),key)
    return result

def build_dev_review_bundle(registry,ctx,folder):
    store=registry.store;exp=store.get('experiments',ctx.experiment_id)
    store.scoped('branches',ctx.branch_id,ctx.experiment_id)
    card=registry.engine.datasets.card(exp['dataset_id'])
    safe_card={k:card[k] for k in ('dataset_id','name','train_cells','split','label_note','phenomena') if k in card}
    if card.get('audits'):
        safe_card['audits']=[{k:a[k] for k in ('brand','vehicles','class_counts','segments','segments_per_vehicle','anomalies') if k in a} for a in card['audits']]
    bundle={'test_data_excluded':True,'evaluation':'cv5_oof','data_card':safe_card,'runs':{},'mechanisms':[],
            'scope_note':'DataCard 是已知数据来源审计，不是测试表现；只读 CV 证据，禁止按留出集调参。'}
    rows=store.rows('SELECT id,model,path,config,status FROM runs WHERE experiment_id=? AND branch_id=? ORDER BY created_at',(ctx.experiment_id,ctx.branch_id))
    bundle['failed_run_count']=sum(r['status']!='completed' for r in rows)
    for row in rows:
        if row['status']!='completed':continue
        path=Path(row['path']);metrics=read(path/'metrics.json').get('cv5_oof')
        if metrics is None:continue
        cv=cv_rows(path/'predictions.csv')
        if cv.empty:continue
        target=folder/(row['id']+'_cv.csv');cv.to_csv(target,index=False)
        verified=recompute(target)['cv5_oof']
        if verified!=metrics:raise ValueError('CV 指标独立核验失败；专家无权覆盖')
        config=read_json_config(row['config']);config['eval_mode']='cv5'
        # Entity information derives solely from CV rows. Model error lists are not read from messages.
        error=(cv.y_score-cv.y_true).abs() if 'y_score' in cv else (cv.y_pred-cv.y_true).abs()
        top=cv.loc[error.nlargest(3).index]
        cols=[c for c in ('cell_id','vehicle_id','sample_id','brand','y_true','y_pred','y_score','threshold','n_segments') if c in top]
        item={'model':row['model'],'config':config,'cv5_oof':verified,'errors':top[cols].to_dict('records')}
        node_id=read(path/'run.json').get('code_node_id') if row['model']=='custom' else None
        nodes=store.rows("SELECT source,diff FROM code_nodes WHERE id=? AND experiment_id=? AND branch_id=? AND status='completed'",(node_id,ctx.experiment_id,ctx.branch_id)) if node_id else []
        if nodes:
            import ast
            source=nodes[0]['source']
            item['custom_code']={'source':source,'diff':nodes[0]['diff']}
            item['code_contract']={'functions':[n.name for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],'raw_history_processing':'def engineer_observations(' in source,'multiple_interventions':any(x in source for x in ('def engineer_features(', 'def engineer_observations('))}
        bundle['runs'][row['id']]=item
    if not bundle['runs']:raise ValueError('该分支没有可独立核验的 CV 运行；请先完成训练内交叉验证')
    # Only existing CV explanations with an explicit evaluation tag and a CV entity are admissible.
    for a in store.rows("SELECT path,run_id FROM artifacts WHERE experiment_id=? AND branch_id=? AND kind='explanation'",(ctx.experiment_id,ctx.branch_id)):
        if a['run_id'] not in bundle['runs']:continue
        if Path(a['path']).suffix!='.json':continue
        info=read(a['path'])
        if info.get('evaluation')!='cv5_oof':continue
        bundle['runs'][a['run_id']]['shap']={k:info[k] for k in ('method','output_scale','global_importance','note') if k in info}
    if store.rows("SELECT name FROM sqlite_master WHERE name='kb_mechanisms'"):
        items=[json.loads(r['content']) for r in store.rows('SELECT content FROM kb_mechanisms')]
        bundle['mechanisms']=[{k:m[k] for k in ('id','feature','direction','chemistry','mechanism','boundary','status','source') if k in m} for m in items if m.get('status')=='approved' and m.get('id') in (('thermal_rise','sensor_bias') if exp['dataset_id']=='ev_zhang2023' else ('delta_variance','sei_growth','cold_plating'))]
    (folder/'bundle.json').write_text(dumps(bundle),encoding='utf-8')
    return bundle

def read_json_config(value):return json.loads(value) if isinstance(value,str) else dict(value)
