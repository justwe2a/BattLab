"""Code lineage, bounded repair, fold-isolated workers and trusted scoring."""
import difflib
import ast
import json
import re
import shutil
import time
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.model_selection import GroupKFold,StratifiedKFold
from ..schemas import Schema,ExperimentConfig,RunView
from ..storage import ROOT,uid,now,dumps
from .checks import check_source,UnsafeCode
from .windows import launch
from ..execution import emit, checkpoint, Cancelled

CONTRACT='''Return JSON {"source": "Python source"}. Only write custom_module.py.
Required build_model() returns an estimator with fit(X_train,y_train), predict(X) (regression) or predict_proba(X) (classification).
Optional engineer_features(df_fit,df_apply) returns the two transformed feature DataFrames, keeping row order and count; fit any learned transformation only on df_fit.
ONLY when observation_input=raw_history, for MATR trajectories or imported cycle_summary, optional engineer_observations(df_fit,df_apply,history_fit,history_apply) can replace/add features using raw capacity observations. Each history is a row-aligned list of DataFrames with cycle,capacity columns, strictly cut at that sample's observation time. No future observations, targets or lifecycle length are supplied. Called before engineer_features. The capacity history is raw (before default despiking); describe any custom preprocessing explicitly. Feature tables and EV cached sensor features have no capacity history.
Implement ONLY requested changes and the necessary build_model. Do not add unused hooks, extra model factories or silent fallback estimators. Capacity retention normally uses capacity_late/capacity_early. Use engineer_observations ONLY when the user explicitly asks for custom raw-history preprocessing/features. Return actual source, never the literal placeholder "Python source".
Available numpy/scipy/pandas/sklearn/xgboost/lightgbm/torch/math. No files/network/process/env/reflection access. No labels in feature DataFrames.
Use n_jobs=1 and random_state=0 for sklearn estimators. No stdout tables. Each isolated worker sees one fold's fit labels only.
MATR features include capacity_early,capacity_late,capacity_mean,capacity_slope,log_var_delta. Capacity retention can be capacity_late/capacity_early; do not claim it uses physical cycles1/100: the accepted window uses recorded summary2/101 by default.
For PyTorch use CPU tensors/device only, at most two threads. A plain estimator wrapping torch.nn.Sequential is supported; no CUDA. No subprocess DataLoaders.
For classification optionally define aggregate_vehicle_scores(scores): input DataFrame vehicle_id,sample_id,y_score ONLY; return DataFrame vehicle_id,y_score exactly one per vehicle, finite probabilities [0,1]. This function must be stateless (no fitted estimator or cross-vehicle learning); thresholding is performed ONLY by the host using training OOF. Do not emit hard classes.
No heldout labels, metrics or test-driven fixes. Repair only runtime/interface/syntax errors; never change protocol to improve scores.'''

class CustomInput(Schema):
    observation_input: Literal['features','raw_history'] = 'features'
    request: str
    config: ExperimentConfig=Field(default_factory=ExperimentConfig)
    source: str | None=None
    timeout_seconds: int=Field(default=60,ge=1,le=60)

class CustomOutput(Schema):
    nodes: list[dict]
    runs: list[RunView]=Field(default_factory=list)
    status: str
    note: str='模型代码仅输出预测；正式指标由 AppContainer 外可信评估器独立重算。'

def setup(store):
    store.execute('''CREATE TABLE IF NOT EXISTS code_nodes(id TEXT PRIMARY KEY,experiment_id TEXT,branch_id TEXT,parent_id TEXT,source TEXT,diff TEXT,log TEXT,status TEXT,result TEXT,path TEXT,created_at TEXT)''')

def code_nodes(store,eid,bid=None):
    setup(store)
    return store.rows('SELECT * FROM code_nodes WHERE experiment_id=?'+(' AND branch_id=?' if bid else '')+' ORDER BY rowid',(eid,bid) if bid else (eid,))

def parse_source(content):
    """Normalize equivalent JSON code fields; malformed responses are repairable."""
    try:payload=json.loads(content)
    except (TypeError,json.JSONDecodeError) as exc:raise ValueError('代码响应必须是 JSON 对象，包含 source Python 源码字段：'+str(exc)) from exc
    if not isinstance(payload,dict):raise ValueError('代码响应必须是 JSON 对象，包含 source 字段')
    for field in ('source','content','code'):
        value=payload.get(field)
        if isinstance(value,str) and value.strip():
            value=re.sub(r'^```(?:python|py)?\s*\n?|\n?```\s*$','',value.strip(),flags=re.I)
            try:tree=ast.parse(value)
            except SyntaxError as exc:raise ValueError(f'{field} 字段不是合法 Python：{exc}') from exc
            if not any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='build_model' for n in tree.body):raise ValueError(f'{field} 字段缺少必需的 build_model()；请返回完整 Python 源码')
            return value
    raise ValueError('代码响应缺少非空 source 字段（兼容 content/code），请返回 {"source":"完整 Python 源码"}')

def generate(store,eid,request,columns,previous=None,error=None,config=None,observation_input="features"):
    from ..llm import LLM
    response=LLM(store).call(eid,[{'role':'system','content':CONTRACT},
        {'role':'user','content':dumps(dict(request=request,columns=columns,observation_input=observation_input,protocol=config.model_dump() if config else None,previous_source=previous,error=(error or '')[-2200:]))}],response_format={'type':'json_object'})
    return parse_source(response.content)

def data(registry,config):
    if config.dataset_id=='ev_zhang2023':
        from ..datasets.ev_fault import load,META
        from ..fault_engine import split_frame
        frame,units,_,k=split_frame(load(config.ev_scope),config.test_fraction)
        columns=[c for c in frame if c not in META];entity='vehicle_id';key='segment_id'
        splits=[]
        for a,b in StratifiedKFold(k,shuffle=True,random_state=0).split(units,units.brand+':'+units.y_true.astype(str)):
            splits.append((units.iloc[a].vehicle_id.tolist(),units.iloc[b].vehicle_id.tolist()))
    else:
        from ..modeling import feature_columns
        from ..trajectories import load_trajectories
        frame=(load_trajectories(config) if config.target_kind!='total_life' else registry.engine.cache.load(config.window,config.despike_capacity) if config.dataset_id=='MATR' else registry.engine.datasets.load(config))[0]
        columns=feature_columns(frame,'custom');entity='cell_id';key='sample_id' if 'sample_id' in frame else 'cell_id'
        train=frame[frame.split=='train'];splits=[]
        # One-row total-life tasks retain the accepted shuffled KFold protocol.
        from sklearn.model_selection import KFold
        iterator=KFold(5,shuffle=True,random_state=0).split(train) if train[entity].is_unique else GroupKFold(5).split(train,groups=train[entity])
        for a,b in iterator:splits.append((train.iloc[a][entity].unique().tolist(),train.iloc[b][entity].unique().tolist()))
    return frame,columns,entity,key,splits

def observations(registry, frame, config, key):
    """Only observed prefixes enter the worker; full trajectories stay on the host."""
    if config.dataset_id=='ev_zhang2023':raise ValueError('EV 缓存提供传感器统计特征，不能申请容量轨迹')
    if config.dataset_id!='MATR' and registry.engine.datasets.card(config.dataset_id)['table_type']=='feature_table':raise ValueError('特征表没有原始容量轨迹')
    if config.dataset_id=='MATR':
        all_curves=pd.read_csv(ROOT/'artifacts/m1_baseline/cycle_audit.csv')
        all_curves=all_curves[all_curves.processed_index>=0]
    else:
        all_curves=pd.read_parquet(Path(registry.store.get('dataset_snapshots',config.dataset_id)['path'])/'curves.parquet').rename(columns={'cycle':'merged_summary_cycle','capacity':'max_Qd_Ah'})
    histories={}
    for cell, samples in frame.groupby('cell_id'):
        curves=all_curves[all_curves.cell_id==cell]
        if 'processed_index' in curves:curves=curves[curves.processed_index>=0]
        for sample in samples.to_dict('records'):
            limit=sample.get('observation_cycle') or (101 if config.window=='official_11_101' else 100 if config.window=='recorded_10_100' else config.observation_n)
            observed=curves[curves.merged_summary_cycle<=limit][['merged_summary_cycle','max_Qd_Ah']].rename(columns={'merged_summary_cycle':'cycle','max_Qd_Ah':'capacity'})
            histories[str(sample[key])]=observed.to_dict('records')
    return histories

def execute(registry,request,ctx,repair=None):
    store=registry.store;setup(store);config=request.config.model_copy(update={'models':['custom']})
    if config.dataset_id=='ev_zhang2023':config=config.model_copy(update={'target_kind':'fault_presence','window':'provided_features','target_transform':'none'})
    elif config.dataset_id=='MATR' and config.target_kind!='total_life':config=config.model_copy(update={'window':'history_to_t'})
    elif config.dataset_id!='MATR':
        if config.target_kind!='total_life':raise ValueError('导入表当前支持其已确认的总寿命标签；动态任务请使用 MATR 完整轨迹')
        card=registry.engine.datasets.card(config.dataset_id)
        config=config.model_copy(update={'window':'provided_features' if card['table_type']=='feature_table' else 'early_n','observation_n':None if card['table_type']=='feature_table' else config.observation_n or card['config']['observation_n']})
    emit('loading_features', model='custom')
    frame,columns,entity,key,splits=data(registry,config)
    source=request.source;parent=None;previous=None;nodes=[];error=None
    for attempt in range(1,4):
        emit('custom_code_attempt', current=attempt, total=3)
        nid=uid('code');folder=ROOT/'workspaces'/ctx.experiment_id/ctx.branch_id/nid;folder.mkdir(parents=True)
        store.execute('INSERT INTO code_nodes VALUES(?,?,?,?,?,?,?,?,?,?,?)',(nid,ctx.experiment_id,ctx.branch_id,parent,source or '','','','running',None,str(folder),now()))
        logs=[];start=time.perf_counter()
        try:
            checkpoint()
            if source is None:source=(repair or (lambda previous,error:generate(store,ctx.experiment_id,request.request,columns,previous,error,config,request.observation_input)))(previous,error)
            diff=''.join(difflib.unified_diff((previous or '').splitlines(True),source.splitlines(True),fromfile=parent or 'empty',tofile=nid))
            (folder/'custom_module.py').write_text(source,encoding='utf-8');(folder/'changes.diff').write_text(diff,encoding='utf-8')
            store.execute('UPDATE code_nodes SET source=?,diff=? WHERE id=?',(source,diff,nid))
            check_source(source)
            uses_history=any(getattr(n,'name',None)=='engineer_observations' for n in check_source(source).body)
            if uses_history and request.observation_input!='raw_history':raise ValueError('方案只授权现有特征输入。请移除 engineer_observations，仅在 engineer_features 中实现用户请求；容量保持率用 capacity_late/capacity_early。')
            histories=observations(registry,frame,config,key) if uses_history else None
            pred=[];custom_vehicles=[];audits=[];train=frame[frame.split=='train'];test=frame[frame.split=='test'];jobs=[]
            for fold,(a,b) in enumerate(splits):jobs.append((fold,'cv5_oof',train[train[entity].isin(a)],train[train[entity].isin(b)]))
            if config.eval_mode=='cv5_and_test':jobs.append((-1,'test',train,test))
            for fold,split,fit,valid in jobs:
                emit('cv_fold' if fold>=0 else 'test_fit', model='custom', current=fold+1 if fold>=0 else None, total=len(splits))
                work=folder/f'worker_{fold}';work.mkdir()
                shutil.copyfile(Path(__file__).with_name('runner.py'),work/'runner.py')
                (work/'custom_module.py').write_text(source,encoding='utf-8')
                fit_packet=fit[columns].copy();fit_packet['entity_id']=fit[entity];fit_packet['sample_id']=fit[key];fit_packet['y_train']=fit.y_true
                apply_packet=valid[columns].copy();apply_packet['entity_id']=valid[entity];apply_packet['sample_id']=valid[key]
                fit_packet.to_parquet(work/'train.parquet',index=False);apply_packet.to_parquet(work/'apply.parquet',index=False)
                if histories is not None:
                    for part,packet in [('fit',fit),('apply',valid)]:
                        (work/f'history_{part}.json').write_text(dumps([histories[str(k)] for k in packet[key]]),encoding='utf-8')
                (work/'worker.json').write_text(dumps({'classification':config.target_kind=='fault_presence','target_transform':config.target_transform}),encoding='utf-8')
                remaining=request.timeout_seconds-(time.perf_counter()-start)
                if remaining<=0:raise TimeoutError('本次代码尝试的总执行预算已用尽')
                outcome=launch(work,timeout=remaining)
                log=(work/'worker.log').read_text(encoding='utf-8') if (work/'worker.log').exists() else 'worker exited before logging'
                logs.append(dumps(outcome)+'\n'+log)
                if outcome.get('cancelled'):raise Cancelled('用户停止运行，沙箱 Job 已终止')
                checkpoint()
                if outcome['timed_out']:raise TimeoutError('子进程超过硬超时，Windows Job 已终止')
                if outcome['exit_code']:raise RuntimeError(log[-3000:])
                output=pd.read_csv(work/'predictions.csv',dtype={'sample_id':str},float_precision='round_trip')
                expected=valid[key].astype(str)
                if output.sample_id.duplicated().any() or set(output.sample_id)!=set(expected):raise ValueError('预测 ID 缺失、重复或越界')
                values=output.set_index('sample_id').loc[expected,'prediction'].to_numpy(float)
                if not np.isfinite(values).all():raise ValueError('非有限预测')
                if config.target_kind=='fault_presence':
                    if ((values<0)|(values>1)).any():raise ValueError('分类概率须在 0..1')
                    pred.append(valid[['vehicle_id','brand','segment_id','y_true']].assign(split=split,fold=fold,y_score=values))
                    if (work/'vehicle_scores.csv').exists():
                        scores=pd.read_csv(work/'vehicle_scores.csv',dtype={'vehicle_id':str},float_precision='round_trip')
                        units=valid.groupby('vehicle_id',sort=True).agg(brand=('brand','first'),y_true=('y_true','first'),n_segments=('segment_id','size')).reset_index()
                        if scores.vehicle_id.duplicated().any() or set(scores.vehicle_id)!=set(units.vehicle_id):raise ValueError('自定义聚合必须保留全部车辆且不得重复')
                        values=scores.set_index('vehicle_id').loc[units.vehicle_id,'y_score'].to_numpy(float)
                        if not np.isfinite(values).all() or ((values<0)|(values>1)).any():raise ValueError('自定义车辆概率须有限且在 0..1')
                        custom_vehicles.append(units.assign(split=split,fold=fold,y_score=values))
                else:
                    from ..engine import prediction_rows
                    pred.append(pd.DataFrame(prediction_rows(valid,values,split,fold)))
                audits.append(dict(fold=fold,fit_entities=sorted(fit[entity].unique()),apply_entities=sorted(valid[entity].unique()),**outcome))
            emit('evaluating_metrics', model='custom')
            result=persist(registry,ctx,config,nid,frame,pd.concat(pred,ignore_index=True),audits,time.perf_counter()-start,pd.concat(custom_vehicles,ignore_index=True) if custom_vehicles else None)
            # Workspace exports intentionally contain no reference labels.
            allpred=pd.concat(pred,ignore_index=True)
            for split,name in [('cv5_oof','val_predictions.csv'),('test','test_predictions.csv')]:
                part=allpred[allpred.split==split]
                if len(part):part[[c for c in part if c not in ('y_true','label_completed')]].to_csv(folder/name,index=False)
            summary=dict(run_id=result.run_id,metrics=result.model_dump()['metrics'],audits=audits)
            store.execute('UPDATE code_nodes SET status=?,log=?,result=? WHERE id=?',('completed','\n'.join(logs),dumps(summary),nid))
            nodes.append(dict(node_id=nid,parent_id=parent,status='completed',attempt=attempt))
            return CustomOutput(nodes=nodes,runs=[result],status='completed')
        except Cancelled as exc:
            store.execute('UPDATE code_nodes SET status=?,log=? WHERE id=?',('cancelled','\n'.join(logs)+'\n'+str(exc),nid))
            raise
        except Exception as exc:
            error=type(exc).__name__+': '+str(exc);status='blocked' if isinstance(exc,UnsafeCode) else 'timeout' if isinstance(exc,TimeoutError) else 'failed'
            store.execute('UPDATE code_nodes SET status=?,log=? WHERE id=?',(status,'\n'.join(logs)+'\n'+error,nid))
            nodes.append(dict(node_id=nid,parent_id=parent,status=status,attempt=attempt,error=error[-1500:]))
            if status in ('blocked','timeout'):break
            previous=source;parent=nid;source=None
    return CustomOutput(nodes=nodes,status=nodes[-1]['status'])

def persist(registry,ctx,config,nid,frame,pred,audits,duration,custom_vehicles=None):
    store=registry.store;rid=uid('run');folder=store.directory/ctx.experiment_id/ctx.branch_id/rid;folder.mkdir(parents=True)
    extra={}
    if custom_vehicles is not None:config=config.model_copy(update={'vehicle_aggregation':'custom'})
    if config.target_kind=='fault_presence':
        from ..fault_metrics import aggregate,choose_threshold,recompute_fault
        vehicles=custom_vehicles if custom_vehicles is not None else aggregate(pred,config.vehicle_aggregation);oof=vehicles[vehicles.split=='cv5_oof']
        shared=choose_threshold(oof,config.threshold_objective)
        thresholds={b:choose_threshold(g,config.threshold_objective) if config.threshold_scope=='per_brand' else shared for b,g in oof.groupby('brand')}
        for f in (pred,vehicles):f['threshold']=f.brand.map(thresholds);f['y_pred']=(f.y_score>=f.threshold).astype(int)
        pred.to_csv(folder/'segment_predictions.csv',index=False);vehicles.to_csv(folder/'predictions.csv',index=False)
        metrics=recompute_fault(folder/'predictions.csv');extra={'thresholds_by_brand':thresholds,'threshold_source':'training OOF only','segment_metrics':recompute_fault(folder/'segment_predictions.csv')}
        (folder/'segment_metrics.json').write_text(dumps(extra['segment_metrics']),encoding='utf-8')
    else:
        from ..metrics import recompute
        pred.to_csv(folder/'predictions.csv',index=False);metrics=recompute(folder/'predictions.csv')
    frame.to_parquet(folder/'features.parquet',index=False)
    if config.dataset_id=='MATR':
        from ..trajectories import load_trajectories
        diagnostics=(registry.engine.cache.load(config.window,config.despike_capacity) if config.target_kind=='total_life' else load_trajectories(config))[1]
    else:diagnostics={c:[] for c in frame.get('cell_id',frame.get('vehicle_id')).unique()}
    (folder/'diagnostics.json').write_text(dumps(diagnostics),encoding='utf-8')
    from ..trajectories import task_protocol
    protocol=task_protocol(config) if config.target_kind in ('remaining_cycles','soh') else {'target_kind':config.target_kind,'grouping':'vehicle_id' if config.target_kind=='fault_presence' else 'cell_id'}
    if config.target_kind=='fault_presence':
        protocol.update(aggregation='custom aggregate_vehicle_scores' if custom_vehicles is not None else config.vehicle_aggregation,threshold_vehicle_ids=sorted(oof.vehicle_id.tolist()),threshold_source='training OOF vehicles only',threshold_scope=config.threshold_scope,threshold_objective=config.threshold_objective,thresholds_by_brand=thresholds,cv_note='OOF threshold metrics are development estimates; labels are vehicle-inherited, no fault onset/type labels')
    source_text=store.rows('SELECT source FROM code_nodes WHERE id=?',(nid,))[0]['source']
    protocol['custom_observation_input']='raw capacity prefix before default despiking' if 'def engineer_observations(' in source_text else 'existing protocol feature table'
    protocol['comparison_boundary']='Custom feature/preprocessing/model changes are a combined intervention; not a single-factor algorithm comparison unless the source confirms that.'
    meta=dict(run_id=rid,seed=0,task_protocol=protocol,dataset_card=registry.engine.datasets.card(config.dataset_id),feature_columns=[c for c in frame if c not in ('brand','vehicle_id','cell_id','segment_id','sample_id','split','y_true','label_completed','feature_max_cycle','target_cycle','observation_cycle')],code_node_id=nid,config=config.model_dump(),folds=audits,evaluator='external trusted host; no evaluation labels supplied to workers',duration_seconds=duration,**extra)
    for name,value in [('metrics.json',metrics),('run.json',meta)]: (folder/name).write_text(dumps(value),encoding='utf-8')
    store.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)',(rid,ctx.experiment_id,ctx.branch_id,'custom','running',dumps(config.model_dump()),None,str(folder),now()))
    result=RunView(run_id=rid,branch_id=ctx.branch_id,model='custom',config=config,metrics=metrics,target_transform_resolved='none' if config.target_transform=='auto' else config.target_transform,duration_seconds=duration,cache_hit=True,test_exposed=config.eval_mode=='cv5_and_test')
    result.artifact_ids=[store.add_artifact(ctx.experiment_id,ctx.branch_id,p.name,p,rid)['artifact_id'] for p in folder.iterdir()]
    store.execute('UPDATE runs SET status=?,result=? WHERE id=?',('completed',dumps(result.model_dump()),rid))
    return result
