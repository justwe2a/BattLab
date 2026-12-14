"""Sequential advisory reviews. Artifacts preserve all roles; recommendations never train."""
import json,time,math
from pathlib import Path
from .schemas import ReviewVerdict,ReviewOutput,Suggestion
from .bundle import build_dev_review_bundle,evidence_map
from ..schemas import ExperimentConfig,Plan
from ..storage import uid,dumps,now
from ..execution import checkpoint,emit
from ..llm import LLM, require_cloud_mode

ROLES=['数据与建模审查员','机理与反证官','评审主席']
PATCH_KEYS={'models','despike_capacity','target_transform','window','threshold_scope','threshold_objective','vehicle_aggregation'}


def proposal_base(bundle):
    # A generated-code run is not a registered baseline model. Reuse the branch's actual baseline.
    runs=list(bundle['runs'].values())
    return next((r['config'] for r in reversed(runs) if r['model']!='custom'),runs[-1]['config'])


def resolve_patch(config,suggestion):
    suggestion=Suggestion.model_validate(suggestion)
    patch=suggestion.suggested_patch
    if set(patch)-PATCH_KEYS:raise ValueError('建议只能修改模型、容量处理、观测窗、目标变换或训练 OOF 聚合/阈值策略')
    if patch.get('vehicle_aggregation')=='custom':raise ValueError('自定义聚合需明确代码方案，不能直接更改聚合配置')
    data={**config,**patch,'eval_mode':'cv5'}
    if data['dataset_id']!='MATR' and data.get('despike_capacity'):raise ValueError('容量去尖峰仅适用于 MATR')
    cfg=ExperimentConfig.model_validate(data)
    if 'custom' in cfg.models:raise ValueError('自定义模型改进请填 custom_request 并选择内置对照')
    if cfg.target_kind=='fault_presence' and any(m not in ('dummy','logistic_regression','xgboost','lightgbm','torch_mlp') for m in cfg.models):raise ValueError('分类模型不匹配')
    if cfg.target_kind!='fault_presence' and 'logistic_regression' in cfg.models:raise ValueError('回归任务不使用分类器')
    if cfg.target_kind!='total_life' and any(m in ('variance_linear','torch_cnn1d') for m in cfg.models):raise ValueError('模型与动态任务不匹配')
    return cfg


def compact_bundle(bundle,limit):
    view=json.loads(dumps(bundle));view.pop('failed_run_count',None);view.pop('scope_note',None)
    view['omitted_runs']=max(0,len(view['runs'])-3);view['runs']=dict(list(view['runs'].items())[-3:])
    card=view['data_card'];card['phenomena']=[x[:250] for x in card.get('phenomena',[])][:4]
    if card.get('audits'):card.pop('phenomena',None)
    for audit in card.get('audits',[]):
        audit['segments_per_vehicle']={k:v for k,v in audit.get('segments_per_vehicle',{}).items() if k in ('min','max','mean','50%')}
    for r in view['runs'].values():
        fault = r['config'].get('target_kind') == 'fault_presence'
        keys = {'dataset_id', 'target_kind', 'models'}
        if fault:
            keys.update(('ev_scope', 'threshold_scope', 'threshold_objective', 'vehicle_aggregation'))
        else:
            keys.update(('despike_capacity', 'target_transform', 'window', 'sampling_step', 'soh_horizon'))
        r['config'] = {k: v for k, v in r['config'].items() if k in keys}
        r['errors']=r['errors'][:1]
        if fault:r.pop('errors',None)
        def trim_metrics(m):
            return {k:({brand:trim_metrics(values) for brand,values in v.items()} if k=='by_brand' else v) for k,v in m.items() if k not in ('reasons','confusion_matrix','Recall','threshold') and v!={}}
        r['cv5_oof']=trim_metrics(r['cv5_oof'])
        if r.get('custom_code'):r['custom_code']={k:v[:limit]+('…[excerpt]' if len(v)>limit else '') for k,v in r['custom_code'].items() if k=='source'}
        if r.get('shap'):r['shap']={k:v[:3] if isinstance(v,list) else v for k,v in r['shap'].items()}
    view['mechanisms']=[{k:m[k] for k in ('id','feature','direction','chemistry','mechanism','boundary','status','source') if k in m} for m in view['mechanisms'][:1]]
    for m in view['mechanisms']:
        if isinstance(m.get('source'),dict):m['source']['excerpt']=m['source'].get('excerpt','')[:100]
    return view


def messages_for_review(bundle,role,prior):
    dataset = bundle['data_card']['dataset_id']
    target = proposal_base(bundle).get('target_kind', 'total_life')
    fault = target == 'fault_presence' or dataset == 'ev_zhang2023'
    if fault:
        metric = 'FNR'
        enums = {'models':['dummy','logistic_regression','xgboost','lightgbm'],
                 'threshold_scope':['shared','per_brand'],'threshold_objective':['f1','f2'],
                 'vehicle_aggregation':['q90','mean']}
        checklist = ('Audit vehicle-level grouping, brand and segment imbalance, shared vs per-brand '
                     'thresholds, temperature inversions, OOF threshold optimism, and weak labels. '
                     'A segment score and a vehicle aggregate have different meanings. ')
        challenge = '核查总体指标能否掩盖分品牌漏检，以及片段归因和车辆聚合尺度的差异。'
    else:
        metric = 'RMSE'
        enums = {'models':['dummy','ridge','xgboost','elasticnet','lightgbm'],
                 'target_transform':['auto','none','log_zscore']}
        checklist = 'Audit entity-level grouping, sample size and fold-local fitting. '
        challenge = '核查误差是否由少数实体、观察窗口或组合改动驱动。'
        if dataset == 'MATR':
            enums.update(despike_capacity=[True,False],window=['official_11_101','recorded_10_100'])
            checklist += ('Audit cell grouping, single-cycle spikes, +1 supplemented labels, observation '
                          'windows, small samples and imputation order. Despiking changes capacity '
                          'summaries only. ')
            if target in ('remaining_cycles','soh'):
                checklist += 'Check prediction horizon and that all features stop at the observation cycle. '
        else:
            checklist += 'Audit column mapping, units, missingness and entity-level preprocessing. '
    if any(run.get('custom_code') or run['model']=='custom' for run in bundle['runs'].values()):
        checklist += 'Check combined interventions, fold-local preprocessing in custom code and negative results. '

    schema={'summary':'Chinese conclusion','risks':[{'level':'high','description':'risk and boundaries','evidence_ids':[f'runs.<id>.cv5_oof.{metric}']}],
            'disagreements':[], 'next_experiments':[{'title':'branch','rationale':'why','suggested_patch':{},'custom_request':None}],
            'claims':[{'evidence_id':f'runs.<id>.cv5_oof.{metric}','value':0.0}]}
    instruction=('Battery development review, concise Chinese JSON. No tools or test results. '
      'A=verified CV; B=approved source; C=hypothesis. Cannot overrule validation or train. '
      +checklist+' Distinguish SHAP contribution from physical direction. Ground risks in exact JSON paths. '
      'Use mechanisms.0, never mechanisms.<id>. Put quoted numbers in claims with exact scalar paths and values. '
      'Suggest 1-3 branches using the enums below. Novel models or features go in custom_request. '
      'Schema:'+json.dumps(schema,separators=(',',':'))+'; patch enums:'+json.dumps(enums,separators=(',',':')))
    if role=='single_agent_critique':instruction+='你独立进行完整高质量系统复盘：先数据与模型审查，再主动找反证，最后综合优先级、分歧和改进方案。享有与三角色总计相同的输出预算。'
    elif role==ROLES[0]:instruction+='本轮重点：数据与建模审查。'
    elif role==ROLES[1]:instruction+='本轮重点：对前一审查主动找反证，不同意时说明依据。'+challenge
    else:instruction+='综合前两轮，保留真实分歧，给出可审计主席结论；不是多数投票。'
    if role in ROLES[:2]:
        instruction+=' STRICT brevity for 1500-token budget: summary <=60 Chinese characters; exactly 2 risks, each description <=70 Chinese characters and at most 2 evidence_ids; at most 2 numeric claims; one short next_experiment. Do not restate metric tables or list all numbers. Complete valid JSON before the token limit.'
    elif role==ROLES[-1]:
        instruction+=' Summary <=100 Chinese characters; at most 6 risks (each <=100 Chinese characters), at most 6 numeric claims. Cite paths rather than repeating every value. Complete valid JSON within 3000 tokens.'
    earlier=[{'role':r['role'],'summary':r['verdict']['summary'][:35],
      'risks':[{'description':x['description'][:30],'evidence_ids':x['evidence_ids'][:1]} for x in r['verdict']['risks'][:3]],
      'validation_errors':r.get('validation',{}).get('errors',[])[:2]} for r in prior]
    # Same compact evidence for every role and arm; only preceding opinions differ.
    view=compact_bundle(bundle,900)
    for prior_limit in (3,2,1,0):
        previous=[{**p,'risks':p['risks'][:prior_limit]} for p in earlier]
        messages=[{'role':'system','content':instruction},{'role':'user','content':json.dumps({'bundle':view,'previous_reviews':previous},ensure_ascii=False,separators=(',',':'))}]
        if len(dumps(messages).encode('utf-8'))<7900:return messages
    raise ValueError('开发证据过长，请选择较小的实验分支；未发送 API')


def validate_verdict(verdict,bundle):
    facts=evidence_map(bundle);bad=[]
    for risk in verdict.risks:
        for ref in risk.evidence_ids:
            if ref not in facts:bad.append('未知证据 '+ref)
    matched=0
    for claim in verdict.claims:
        value=facts.get(claim.evidence_id)
        if isinstance(value,(int,float)) and math.isclose(value,claim.value,rel_tol=1e-6,abs_tol=1e-9):matched+=1
        else:bad.append('数值与证据不一致 '+claim.evidence_id)
    cfg=proposal_base(bundle);valid=0
    for suggestion in verdict.next_experiments:
        try:resolve_patch(cfg,suggestion);valid+=1
        except ValueError as e:bad.append(str(e))
    return {'errors':bad,'numeric_matched':matched,'numeric_total':len(verdict.claims),'executable_suggestions':valid,'suggestions_total':len(verdict.next_experiments),'deterministic_override':False}


def run_review(registry,request,ctx,llm=None,arm='multi_expert_review',bundle=None,output_dir=None):
    store=registry.store;bid=request.branch_id or ctx.branch_id
    if llm is None:require_cloud_mode(store,ctx.experiment_id)
    from ..tools import Context
    ctx=Context(ctx.experiment_id,bid);store.scoped('branches',bid,ctx.experiment_id)
    folder=Path(output_dir) if output_dir else store.directory/ctx.experiment_id/bid/'reviews'/uid('review')
    folder.mkdir(parents=True,exist_ok=True)
    bundle=bundle or build_dev_review_bundle(registry,ctx,folder)
    (folder/'bundle.json').write_text(dumps(bundle),encoding='utf-8')
    client=llm or LLM(store)
    if getattr(client,'client',None) is not None:client.client=client.client.with_options(timeout=90,max_retries=1)
    roles=['single_agent_critique'] if arm=='single_agent_critique' else ROLES
    quotas=[6000] if len(roles)==1 else [1500,1500,3000]
    records=[];status='completed';error=None;start=time.perf_counter()
    initial={r['id'] for r in store.rows('SELECT id FROM llm_calls')}
    verdict=None;validation={}
    try:
        for index,(role,quota) in enumerate(zip(roles,quotas)):
            checkpoint()
            if time.perf_counter()-start>=240:raise ValueError('评审达到 240 秒预算')
            emit('expert_review',current=index+1,total=len(roles),role=role)
            messages=messages_for_review(bundle,role,records)
            response=client.call(ctx.experiment_id,messages,response_format={'type':'json_object'},temperature=.2,max_tokens=quota,review_only=True)
            with (folder/'requests.jsonl').open('a',encoding='utf-8') as stream:stream.write(dumps({'role':role,'messages':messages,'response':response.content})+'\n')
            checkpoint()
            if time.perf_counter()-start>240:raise ValueError('评审达到 240 秒预算；已保存原始响应')
            verdict=ReviewVerdict.model_validate_json(response.content)
            validation=validate_verdict(verdict,bundle)
            records.append({'role':role,'verdict':verdict.model_dump(),'validation':validation})
        if validation['errors']:status='needs_revision'
    except Exception as exc:
        from ..execution import Cancelled
        if isinstance(exc,Cancelled):raise
        status='failed';error=type(exc).__name__+': '+str(exc)
    usage=[r for r in store.rows('SELECT * FROM llm_calls') if r['id'] not in initial and r['experiment_id']==ctx.experiment_id]
    result={'review_id':'','status':status,'summary':verdict.summary if verdict else '评审未完成：'+str(error),
            'risks':[r.model_dump() for r in verdict.risks] if verdict else [],'disagreements':verdict.disagreements if verdict else [],
            'next_experiments':[s.model_dump() for s in verdict.next_experiments] if verdict else [],'roles':records,
            'test_data_excluded':True,'validation':{**validation,'error':error,'seconds':time.perf_counter()-start},'usage':usage}
    record=store.add_artifact(ctx.experiment_id,bid,'expert_review',folder/'review.json')
    result['review_id']=record['artifact_id'];(folder/'review.json').write_text(dumps(result),encoding='utf-8')
    return ReviewOutput.model_validate(result)


def get_reviews(store,eid,bid=None):
    rows=store.rows("SELECT id,path,branch_id FROM artifacts WHERE experiment_id=? AND kind='expert_review' ORDER BY created_at DESC",(eid,))
    return [json.loads(Path(r['path']).read_text(encoding='utf-8')) for r in rows if (not bid or r['branch_id']==bid) and Path(r['path']).exists()]


def suggestion_plan(agent,eid,review_id,index):
    from ..tools import Context
    row=agent.store.scoped('artifacts',review_id,eid)
    if row['kind']!='expert_review':raise ValueError('不是评审产物')
    result=json.loads(Path(row['path']).read_text(encoding='utf-8'))
    if result['status']!='completed':raise ValueError('评审尚未通过结构化证据核对')
    if not 0<=index<len(result['next_experiments']):raise ValueError('建议不存在')
    suggestion=Suggestion.model_validate(result['next_experiments'][index]);bundle=json.loads((Path(row['path']).parent/'bundle.json').read_text(encoding='utf-8'))
    cfg=resolve_patch(proposal_base(bundle),suggestion)
    # New experiment preserves every original historical experiment row and active branch.
    old=agent.store.get('experiments',eid)
    mode=old['mode'] if old['dataset_id'] in ('MATR','ev_zhang2023') else 'local'
    new=agent.create(__import__('battlab.schemas',fromlist=['CreateExperiment']).CreateExperiment(dataset_id=old['dataset_id'],title='评审建议 · '+suggestion.title,mode=mode))
    from ..schemas import BranchInput
    context=Context(new['id'],new['active_branch_id'])
    branch=agent.registry.branch(BranchInput(description=suggestion.title,parent_branch_id=context.branch_id),context)
    card=agent.registry.engine.datasets.card(cfg.dataset_id)
    plan=Plan(goal=suggestion.title+'：'+suggestion.rationale,config=cfg,dataset=card['name'],split=card['split'],custom_request=suggestion.custom_request,tier='standard',auto_review=False)
    agent.store.add_message(new['id'],branch.branch_id,'review_proposal',{'source_experiment':eid,'source_branch':row['branch_id'],'review_id':review_id,'suggestion_index':index})
    plan=agent.save_plan(new['id'],plan)
    return {'experiment_id':new['id'],'branch_id':branch.branch_id,'plan':plan.model_dump()}
