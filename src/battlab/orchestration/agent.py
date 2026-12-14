from contextvars import ContextVar
from ..execution import emit, checkpoint
_passive = ContextVar("readonly_chat", default=False)
"""Two interaction nodes: confirm a plan, then explore immutable results."""
import json
import re
import threading
from collections import defaultdict
from contextlib import contextmanager
from .. import schemas as s
from ..llm import LLM, available, require_cloud_mode
from ..storage import dumps
from ..tools import Registry,Context
from ..archive import requested_evaluations
from .evidence import conflicts
from .plan_constraints import (builtins_only, evaluation_mode, is_config_edit, models_are_fixed,
                               plan_goal, reference_plan, select_models, validate_models)
from .compact import compact,bounded
from .budget import budgeted,remaining,RetrievalProgress
from ..presentation import result_table,citations_for,without_generated_metric_tables,PLOTS,MODEL_NAMES,EVALUATIONS,WINDOWS,trajectory_timing

REVIEW = r'(?:专家评审|专家审查|expert review)'

def declines_review(text):
    return bool(re.search(
        r'(?:不|别|先别|无需|取消|关闭|禁用|跳过|禁止|暂缓|拒绝|no\b|without\b|skip\b|do not\b|don.t\b)'
        r'[^，,。；;！!?？\n]{0,15}' + REVIEW + '|' + REVIEW +
        r'[\s,，:：]*(?:现在|这次|暂时|先)?\s*(?:不(?:要|用|做|必|执行|启动|需要|开)|别|关闭|取消|禁用|跳过|off\b|skip\b|do not\b)', text,re.I))

def requests_review(text):
    """Only a direct request may start a paid review. A mention is not consent."""
    if declines_review(text) or re.search(r'什么是|是什么|什么意思|怎么|如何|为何|为什么|多少钱|收费|费用|历史|之前|上次|已有|只看|只查|what|how|previous',text,re.I):
        return False
    return bool(re.search(
        r'(?:^(?:请)?(?:帮我)?|发起|启动|执行|运行|开始|开启|进行|做|来|安排|run |start )'
        r'\s*(?:一次|一轮|一场|个|an? )?(?:深度|多)?' + REVIEW + r'(?:[，。！!、\s]|$)',
        text.strip(),re.I))

ARCHIVE_REQUEST = re.compile(r'之前|历史|上次|档案|已有(?:实验|结果|运行|成绩)|previous|history|earlier|archive',re.I)
NEW_GOAL = re.compile(r'新实验目标|新的?实验|换个目标|new experiment',re.I)

def is_learning_question(text):
    return bool(re.search(r'为什么|为何|什么是|是什么|什么意思|原理|含义|机理|文献|论文|术语|之前|历史|上次|讲解|讲讲|解释|\b(why|what|explain|literature|previous|history|mechanism|define|SHAP|PatchTST|Chronos|conformal|sklearn|PHMForge)\b',text,re.I))

def read_only_request(text):
    return bool(re.search(r'不(?:重新|再)?训练|不重跑|只分析|只比较|仅核对|do not (?:train|retrain)|without (?:training|retraining)',text,re.I))

def capacity_choice(text):
    """Only phrases about capacity preprocessing can change despiking."""
    choice=None
    for match in re.finditer(
        r'(?P<off>(?:不(?:要|用|再|需要)?|别|无需|禁止|关闭|关掉|取消|禁用)\s*'
        r'(?:做|开启|启用|进行|使用|用|加)?\s*(?:容量)?去尖峰|(?:保留|使用)原始容量|despike(?:_capacity)?\s*[=:]\s*false)'
        r'|去尖峰|despike(?:_capacity)?\s*[=:]\s*true', text, re.I):
        choice=match['off'] is None
    return choice

def observation_choice(text):
    if re.search(r'(?:不要|不允许|禁止|不)(?:读取|读|使用|暴露|提供)?\s*(?:原始|逐圈)[^，。；;\n]{0,8}(?:历史|序列|轨迹)|仅(?:使用|用).{0,10}(?:现有|缓存|协议)特征',text):return 'features'
    if re.search(r'(?:读取|使用|提供|修改|处理|构造|基于).{0,12}原始.{0,8}(?:序列|历史|逐圈|轨迹)|(?:序列|逐圈).{0,8}(?:预处理|特征)',text):return 'raw_history'
    return None

class PlanConflict(ValueError):pass

_locks=defaultdict(threading.RLock)

def adjust(config,text):
    """Small, explicit grammar for offline testing and CLI use, not a simulated LLM."""
    data=config.model_dump();lower=text.lower()
    selected=select_models(config.models,text)
    data['models']=selected or config.models
    if config.dataset_id=='ev_zhang2023':
        data['target_kind']='fault_presence'
        # The destination in "F2 → F1" or "mean 改回 q90" takes precedence.
        for key,choices in (
            ('threshold_scope', {'per_brand':'per_brand','分品牌阈值':'per_brand','shared':'shared','共享阈值':'shared'}),
            ('threshold_objective', {'f1':'f1','f2':'f2'}),
            ('vehicle_aggregation', {'q90':'q90','mean':'mean','均值聚合':'mean'}),
        ):
            matches=re.findall(r'(?<![a-z0-9])(?:'+'|'.join(choices)+r')(?![a-z0-9])',lower)
            if matches:data[key]=choices[matches[-1]]
        scopes=re.findall(r'brand2\s*\+\s*(?:brand)?3|brand[23]',lower)
        if scopes:data['ev_scope']='brand2+3' if '+' in scopes[-1] else scopes[-1]
    if 'rul' in lower or '剩余寿命' in text:data['target_kind']='remaining_cycles'
    if 'soh' in lower or '健康状态' in text:data['target_kind']='soh'
    if '总寿命' in text:data['target_kind']='total_life'
    step=re.search(r'(?:步长|每)\s*(\d+)\s*圈',text)
    horizon=re.search(r'(?:提前|未来|间隔)\s*(\d+)\s*圈',text)
    if step:data['sampling_step']=int(step[1])
    if horizon:data['soh_horizon']=int(horizon[1])
    if data['target_kind'] in ('remaining_cycles','soh'):
        if not selected:
            data['models']=[m for m in data['models'] if m not in ('variance_linear','torch_cnn1d')]
            if not data['models']:raise ValueError('当前模型仅适用于 MATR 总寿命，请为动态任务选择可用模型。')
        data['sampling_step']=data.get('sampling_step') or 100
        data['soh_horizon']=data.get('soh_horizon') or 50
    if 'recorded_10_100' in lower or '记录圈号' in text:data['window']='recorded_10_100'
    if 'official_11_101' in lower or '官方窗口' in text:data['window']='official_11_101'
    despike=capacity_choice(text)
    if despike is not None:data['despike_capacity']=despike
    data['eval_mode']=evaluation_mode(config.eval_mode,text)
    if re.search(r'目标(?:变换|值|寿命|标签)?(?:改为|用|使用|保持|恢复)?原尺度|不(?:做|使用)?目标变换',text):
        data['target_transform']='none'
    if 'ln(y)' in lower:data['target_transform']='log_zscore'
    for transform in re.findall(r'(?<![a-z0-9_])(?:log_zscore|none|auto)(?![a-z0-9_])',lower):
        data['target_transform']=transform
    return s.ExperimentConfig.model_validate(data)

def plan_card(plan):
    c=plan.config
    window=WINDOWS.get(c.window,c.window)
    treatment='使用表内特征' if c.window=='provided_features' else ('容量去尖峰' if c.despike_capacity else '原始容量')
    if c.target_kind in ('remaining_cycles','soh'):
        window=trajectory_timing(c.target_kind,c.sampling_step,c.soh_horizon)
    custom=(f'定制逻辑：{plan.custom_request}；内置模型作为对照。实体/车辆分组、无评估标签、CPU 隔离执行；最多 3 轮尝试，每轮最多 60 秒。\n' if plan.custom_request else '')
    if plan.custom_request:custom+='定制输入：'+('原始容量历史（仅观测时刻以前；自定义代码负责处理）' if plan.custom_observation_input=='raw_history' else '现有协议特征（保留方案预处理）')+'。\n'
    if c.target_kind=='fault_presence':
        return custom+f'实验方案（车辆级正常/异常检测）\n数据：{c.ev_scope}；品牌×标签车辆分层留出 {c.test_fraction:.0%}，种子 0，训练内最多五折。\n模型：{", ".join(MODEL_NAMES[m] for m in c.models)}；车辆聚合：{c.vehicle_aggregation}。\n阈值范围：{c.threshold_scope}；阈值仅在训练 OOF 车辆选择最大 {c.threshold_objective.upper()}（并列优先召回率，再较高阈值）；片段继承车辆标签，不代表发生时刻。\n确认后执行训练、独立重算与诊断绘图。'
    return (custom+'实验方案（'+{'total_life':'早期总寿命预测','remaining_cycles':'动态 RUL','soh':'未来 SOH 估计'}[c.target_kind]+'）\n'
        f'自定义代码：{plan.custom_request or "无"}；隔离执行，最多三次错误修复。\n目标：{plan.goal}\n数据：{plan.dataset}；划分：{plan.split}。\n'
        f'窗口：{window}；{treatment}\n'
        f'模型：{", ".join(MODEL_NAMES.get(m,m) for m in c.models)}；评估：五折交叉验证{"和留出测试" if c.eval_mode=="cv5_and_test" else ""}\n'+
        ('标准化和目标变换逐折拟合；指标以 SOH 比例独立重算。\n' if c.target_kind=='soh' else '标准化和目标变换逐折拟合；指标以圈数独立重算。\n')+
        ('auto 规则：variance_linear 使用 ln(y) + Z-score，其余原尺度。\n' if c.target_transform=='auto' else
         f'本次显式目标变换：{c.target_transform}。\n')+
        '按推荐方案执行，或直接说要修改什么。')

def render(name,result):
    """All quantitative statements come from validated tool output, never LLM prose."""
    if name=='profile_dataset':
        return f"**{result['dataset']}** · 训练实体 {result['train_cells']}，留出实体 {result['test_cells']}。\n\n"+'；'.join(result['phenomena'])+'。完整数据卡见右侧数据面板。'
    if name=='run_custom_code':
        return ('自定义代码执行完成。\n\n'+result_table(result['runs'])) if result['status']=='completed' else '自定义代码已停止：'+str(result['nodes'][-1].get('error','请查看调试日志'))
    if name=='run_experiment':
        return '**A 级 · 本次已核验实验数据**\n\n'+result_table(result['runs'])
    if name=='compare_runs' and result['rows'] and all(r['target_kind']=='fault_presence' for r in result['rows']):
        return result_table([dict(model=r['model'],config=r,metrics={r['evaluation']:r['metrics']}) for r in result['rows']])+'\n差异：'+', '.join(result['differences'])
    if name=='compare_runs':
        lines=['| 模型 | 观测窗 | 容量处理 | 评估 | RMSE | MAE | MAPE(%) |','|---|---|---|---|---:|---:|---:|']
        for r in result['rows']:
            m=r['metrics'];lines.append(f"| {MODEL_NAMES.get(r['model'],r['model'])} | {WINDOWS.get(r['window'],r['window'])} | {'去尖峰' if r['despike_capacity'] else '原始容量'} | {EVALUATIONS.get(r['evaluation'],r['evaluation'])} | {m['RMSE']:.3f} | {m['MAE']:.3f} | {m['MAPE_percent']:.3f} |")
        return '\n'.join(lines+['',result['note']])
    if name=='inspect_errors' and any(c.get('vehicle_id') for c in result['cells']):
        return '\n'.join(['| 车辆 | 诊断 | 风险分数 | 冻结阈值 |','|---|---|---:|---:|']+[f"| {c['vehicle_id']} | {c['error_type']} | {c['y_score']:.3f} | {c['threshold']:.3f} |" for c in result['cells']])+'\n片段只有继承标签，风险不是故障发生时间。'
    if name=='inspect_errors':
        return '\n'.join([f"A 级误差诊断：{EVALUATIONS.get(result['evaluation'],result['evaluation'])}",'',
            '| 电芯 | 参考寿命 | 预测寿命 | 误差（圈） |','|---|---:|---:|---:|']+
            [f"| {c['cell_id']} | {c['y_true']:.3f} | {c['y_pred']:.3f} | {c['error']:.3f} |" for c in result['cells']])
    if name=='plot_artifacts':
        lines=['已生成：'+PLOTS.get(a['kind'],a['kind'])+'。点击下方图表按钮查看。' for a in result['artifacts']]
        if 'early_detected_spikes' in result.get('diagnostics',{}):lines.append(f"观测窗内检测到 {len(result['diagnostics']['early_detected_spikes'])} 处孤立容量尖峰。")
        return '\n'.join(lines)
    if name=='create_branch':return f"已创建独立分支：{result['description']}。父分支结果完整保留。"
    if name=='query_archive':
        summary=result_table(result['runs']) if result['runs'] else '未找到符合条件且可核验的实验记录。'
        if result.get('missing'):summary+='\n\n未找到可核验的记录：'+'、'.join(result['missing'])+'。'
        if result.get('issues'):summary+='\n\n部分运行无法从预测文件复核，已从对比中排除。'
        return '**A 级 · 历史已核验实验数据**\n\n'+summary
    if name=='explain_run':
        return f"已完成 { {'exact_linear_interventional':'精确线性','TreeSHAP_interventional':'TreeSHAP','TreeSHAP_native_tree_path_dependent':'原生 TreeSHAP'}.get(result['method'],result['method']) } 归因；输出尺度：{result['output_scale']}。\n\n"+result['note']+'\n\n'+ '\n'.join(dict.fromkeys(m['message'] for m in result['mechanisms']))
    if name=='run_reliability':
        lines=['离线可靠性评估已落盘。',result['note']]
        if result['conformal']:
            lines+=['| 模型 | 目标覆盖 | 实测覆盖 | 平均宽度 |','|---|---:|---:|---:|']
            lines += [f"| {r['model']} | {r['target_coverage']:.0%} | {r['empirical_coverage']:.1%} | {r['mean_width']:.4g} |" for r in result['conformal']]
        return '\n\n'.join(lines[:2])+'\n\n'+'\n'.join(lines[2:])
    if name=='render_report':return f"已生成可追溯实验报告：[预览 HTML]({result['html_url']}&inline=true) · [下载 Markdown]({result['markdown_url']})"
    if name=='run_expert_review':return '开发期专家评审：'+result['summary']+'\n\n风险解释与建议属于 C 级推断；A 级 CV 数值与 B 级文献依据见右侧评审卡。建议须确认后才训练。'
    if name=='search_kb':return result['reason']
    if name=='lookup_term':return '\n'.join(f"**{t['zh']} / {t['en']} ({t['abbr']})**：{t['note']}" for t in result['matches']) or '术语库暂无精确匹配。'
    if name=='lookup_mechanism':return result['message']
    return json.dumps(result,ensure_ascii=False,indent=2)

class Agent:
    def __init__(self,store):
        self.store=store;self.registry=Registry(store,include_archive=True);self._llm=None

    def create(self,request):
        mode=request.mode
        if mode=='auto':mode='deepseek' if available() and request.dataset_id=='MATR' else 'local'
        if mode=='deepseek' and not available():raise ValueError('未配置 DEEPSEEK_API_KEY；可使用 local 模式')
        self.registry.engine.datasets.catalog_card(request.dataset_id)
        eid=self.store.create_experiment(request.title,mode)['id']
        self.store.execute('UPDATE experiments SET dataset_id=? WHERE id=?',(request.dataset_id,eid))
        return self.store.snapshot(eid)

    @property
    def llm(self):
        if self._llm is None:self._llm=LLM(self.store)
        return self._llm

    @contextmanager
    def phase(self,eid,bid,state,label):
        previous=self.store.get('experiments',eid)['state']
        if not _passive.get():self.store.execute('UPDATE experiments SET state=? WHERE id=?',(state,eid))
        self.store.add_message(eid,bid,'event',{'label':label,'status':'started'})
        try:
            yield
        except Exception:
            self.store.add_message(eid,bid,'event',{'label':label,'status':'failed'})
            raise
        else:self.store.add_message(eid,bid,'event',{'label':label,'status':'completed'})
        finally:
            if not _passive.get():self.store.execute('UPDATE experiments SET state=? WHERE id=?',(previous,eid))

    def tool(self,name,args,ctx,events,callback=None):
        emit('plotting' if name=='plot_artifacts' else 'tool_started', tool=name)
        sid=self.store.get('experiments',ctx.experiment_id)['dataset_id']
        if name in ('profile_dataset','plot_artifacts'):args={**args,'dataset_id':sid}
        if name=='run_experiment':args={**args,'config':{**args.get('config',{}),'dataset_id':sid}}
        previous=self.store.get('experiments',ctx.experiment_id)['state']
        if name=='run_custom_code':
            exp=self.store.get('experiments',ctx.experiment_id)
            if previous!='running' or not exp['pending_plan'] or not json.loads(exp['pending_plan']).get('custom_request'):raise ValueError('自定义代码需要先确认方案')
        if name=='run_experiment':
            if previous!='running':raise ValueError('请先确认实验方案')
            self.store.execute('UPDATE experiments SET state=? WHERE id=?',('running',ctx.experiment_id))
        event={'tool':name,'status':'started','arguments':args};events.append(event)
        self.store.add_message(ctx.experiment_id,ctx.branch_id,'event',event)
        if callback:callback(event)
        try:result=self.registry.call(name,args,ctx)
        except Exception as error:
            event={'tool':name,'status':'failed','error':str(error)};events.append(event)
            self.store.add_message(ctx.experiment_id,ctx.branch_id,'event',event)
            if callback:callback(event)
            if name=='run_experiment':self.store.execute('UPDATE experiments SET state=? WHERE id=?',('failed',ctx.experiment_id))
            raise
        if name=='run_experiment':self.store.execute('UPDATE experiments SET state=? WHERE id=?',(previous,ctx.experiment_id))
        start=1+sum(len(e.get('result',{}).get('citations',[])) for e in events)
        result['citations']=citations_for(name,result,start)
        self.store.add_message(ctx.experiment_id,ctx.branch_id,'tool',{'name':name,'result':result})
        event={'tool':name,'status':'completed','result':result};events.append(event)
        self.store.add_message(ctx.experiment_id,ctx.branch_id,'event',{'tool':name,'status':'completed'})
        if callback:callback(event)
        return result

    def recommend(self,eid,branch_id):
        """A button provides explicit intent. Only the regular confirmation can execute it."""
        from ..routing.service import RouteDecision
        with _locks[eid]:
            exp=self.store.get('experiments',eid)
            if (exp['active_branch_id']!=branch_id or exp['pending_plan']
                    or exp['state'] not in ('new','ready')
                    or self.store.rows("SELECT id FROM runs WHERE branch_id=? AND status='completed' LIMIT 1",(branch_id,))):
                raise PlanConflict('当前实验已变化，请刷新后查看方案或运行结果。')
            sid=exp['dataset_id']
            card=self.registry.engine.datasets.catalog_card(sid)
            if not card['available']:raise ValueError(card['unavailable_reason'])
            ev=sid=='ev_zhang2023'
            ancestor=reference_plan(self.store,eid,branch_id)
            config=s.ExperimentConfig(dataset_id=sid)
            if ev:
                config.models=['dummy','logistic_regression','xgboost','lightgbm']
                config.eval_mode='cv5_and_test'
            elif sid!='MATR':
                config.models=['dummy','ridge','xgboost']
            goal='建立车辆级故障检测基线' if ev else '建立总寿命五折交叉验证基线'
            if ancestor:
                config=ancestor.config
                goal='沿用父分支方案'
            task='fault_presence' if ev else 'cycle_life' if config.target_kind=='total_life' else config.target_kind
            route=RouteDecision(tier='standard',task_type=task,
                                route_source='rule_override',note='用户选择了推荐起点。')
            self.store.add_message(eid,branch_id,'user',{'content':goal})
            self.store.add_message(eid,branch_id,'route',route.model_dump())
            plan=ancestor or s.Plan(goal=goal,config=config,dataset=card['name'],split=card['split'])
            plan.dataset=card['name'];plan.split=card['split']
            saved=self.save_plan(eid,plan,summarize=True)
            prompt='已沿用父分支的实验配置。' if ancestor else '已根据当前数据准备好基线。'
            return self._output(Context(eid,branch_id),prompt+'可直接确认，或在方案卡里调整模型和评估范围。',[],saved)

    def _plan(self,eid,text,base=None):
        return self.save_plan(eid,self._draft(eid,text,base),summarize=True)

    def _draft(self,eid,text,base):
        exp=self.store.get('experiments',eid)
        if not base and not NEW_GOAL.search(text) and self.store.get('branches',exp['active_branch_id'])['parent_branch_id']:
            base=reference_plan(self.store,eid,exp['active_branch_id'])
        defaults=s.ExperimentConfig(dataset_id=exp['dataset_id'])
        route_rows=self.store.rows("SELECT payload FROM messages WHERE experiment_id=? AND branch_id=? AND role='route' ORDER BY rowid DESC LIMIT 1",(eid,exp['active_branch_id']))
        if not base and route_rows and exp['dataset_id']=='MATR':
            task=json.loads(route_rows[0]['payload'])['task_type']
            if task in ('cycle_life','remaining_cycles','soh'):defaults.target_kind={'cycle_life':'total_life'}.get(task,task)
        card=self.registry.engine.datasets.card(exp['dataset_id'])
        if exp['dataset_id']=='ev_zhang2023':
            defaults.target_kind='fault_presence';defaults.models=['logistic_regression','xgboost','lightgbm'];defaults.window='provided_features';defaults.target_transform='none'
        elif exp['dataset_id']!='MATR':defaults.models=['dummy','ridge','xgboost'];defaults.observation_n=card['config']['observation_n']
        prior=base.config if base else defaults
        config=adjust(prior,text)
        if 'custom' in config.models:
            validate_models(config)
        # An explicit opt-out with a concrete edit needs no paid planner.
        local_edit = base is not None and declines_review(text) and is_config_edit(text)
        if exp['mode']=='deepseek' and not local_edit:
            with self.phase(eid,exp['active_branch_id'],'planning','正在拟定实验方案…'):
                message=self.llm.call(eid,[{'role':'system','content':
                'EV ev_zhang2023 仅支持 fault_presence；模型 logistic_regression/xgboost/lightgbm/dummy/torch_mlp；车辆聚合 q90 或 mean，threshold_objective 为 f1 或 f2，threshold_scope 默认 shared、可选 per_brand（训练OOF分品牌阈值）；ev_scope 默认 brand2+3（149辆），也支持 brand2/brand3；保持默认品牌×标签车辆分层，禁止容量去尖峰。把实验需求转换为 JSON 方案。GPU 模型 torch_mlp 支持所有任务，torch_cnn1d 仅 MATR 总寿命。用户要求自定义代码时将要求填入 custom_request，config.models 只放内置对照模型。支持 MATR 总寿命、动态 RUL remaining_cycles、未来 SOH soh。多时刻不支持 variance_linear；采样步长默认100圈，SOH预测提前50圈，使用用户已确认默认值；明确要求时可修改。保持未要求修改的配置。'
                'custom_observation_input 默认 features（现有协议特征），仅用户明确要求修改原始历史容量序列的预处理或特征时设 raw_history。不要擅自增加原始历史特征。'
                '默认 cv5；只有明确要求才添加测试。保留原始容量仅表示 despike_capacity=false，绝不表示关闭目标变换。'
                'target_transform 默认 auto；除非明确要求改变目标变换，必须保留当前值。不要执行工具。JSON schema: '+dumps(s.Plan.model_json_schema())},
                {'role':'user','content':dumps({'request':text,'current':base.model_dump() if base else None,'defaults':config.model_dump()})}],
                response_format={'type':'json_object'})
            plan=s.Plan.model_validate_json(message.content)
            # Capacity preprocessing and label transformation are independent controls.
            if not any(word in text.lower() for word in ('目标变换','target_transform','log_zscore','ln(y)','原尺度','none','auto')):
                plan.config.target_transform=config.target_transform
            # The planner may propose a model for an open-ended request. It may
            # not expand the data scope or replace a user's chosen models.
            plan.config.eval_mode=config.eval_mode
            if models_are_fixed(text, editing=base is not None):
                plan.config.models=config.models
            if base:
                # A planner may suggest algorithms for an open-ended change, but
                # must not reset inherited protocol choices to its own defaults.
                config.models=plan.config.models
                plan.config=config
        else:plan=s.Plan(goal=text,config=config)
        plan.base_config=base.base_config if base else None
        plan.retry_of=base.retry_of if base else None
        if base:
            plan.custom_request=base.custom_request
            plan.custom_observation_input=base.custom_observation_input
        keep_custom=plan.custom_request and re.search(
            r'(?:保留|沿用|维持).{0,8}(?:自定义|定制|代码)|(?:自定义|定制|代码).{0,8}不变',text)
        if not keep_custom and re.search(r'自定义|RandomForest|写.*代码|custom',text,re.I):
            plan.custom_request=text
        observation=observation_choice(text)
        if observation is not None:plan.custom_observation_input=observation
        if builtins_only(text):
            plan.custom_request=None
            plan.custom_observation_input='features'
        despike=capacity_choice(text)
        if despike is not None or base:
            plan.config.despike_capacity=config.despike_capacity
        plan.config.models=[m for m in plan.config.models if m!='custom'] or [m for m in config.models if m!='custom']
        plan.config.dataset_id=exp['dataset_id'];plan.dataset=card['name'];plan.split=card['split']
        plan.tier=base.tier if base else (json.loads(route_rows[0]['payload']).get('tier','standard') if route_rows else 'standard')
        if re.search(r'深度档|deep\s*档',text,re.I):plan.tier='deep'
        plan.auto_review=(base.auto_review if base else plan.tier=='deep') and not declines_review(text)
        return plan

    @staticmethod
    def _check_import(card,config):
        if card['table_type']=='ev_segments':return
        if config.target_kind!='total_life':
            raise ValueError('导入表目前支持总寿命预测。动态 RUL 和未来 SOH 需要切换到 MATR 完整轨迹。')
        if card['table_type']=='feature_table' and config.despike_capacity:
            raise ValueError('特征表没有逐圈容量，无法去尖峰。请改用循环容量摘要表，或保留现有特征。')
        if config.despike_capacity and not card['config'].get('nominal_capacity_ah'):
            raise ValueError('去尖峰需要额定容量。请重新导入循环摘要表并填写额定容量，或保留原始容量。')

    def _prepare_plan(self,exp,plan):
        if plan.config.dataset_id!=exp['dataset_id']:raise ValueError('方案与当前数据集不匹配。')
        plan.auto_review=plan.auto_review and exp['mode']=='deepseek'
        if exp['dataset_id']=='ev_zhang2023':
            if plan.config.target_kind in ('soh','remaining_cycles'):raise ValueError('EV 数据仅支持车辆级故障检测。')
            if plan.config.despike_capacity or plan.config.target_transform=='log_zscore':
                raise ValueError('EV 分类不支持容量去尖峰或对数目标变换。')
            if plan.config.vehicle_aggregation=='custom':raise ValueError('定制聚合须在定制代码中实现，请为对照模型选择 q90 或 mean。')
            plan.config.target_kind='fault_presence'
        elif plan.config.target_kind=='fault_presence':
            raise ValueError('车辆级故障检测需要切换到 EV 数据集。')
        validate_models(plan.config)
        if exp['dataset_id']!='MATR':
            card=self.registry.engine.datasets.card(exp['dataset_id'])
            self._check_import(card,plan.config)
            if plan.custom_request and plan.custom_observation_input=='raw_history' and card['table_type']!='cycle_summary':
                raise ValueError('当前数据没有逐圈容量历史，请使用已有特征，或切换至 MATR 或循环摘要表。')
            plan.config.window='provided_features' if card['table_type']=='feature_table' else 'early_n'
            plan.config.observation_n=None if card['table_type']=='feature_table' else plan.config.observation_n or card['config']['observation_n']
        if plan.config.target_kind=='fault_presence':plan.config.window='provided_features';plan.config.despike_capacity=False;plan.config.target_transform='none'
        elif plan.config.target_kind!='total_life':
            if not plan.config.sampling_step:raise ValueError('请指定动态任务的采样步长。')
            if plan.config.target_kind=='soh' and not plan.config.soh_horizon:raise ValueError('请指定 SOH 的预测提前间隔。')
            plan.config.window='history_to_t'
        elif plan.config.window=='history_to_t':plan.config.window='official_11_101'
        elif exp['dataset_id']=='MATR' and plan.config.window not in ('official_11_101','recorded_10_100'):
            raise ValueError('MATR 总寿命预测需要官方或记录圈号窗口。')

    def save_plan(self,eid,plan,*,summarize=False):
        exp=self.store.get('experiments',eid)
        self._prepare_plan(exp,plan)
        return self._store_plan(exp,plan,summarize)

    def _store_plan(self,exp,plan,summarize):
        eid=exp['id']
        if summarize:plan.goal=plan_goal(plan)
        plan.version=exp['plan_version']+1;plan.branch_id=exp['active_branch_id']
        self.store.execute('UPDATE experiments SET plan_version=? WHERE id=?',(plan.version,eid))
        self.store.execute('UPDATE experiments SET state=?,pending_plan=? WHERE id=?',('awaiting_confirmation',dumps(plan.model_dump()),eid))
        self.store.add_message(eid,plan.branch_id,'plan',plan.model_dump())
        return plan

    def update_plan(self,eid,request):
        with _locks[eid]:
            exp=self.store.get('experiments',eid)
            if not exp['pending_plan']:raise PlanConflict('方案已执行或已失效，请刷新')
            plan=s.Plan.model_validate_json(exp['pending_plan'])
            if plan.branch_id!=request.branch_id or plan.version!=request.plan_version:raise PlanConflict('方案版本已过期，请刷新')
            if request.config.dataset_id!=exp['dataset_id']:raise ValueError('更换数据集请创建新实验')
            plan.config=request.config
            if request.auto_review is not None:plan.auto_review=request.auto_review and plan.tier!='quick'
            return self.save_plan(eid,plan,summarize=True)

    def _output(self,ctx,message,events,plan=None):
        state=self.store.get('experiments',ctx.experiment_id)['state']
        if isinstance(message,s.Plan):
            plan=message
            message=plan_card(plan)
        citations=[c for e in events for c in e.get('result',{}).get('citations',[])]
        charts=[{'artifact_id':a['artifact_id'],'title':PLOTS.get(a['kind'],a['kind'])} for e in events if e.get('tool') in ('plot_artifacts','explain_run','run_reliability') for a in e.get('result',{}).get('artifacts',[]) if a.get('path','').endswith('.png')]
        valid={c['id'] for c in citations}
        message=re.sub(r'\[(\d+)\]',lambda m:m[0] if m[1] in valid else '',message)
        route_rows=self.store.rows("SELECT payload FROM messages WHERE experiment_id=? AND branch_id=? AND role='route' ORDER BY rowid DESC LIMIT 1",(ctx.experiment_id,ctx.branch_id))
        route=json.loads(route_rows[0]['payload']) if route_rows else None
        output=s.ChatOutput(state=state,branch_id=ctx.branch_id,message=message,plan=plan,events=events,citations=citations,charts=charts,routing=route)
        self.store.add_message(ctx.experiment_id,ctx.branch_id,'assistant',{'content':message,'citations':citations,'charts':charts,'routing':route,'metric_runs':[r for e in events if e.get('status')=='completed' for r in e.get('result',{}).get('runs',[])]})
        return output

    def _context(self,eid,bid=None):
        exp=self.store.get('experiments',eid)
        if bid:
            self.store.scoped('branches',bid,eid)
            if bid!=exp['active_branch_id']:
                if exp['state']=='running':raise ValueError('运行中请等待完成后切换分支')
                from ..tasks import retry_source
                source=retry_source(self.store,eid,bid)
                history=self.store.rows("SELECT role,payload FROM messages WHERE experiment_id=? AND branch_id=? AND role IN ('plan','confirmation','plan_cancelled','plan_failed') ORDER BY rowid DESC LIMIT 1",(eid,bid))
                pending=None
                if source:
                    state=source[0]['status']
                elif (history and history[0]['role']=='plan' and
                      {'version','config'} <= json.loads(history[0]['payload']).keys()):
                    # Older direct runs also used "plan" for goal-only notes.
                    state,pending='awaiting_confirmation',history[0]['payload']
                elif history and history[0]['role']=='plan_failed':
                    state='failed'
                else:
                    completed=self.store.rows("SELECT id FROM runs WHERE experiment_id=? AND branch_id=? AND status='completed' LIMIT 1",(eid,bid))
                    state='ready' if completed else 'new'
                self.store.execute('UPDATE experiments SET active_branch_id=?,state=?,pending_plan=? WHERE id=?',(bid,state,pending,eid))
        return Context(eid,bid or exp['active_branch_id'])

    def _execute(self,ctx,config,events,callback,custom_request=None,custom_observation_input='features'):
        result=self.tool('run_experiment',{'config':config.model_dump()},ctx,events,callback)
        custom=None
        if custom_request:
            custom=self.tool('run_custom_code',{'request':custom_request,'config':config.model_dump(),'observation_input':custom_observation_input},ctx,events,callback)
            result={'runs':result['runs']+custom['runs']}
        ids=[r['run_id'] for r in result['runs']]
        plot=self.tool('plot_artifacts',{'kind':'roc_pr_curve' if config.target_kind=='fault_presence' else 'model_comparison','run_ids':ids},ctx,events,callback)
        scatter=self.tool('plot_artifacts',{'kind':'confusion_matrix' if config.target_kind=='fault_presence' else 'pred_vs_true','run_ids':ids},ctx,events,callback)
        return '\n\n'.join([render('run_experiment',result),render('plot_artifacts',plot),render('plot_artifacts',scatter)]+([render('run_custom_code',custom)] if custom and custom['status']!='completed' else []))

    @budgeted
    def confirm(self,eid,modifications='',callback=None,branch_id=None,plan_version=None):
        with _locks[eid]:
            exp=self.store.get('experiments',eid);ctx=self._context(eid);events=[]
            if branch_id is not None and branch_id!=ctx.branch_id:raise PlanConflict('当前分支已改变，请刷新方案')
            if plan_version is not None:
                if exp['pending_plan'] and json.loads(exp['pending_plan'])['version']!=plan_version:raise PlanConflict('方案版本已过期，请刷新')
                records=self.store.rows("SELECT payload FROM messages WHERE experiment_id=? AND branch_id=? AND role='confirmation' ORDER BY rowid DESC",(eid,ctx.branch_id))
                if records:
                    prior=json.loads(records[0]['payload'])
                    if prior['plan_version']==plan_version:return s.ChatOutput.model_validate(prior['response'])
                if not exp['pending_plan']:raise PlanConflict('方案版本已失效')
            if exp['state']!='awaiting_confirmation' or not exp['pending_plan']:raise ValueError('当前没有待确认方案')
            from ..tasks import retry_source
            if retry_source(self.store,eid,ctx.branch_id):
                raise PlanConflict('该方案已有终止记录，请点击修改后重试。')
            plan=s.Plan.model_validate_json(exp['pending_plan'])
            request_version=plan.version
            if modifications:plan=self._plan(eid,modifications,plan)
            if plan.custom_request:require_cloud_mode(self.store,eid)
            self.store.add_message(eid,ctx.branch_id,'user',{'content':'确认执行 '+modifications})
            self.store.add_message(eid,ctx.branch_id,'event',{'stage':'user_confirmed','plan_version':request_version,'executed_plan_version':plan.version})
            self.store.execute('UPDATE experiments SET state=? WHERE id=?',('running',eid))
            try:
                text=self._execute(ctx,plan.config,events,callback,plan.custom_request,plan.custom_observation_input)
                self.store.execute('UPDATE experiments SET state=?,pending_plan=NULL WHERE id=?',('ready',eid))
                if exp['mode']=='deepseek':text+='\n\n'+self._live(ctx,'请解释刚完成的实验，必要时诊断误差。',events,callback,read_only=True)
                else:text+='\n\n'+self.explanation(plan.config,events)
                if exp['mode']=='deepseek' and plan.auto_review and plan.tier!='quick' and not any(e.get('tool')=='run_custom_code' and e.get('result',{}).get('status') not in (None,'completed') for e in events):
                    result=self.tool('run_expert_review',{},ctx,events,callback)
                    text+='\n\n开发期专家评审：'+result['summary']
            except Exception as exc:
                self.store.execute("UPDATE experiments SET state='failed',pending_plan=NULL WHERE id=?",(eid,))
                self.store.add_message(eid,ctx.branch_id,'plan_failed',{'plan_version':plan.version,'error':str(exc)})
                raise
            output=self._output(ctx,text,events)
            self.store.add_message(eid,ctx.branch_id,'confirmation',{'plan_version':request_version,'executed_plan_version':plan.version,'response':output.model_dump()})
            return output

    @staticmethod
    def explanation(config=None,events=()):
        if config and config.target_kind=='fault_presence':
            return '车辆风险为异常关联评分，标签仅车辆级；可分析漏检/误报或新建聚合策略分支。'
        if config and config.window=='provided_features':
            runs=[r for e in events if e.get('tool')=='run_experiment'
                  for r in e.get('result',{}).get('runs',[]) if 'cv5_oof' in r['metrics']]
            result=''
            if runs:
                best=min(runs,key=lambda r:r['metrics']['cv5_oof']['MAE'])
                result=(f"本次五折验证中，{MODEL_NAMES.get(best['model'],best['model'])} 的平均绝对误差最小"
                        f"（{best['metrics']['cv5_oof']['MAE']:.3f} 圈）。" if len(runs)>1 else
                        f"本次五折验证的平均绝对误差为 {best['metrics']['cv5_oof']['MAE']:.3f} 圈。")
            tip='可先查看误差最大的样本。'
            if any(r['model'] in ('ridge','elasticnet','xgboost','lightgbm') for r in runs):
                tip+='选中使用特征的模型后，还可选择实测列评估噪声影响。'
            return result+'这份表只有逐个实体的特征，无法还原逐圈容量变化。'+tip
        return ('解读：Ridge 使用容量统计特征，孤立容量尖峰可能使线性预测明显偏离；'
                '树模型对异常值的响应不同，但小样本下对训练范围外寿命的外推能力有限。'
                '这些是机制解释，具体原因需结合误差电芯与曲线判断。可继续要求诊断误差、画曲线或建立去尖峰分支。')

    def _capability_reply(self,ctx,text,route,events,callback=None):
        history=bool(re.search(r'历史|档案|记录|之前|保存|history|archive|previous',text,re.I))
        capability=bool(re.search(r'BMS|实时.{0,6}(?:硬件|设备|充放电)|故障严重度|故障类型|严重程度分级',text,re.I))
        from .boundaries import scientific_boundary
        science=scientific_boundary(text)
        unsupported=route.unsupported or (route.tier=='quick' and history and capability)
        if not unsupported and not science:return None
        note='当前仅支持离线寿命/SOH与车辆级正常异常检测；不支持实时 BMS/充放电设备控制，也不能在没有真值时判定故障严重度或故障类型。' if unsupported else ''
        if science:note+='\n'+science
        if history:
            note=render('query_archive',self._archive(ctx,text,events,callback))+'\n\n'+note
        return note

    @budgeted
    def readonly_chat(self,eid,request):
        # Independent read-only path: never waits for the confirm/experiment lock.
        exp=self.store.get('experiments',eid);bid=request.branch_id or exp['active_branch_id']
        self.store.scoped('branches',bid,eid);ctx=Context(eid,bid);events=[]
        self.store.add_message(eid,bid,'user',{'content':request.message})
        from ..routing.service import ROUTER
        mode='local' if re.search(REVIEW,request.message,re.I) else exp['mode']
        route=ROUTER.route(request.message,mode,self.store,eid)
        self.store.add_message(eid,bid,'route',route.model_dump())
        boundary=self._capability_reply(ctx,request.message,route,events)
        if boundary is not None:return self._output(ctx,boundary,events)
        if route.tier!='quick':return self._output(ctx,'实验正在后台运行。现在可以查术语、文献、历史结果或讨论概念；修改实验请先停止运行或等待完成。',events)
        token=_passive.set(True)
        try:
            text=self._learning(ctx,request.message,events,None,mode) if route.task_type=='qa_knowledge' or ARCHIVE_REQUEST.search(request.message) else self._live(ctx,request.message,events,None,read_only=True) if mode=='deepseek' else self._local(ctx,request.message,events,None,read_only=True)
            return self._output(ctx,text,events)
        finally:_passive.reset(token)

    def _selected_analysis(self,eid,request,callback):
        """Resolve a workbench shortcut against exactly one run and one evaluation."""
        from ..routing.service import RouteDecision
        exp=self.store.get('experiments',eid)
        ctx=Context(eid,exp['active_branch_id'])
        if request.branch_id and request.branch_id!=ctx.branch_id:
            raise PlanConflict('分支已切换，请重新选择分析对象。')
        split=request.analysis_evaluation
        if not split or not request.analysis_run_id:
            raise ValueError('请同时选择运行和评估集。')
        row,run=self.registry.get_run(request.analysis_run_id,ctx)
        if row['branch_id']!=ctx.branch_id or split not in run.metrics:
            raise ValueError('所选运行不属于当前分支或没有该评估集。')
        self.store.add_message(eid,ctx.branch_id,'user',{'content':request.message,'run_id':run.run_id,'evaluation':split})
        events=[]
        explain=bool(re.search(r'shap|归因',request.message,re.I)) and not read_only_request(request.message)
        route=RouteDecision(tier='standard' if explain else 'quick',task_type='comparison_analysis',
            readonly=not explain,route_source='rule_override',note='使用工作台选定的运行及评估集。')
        self.store.add_message(eid,ctx.branch_id,'route',route.model_dump())
        args={'run_id':run.run_id,'evaluation':split}
        answer=[f"**{MODEL_NAMES[run.model]} · {EVALUATIONS[split]}**"]
        if explain:
            if run.config.target_kind=='fault_presence':
                diagnosis=self.tool('inspect_errors',args,ctx,events,callback)
                if diagnosis['cells']:args['vehicle_id']=diagnosis['cells'][0]['vehicle_id']
            result=self.tool('explain_run',args,ctx,events,callback)
            answer.append(render('explain_run',result))
        else:
            data=run.model_dump(mode='json')
            data['metrics']={split:data['metrics'][split]}
            answer.append(result_table([data]))
            result=self.tool('search_kb',{'query':request.message,'top_k':4,'scope':'auto'},ctx,events,callback)
            answer.append(render('search_kb',result))
        if exp['mode']=='deepseek':
            answer.append(self._live(ctx,request.message,events,callback,read_only=True,focus=(run.run_id,split)))
        else:
            answer.extend(f"**{c['grade']} 级 · {c['title']}** [{c['id']}]\n\n{c['excerpt'][:650]}" for c in result['citations'][:3])
        return self._output(ctx,'\n\n'.join(answer),events)

    @budgeted
    def chat(self,eid,request,callback=None):
        with _locks[eid]:
            if request.analysis_run_id or request.analysis_evaluation:
                return self._selected_analysis(eid,request,callback)
            ctx=self._context(eid,request.branch_id);exp=self.store.get('experiments',eid);events=[]
            self.store.add_message(eid,ctx.branch_id,'user',{'content':request.message})
            from ..routing.service import ROUTER
            from ..routing.rules import explicit_readonly
            text=request.message
            review_mentioned=bool(re.search(REVIEW,text,re.I))
            readonly=explicit_readonly(text) or read_only_request(text)
            review_action=review_mentioned and not readonly and requests_review(text)
            lookup_only=review_mentioned and bool(re.search(r'历史|之前|上次|只[看查]|仅[看查]|只读|previous|history',text,re.I))
            explicit_task=None
            # Compact model/config commands are supported by the existing CLI.
            configuration=bool(re.search(r'^(?:请)?(?:帮我)?(?:运行|使用|用|训练)?\s*(?:dummy|ridge|variance_linear|elasticnet|xgboost|lightgbm|torch_mlp|torch_cnn1d|logistic_regression)(?![a-z0-9_])|新实验目标|新建.*分支|重跑|运行\s+(?:dummy|ridge|xgboost)',text,re.I))
            new_branch=not readonly and bool(re.search(r'(?:新建|创建|建立|新开|建个|另开|(?<!最)新).{0,30}分支|(?:create|new).{0,30}branch',text,re.I))
            edit_config=not readonly and not is_learning_question(text) and is_config_edit(text)
            configuration=configuration or new_branch or edit_config
            if declines_review(text) and not readonly and re.search(r'建模|跑一|训练|寿命预测|预测.{0,12}(?:RUL|SOH)|定制|自定义',text,re.I):
                configuration=True
            editing=bool(exp['pending_plan']) and not is_learning_question(text) and not explicit_readonly(text)
            plotting=bool(self._runs(ctx)) and bool(re.search(r'^(?:请|帮我)?画|生成.*(?:图表|曲线|散点图)',text))
            base=s.Plan.model_validate_json(exp['pending_plan']) if exp['pending_plan'] else None
            if not base and configuration and not readonly and not NEW_GOAL.search(text):
                base=reference_plan(self.store,eid,ctx.branch_id)
            if configuration or editing or plotting:
                prior=base.config if base else s.ExperimentConfig(dataset_id=exp['dataset_id'])
                task=adjust(prior,text).target_kind
                explicit_task='fault_presence' if exp['dataset_id']=='ev_zhang2023' else 'cycle_life' if task=='total_life' else task
            # A review opt-out or status question never needs a paid routing fallback.
            route=ROUTER.route(text,'local' if review_mentioned else exp['mode'],self.store,eid,explicit_task=explicit_task)
            self.store.add_message(eid,ctx.branch_id,'route',route.model_dump())
            boundary=self._capability_reply(ctx,text,route,events,callback)
            if boundary is not None:return self._output(ctx,boundary,events)
            if lookup_only or (review_mentioned and readonly):
                pending=None
                if exp['pending_plan'] and declines_review(text):
                    base=s.Plan.model_validate_json(exp['pending_plan'])
                    if base.auto_review:
                        base.auto_review=False
                        pending=self.save_plan(eid,base)
                if ARCHIVE_REQUEST.search(text):
                    answer=self._learning(ctx,text,events,callback,'local')
                else:
                    ids=[r['id'] for r in self._runs(ctx) if r['branch_id']==ctx.branch_id]
                    answer=render('compare_runs',self.tool('compare_runs',{'run_ids':ids},ctx,events,callback)) if ids else '本分支暂无已完成的运行。'
                if pending:answer='已关闭待确认方案的自动评审。\n\n'+answer
                return self._output(ctx,answer,events,pending)
            if review_action:
                if exp['mode']!='deepseek':
                    return self._output(ctx,'本地模式不会发起付费评审。需要时请主动切换到 DeepSeek 深度解读，再发起评审。',events)
                if not available():return self._output(ctx,'专家评审需要配置 DeepSeek API Key。',events)
                result=self.tool('run_expert_review',{},ctx,events,callback)
                return self._output(ctx,'开发期专家评审：'+result['summary'],events)
            if review_mentioned and declines_review(text) and not configuration:
                if exp['pending_plan']:
                    base=s.Plan.model_validate_json(exp['pending_plan'])
                    base.auto_review=False
                    base.config=adjust(base.config,text)
                    plan=self.save_plan(eid,base,summarize=True)
                    return self._output(ctx,plan_card(plan),events,plan)
                return self._output(ctx,'未启动专家评审，已有实验保持不变。',events)
            if review_mentioned and not configuration:
                return self._output(ctx,'专家评审用开发期交叉验证证据做三轮 DeepSeek 分析，会产生 API 费用。请在深度解读模式明确发起，本次未启动。',events)
            if (route.needs_clarification and not route.unsupported and ARCHIVE_REQUEST.search(text)
                    and re.search(r'查|看|成绩|结果|指标|多少|档案|compare|results?',text,re.I)
                    and not re.search(r'新建|创建|训练|重跑|建模|历史(?:容量|轨迹|序列)',text)):
                return self._output(ctx,self._learning(ctx,text,events,callback,exp['mode']),events)
            if route.unsupported or route.needs_clarification:return self._output(ctx,route.note,events)
            if route.tier!='quick' and not exp['pending_plan'] and not self._runs(ctx):
                card=self.registry.engine.datasets.catalog_card(exp['dataset_id'])
                if not card['available']:return self._output(ctx,card['unavailable_reason'],events)
            if re.search(r'生成.*报告|导出.*报告|export.*report',request.message,re.I):
                result=self.tool('render_report',{},ctx,events,callback)
                return self._output(ctx,render('render_report',result),events)
            if re.search(r'取消.*方案|cancel.*plan',request.message,re.I) and exp['pending_plan']:
                self.store.execute('UPDATE experiments SET pending_plan=NULL,state=? WHERE id=?',('ready' if self._runs(ctx) else 'new',eid))
                self.store.add_message(eid,ctx.branch_id,'plan_cancelled',{'reason':request.message})
            from ..evolution.runtime import knowledge_redirect
            if knowledge_redirect(self.store,eid,text,route,bool(self._runs(ctx))):
                result=self.tool('search_kb',{'query':text,'top_k':4,'scope':'auto'},ctx,events,callback)
                answer=render('search_kb',result)
                if exp['mode']=='deepseek':answer+='\n\n'+self._live(ctx,text,events,callback,read_only=True)
                return self._output(ctx,answer,events)
            if route.tier=='quick':
                if route.task_type=='qa_knowledge' or ARCHIVE_REQUEST.search(request.message):text=self._learning(ctx,request.message,events,callback,exp['mode'])
                elif self._runs(ctx):text=self._live(ctx,request.message,events,callback,read_only=True) if exp['mode']=='deepseek' else self._local(ctx,request.message,events,callback,read_only=True)
                else:text='当前实验尚无已保存运行；可以选择历史实验查看，或明确提出新的实验目标。'
                return self._output(ctx,text,events)
            if new_branch:
                plan=self._branch_plan(ctx,request.message,events,callback,base)
                return self._output(ctx,plan_card(plan),events,plan)
            if re.search(r'自定义|RandomForest|写.*代码',request.message,re.I):
                plan=self._plan(eid,request.message,base)
                return self._output(ctx,plan_card(plan),events,plan)
            analysis_request=bool(re.search(r'shap|归因|可靠性|鲁棒|噪声|预测区间',request.message,re.I)) and bool(self._runs(ctx))
            if analysis_request:
                text=self._live(ctx,request.message,events,callback) if exp['mode']=='deepseek' else self._local(ctx,request.message,events,callback)
                return self._output(ctx,text,events)
            concept=bool(re.match(r'\s*(?:请问|请)?\s*(?:为什么|为何|什么是|解释|讲解|讲讲|what\b|why\b|explain\b)',request.message,re.I))
            modeling=not readonly and not plotting and not concept and route.tier in ('standard','deep') and route.task_type in ('cycle_life','remaining_cycles','soh','fault_presence')
            if not modeling and (is_learning_question(request.message) or self.registry.knowledge.lookup_term(request.message.strip('？? 。'))['matches']):
                text=self._learning(ctx,request.message,events,callback,exp['mode'])
                return self._output(ctx,text,events)
            if modeling or exp['state'] in ('new','awaiting_confirmation') or any(w in request.message for w in ('新实验目标','新实验','新的实验','换个目标')):
                plan=self._plan(eid,request.message,base)
                return self._output(ctx,plan_card(plan),events,plan)
            if exp['state']=='running':raise ValueError('实验正在运行，请等待本次执行结束')
            text=self._live(ctx,request.message,events,callback) if exp['mode']=='deepseek' else self._local(ctx,request.message,events,callback)
            return self._output(ctx,text,events)

    def branch(self,eid,request):
        with _locks[eid]:
            exp=self.store.get('experiments',eid)
            if exp['state'] in ('running','awaiting_confirmation'):raise ValueError('请先完成当前方案')
            return self.registry.call('create_branch',request.model_dump(),self._context(eid))

    def _branch_plan(self,ctx,text,events,callback,base=None):
        """A new compute branch inherits configuration but never starts training."""
        eid=ctx.experiment_id
        base=base or reference_plan(self.store,eid,ctx.branch_id)
        draft=self._draft(eid,text,base)
        draft.base_config=base.config if base else None
        draft.retry_of=None
        # Fail without creating an empty child or moving away from the source.
        self._prepare_plan(self.store.get('experiments',eid),draft)
        self.tool('create_branch',{'description':text},ctx,events,callback)
        return self._store_plan(self.store.get('experiments',eid),draft,True)

    def _runs(self,ctx):
        return self.store.rows("SELECT * FROM runs WHERE experiment_id=? AND status='completed' ORDER BY created_at",(ctx.experiment_id,))

    def _local(self,ctx,text,events,callback,read_only=False):
        runs=self._runs(ctx);current=[r for r in runs if r['branch_id']==ctx.branch_id]
        inherited=current
        parent=self.store.get('branches',ctx.branch_id)['parent_branch_id']
        while not inherited and parent:
            inherited=[r for r in runs if r['branch_id']==parent]
            parent=self.store.get('branches',parent)['parent_branch_id']
        reference=inherited[-1] if inherited else None
        models=[m for m in ('dummy','variance_linear','ridge','elasticnet','xgboost','lightgbm','logistic_regression','torch_mlp','torch_cnn1d') if m in text.lower()]
        chosen=[r for r in current if not models or r['model'] in models]
        evaluation='test' if '测试' in text or 'test' in text else 'cv5_oof'
        cell=re.search(r'\bb[12]c\d+\b|brand[23]:\d+',text)
        outputs=[]
        def call(name,args):
            result=self.tool(name,args,ctx,events,callback);outputs.append(render(name,result));return result
        if read_only and re.search(r'shap|归因|可靠性|鲁棒|噪声|预测区间',text,re.I):
            outputs.append('遵守只读要求，本轮不重算归因或可靠性模型。已有图表可在右侧查看；若需要新的计算，请明确提出。')
            if chosen:call('compare_runs',{'run_ids':[r['id'] for r in chosen]})
        elif re.search(r'shap|归因',text,re.I):
            if not chosen:raise ValueError('当前分支没有可解释模型')
            call('explain_run',{'run_id':chosen[-1]['id'],'evaluation':evaluation,'cell_id':cell[0] if cell else None})
        elif re.search(r'可靠性|鲁棒|噪声|预测区间',text):
            if not chosen:raise ValueError('当前分支没有可评估模型')
            module='perturbation' if '区间' not in text else 'both' if re.search('噪声|扰动|鲁棒|缺失',text) else 'conformal'
            call('run_reliability',{'run_ids':[r['id'] for r in chosen],'evaluation':evaluation,'module':module})
        elif not read_only and not read_only_request(text) and '分支' in text and any(w in text for w in ('新','建','去尖峰')):
            return self._branch_plan(ctx,text,events,callback)
        elif not read_only and not read_only_request(text) and (any(w in text for w in ('重跑','加模型','运行','训练')) or (models and '加' in text)):
            base=s.Plan(goal=text,config=s.ExperimentConfig.model_validate_json(reference['config'])) if reference else None
            return self._plan(ctx.experiment_id,text,base)
        elif cell:
            kind='delta_q_curve' if any(w in text.lower() for w in ('delta','δ','差曲线')) else 'cell_capacity_curve'
            call('plot_artifacts',{'kind':kind,'cell_id':cell[0],
                 'window':json.loads(reference['config'])['window'] if reference else 'official_11_101'})
        elif any(w in text for w in ('误差','异常','漏检','误报')):
            if not chosen:raise ValueError('当前分支没有匹配模型运行')
            call('inspect_errors',{'run_id':chosen[-1]['id'],'evaluation':evaluation})
            outputs.append('FN/FP 按冻结阈值判断；片段继承标签，不能推断故障发生时刻。' if chosen and json.loads(chosen[-1]['config']).get('target_kind')=='fault_presence' else self.explanation(s.ExperimentConfig.model_validate_json(chosen[-1]['config'])))
        elif '对比' in text or '比较' in text:
            selected=runs if any(w in text for w in ('跨','所有','分支')) else chosen
            if not selected:raise ValueError('没有可对比运行')
            ids=[r['id'] for r in selected];call('compare_runs',{'run_ids':ids})
            call('plot_artifacts',{'kind':'roc_pr_curve' if json.loads(selected[0]['config']).get('target_kind')=='fault_presence' else 'model_comparison','run_ids':ids,'evaluation':evaluation})
        elif '数据' in text or '窗口' in text:call('profile_dataset',{})
        else:outputs.append('本地模式使用确定性指令，不调用大模型。'+(self.explanation(s.ExperimentConfig.model_validate_json(reference['config'])) if reference else '请选择推荐起点生成方案。'))
        return '\n\n'.join(outputs)

    def _archive(self,ctx,text,events,callback):
        """Keep the existing per-query bound without starving older named models."""
        models=select_models([],text) or []
        if re.search(r'自定义(?:模型|代码)|(?<![a-z])custom(?![a-z])|随机森林|random\s*forest|(?<![a-z])rf(?![a-z])',text,re.I):
            models.append('custom')
        evaluations=requested_evaluations(text)
        args={'dataset_id':self.store.get('experiments',ctx.experiment_id)['dataset_id'],'limit':5}
        if len(evaluations)==1:args['evaluation']=evaluations[0]
        if re.search(r'本实验|当前实验',text):args['experiment_id']=ctx.experiment_id
        if re.search(r'本分支|当前分支',text):args['branch_id']=ctx.branch_id
        if re.search(r'未去尖峰|原始容量',text):args['despike_capacity']=False
        elif '去尖峰' in text:args['despike_capacity']=True
        scopes=[None]
        if args['dataset_id']=='ev_zhang2023' and re.search(r'分品牌|per_brand',text,re.I) and re.search(r'共享|shared',text,re.I):
            local_runs=[r for r in self._runs(ctx) if r['branch_id']==ctx.branch_id]
            config=json.loads(local_runs[-1]['config']) if local_runs else {}
            args.update(experiment_id=ctx.experiment_id,vehicle_aggregation=config.get('vehicle_aggregation','q90'),
                        threshold_objective=config.get('threshold_objective','f1'),limit=1)
            scopes=['shared','per_brand']
        runs=[];missing=[];issues=[]
        for model in models or [None]:
            for scope in scopes:
                rows=self.tool('query_archive',dict(args,model=model,threshold_scope=scope),ctx,events,callback)
                runs.extend(rows['runs']);issues.extend(rows['issues'])
                for split in evaluations or [None]:
                    if not any(not split or split in run['metrics'] for run in rows['runs']):
                        label=' · '.join(filter(None,(MODEL_NAMES.get(model),{'shared':'共享阈值','per_brand':'分品牌阈值'}.get(scope),EVALUATIONS.get(split))))
                        if label:missing.append(label)
        return dict(runs=runs,issues=issues,missing=missing)

    def _learning(self,ctx,text,events,callback,mode):
        if ARCHIVE_REQUEST.search(text):
            result=self._archive(ctx,text,events,callback)
            summary=render('query_archive',result)
            if mode=='local' or not result['runs']:return summary
        else:
            terms=self.registry.knowledge.terms()
            if mode=='local' and not terms and not self.store.rows("SELECT name FROM sqlite_master WHERE name='kb_documents'"):
                return '本地术语库和文献库尚未导入。可按 docs/environment/PUBLIC_SETUP.md 准备知识库，或直接用样例做离线实验。'
            term_query=re.sub(r'^(?:请问\s*)?(什么是|请?解释一下|解释|请介绍|what is|define)\s*','',text.strip(),flags=re.I).strip('？?。 .')
            term_query=re.sub(r'是(?:什么意思|什么)$','',term_query).strip()
            exact=next((r for r in terms if term_query.casefold() in [a.casefold() for a in [r['zh'],r['en'],r['abbr'],*r['synonyms'].split(';')] if a]),None)
            if exact:
                result=self.tool('lookup_term',{'query':exact['zh']},ctx,events,callback);summary=render('lookup_term',result)
            else:
                result=self.tool('search_kb',{'query':text,'top_k':4,'scope':'auto'},ctx,events,callback);summary=render('search_kb',result)
        if mode=='deepseek':return summary+'\n\n'+self._live(ctx,text,events,callback,read_only=True)
        citations=result.get('citations',[])
        if citations and 'runs' not in result:
            summary+='\n\n'+ '\n\n'.join(f"**{c['grade']} 级 · {c['title']}** [{c['id']}]\n\n"+c['excerpt'][:650] for c in citations[:3])
        return summary+'\n\nC 级：本地模式展示证据原文；将统计关联解释为因果仍需实验验证。'

    def _live(self,ctx,text,events,callback,read_only=False,focus=None):
        with self.phase(ctx.experiment_id,ctx.branch_id,'analyzing','正在分析实验结果…'):
            return self._live_loop(ctx,text,events,callback,read_only,focus)

    def _live_loop(self,ctx,text,events,callback,read_only=False,focus=None):
        full=self.store.snapshot(ctx.experiment_id)
        snapshot={key:full[key] for key in ('id','title','dataset_id','state','active_branch_id','branches')}
        snapshot['dataset_identity']='MATR: 实验室循环测试的 LFP/石墨电芯，不是车辆数据；cell_id 是电芯 ID，没有车辆归属。' if full['dataset_id']=='MATR' else 'EV: 车辆级正常/异常标签；充电片段继承车辆标签。' if full['dataset_id']=='ev_zhang2023' else '用户导入的实体级表格；来源以 DataCard 为准。'
        snapshot['runs']=[{'run_id':r['id'],'branch_id':r['branch_id'],'model':r['model'],
            'config':r['config'],'metrics':(r['result'] or {}).get('metrics',{})} for r in full['runs'][-8:]]
        if focus:
            rid,split=focus
            r=next(r for r in full['runs'] if r['id']==rid)
            snapshot['runs']=[dict(run_id=rid,branch_id=ctx.branch_id,model=r['model'],config=r['config'],
                metrics={split:r['result']['metrics'][split]})]
        snapshot=bounded(snapshot)
        history=self.store.rows("SELECT role,payload FROM messages WHERE experiment_id=? AND branch_id=? AND role IN ('user','tool') ORDER BY created_at",(ctx.experiment_id,ctx.branch_id))[-8:]
        history=[{'role':r['role'],'payload':bounded(json.loads(r['payload']))} for r in history[-4:]]
        for entry in history:
            if entry['role']=='tool':entry['payload'].get('result',{}).pop('citations',None)
        current_evidence=[bounded(e['result']) for e in events if e.get('status')=='completed' and 'result' in e]
        # Current tool results already contain the numbers; do not send their
        # full previous copies again as branch history.
        if focus:
            history=[]
        elif current_evidence:
            history=[h for h in history if h['role']=='user'][-2:]
            snapshot['runs']=[{k:v for k,v in r.items() if k!='metrics'} for r in snapshot['runs']]
        messages=[{'role':'system','content':
            '你是 BattLab 电池实验与学习助手。按用户使用的语言回复（中文或 English）。学习提问直接查询与解释，不生成实验方案。只有用户已确认且要求运行时才训练。'
            '严格遵守dataset_identity：MATR是实验室电芯，不得编造车辆归属或套用EV标签。排序结论分别核对CV与测试，不能将CV最差直接说成测试也最差。测试结果仅作这次划分的描述，不足以证明迁移或泛化最优。'
            '用户要求SHAP/归因必须调用 explain_run，要求噪声/缺失/预测区间必须调用 run_reliability；这些分析已有模型不需要新实验确认。不要只检索 SHAP 定义替代运行解释。'
            'EV fault_presence 只判车辆正常/异常；片段标签继承车辆，不证明所有历史片段已故障。SHAP解释最高风险片段的log-odds，不是q90聚合的加和解释。用户问高风险/漏检原因先inspect_errors再explain_run，Zhang文献引用严格用工具提供页码或章节。'
            '分类判断必须引用local.vehicle_decision的车辆y_score与冻结threshold比较，不能把片段log-odds、片段概率、车辆聚合分数混比。片段log-odds大于0本身不意味着车辆检出。阈值来源是训练OOF，不是测试调阈值。'
            'EV使用provided_features传感器统计特征，不适用MATR的11/101或10/100循环窗口，也不使用公共配置里的sampling_step和soh_horizon，不能把它们列为EV实验条件。分品牌指标表不等于分品牌曲线图；仅在工具确实生成对应图后才称已绘制。'
            '特征维数只用n_features；每个物理高低方向只用physical_direction_label，不能把SHAP正贡献叫作物理偏高。SHAP说明模型关联，阈值偏高或品牌差异是分析推断而非已证实物理根因。后续分析已有模型无需再次确认，不要自行要求审批。'
            'target_kind 区分总寿命、动态 remaining_cycles 与未来 soh；SOH 是比例，贡献对数尺度不能称为圈数。Conformal 校准模型与原模型分开，覆盖是可交换性下统计保证。'
            '知识和方法问题使用 search_kb、lookup_term、lookup_mechanism；历史成绩必须 query_archive，不能靠记忆。'
            '自然区分 A级=已核验实验数据，B级=本地文献或approved机理，C级=分析推断或draft_grounded/needs_edit机理。'
            'current_evidence 和本轮后续工具结果 citations 给定编号。历史文字中的编号不适用于本轮。仅用本轮编号写 [1] 等引用，禁止自己写其他doc_id、页码或本地文件路径。'
            'weak_evidence=true 时说明“本地文献直接证据较弱”，仍可给出片段支持的解释并标记推断。SHAP正负不等于物理变量变化方向。'
            '不要重新打印大段工具JSON、run_id或路径；精确表格和图表按钮由平台展示。'
            '普通学习问题用两到四段简明解释即可，除非用户要求深入展开；不要重抄平台已显示的指标表。SHAP完整特征表在右侧面板，请仅选2至3个主要贡献简短解释，不重写整张特征表。'
            '配置用人话表达：原始容量、去尖峰容量、自动目标变换。不要输出内部参数名或source_extracted等内部状态。'
            '查知识、查历史、读取结果和绘图不需要用户确认。只有启动新的训练方案才需要确认，不要声称画图需要确认训练。'
            '区分随时间累积的量与其变化速率；模型中的时间规律有适用假设，不能泛化到所有电芯。'
            '不要自行更改评估协议或去尖峰；改配置优先新分支。工具结果是唯一事实来源。'
            '用户只要画某个电芯就直接画图，不要检索与该请求无关的所有误差。工具完成后不要重复绘同一张图。'
            '你没有视觉输入，不能声称看过 PNG；依据 plot_artifacts.diagnostics 描述曲线检测。'
            'variance_linear 仅用 log_var_delta，不使用容量均值/尖峰等摘要特征；ridge/xgboost 才使用完整统计集。'
            '官方兼容11/101表示ΔQ使用记录圈号11和101两条曲线，容量统计用2至101；不是只观察11至101圈。记录圈号10/100窗口同理。'
            'MATR去尖峰仅处理逐圈放电容量摘要，用于容量统计特征。不改动Q(V)原始放电曲线、ΔQ或log_var_delta；不得声称ΔQ也被去尖峰。'
            'Top-K 样本不能证明总体系统偏差；未检测到容量尖峰不能排除其他数据问题。'
            'ln(y) 逆变换是 exp，不要断言它必然压缩极端值。机理解释是可能性，不能断言已证明因果。'
            '可以自然引用工具提供的指标、样本数、电芯编号、圈号及容量，允许合理四舍五入；不得编造实验数字。'
            '也可解释额定容量、五折交叉验证及观测窗等领域参数，区分本次实测与一般常识。平台另行显示精确表格。'
            'SHAP 代表片段的概率不是车辆 q90 概率；不能据此改写车辆 FN/FP 结论。只有 inspect_errors 或落盘车辆指标能支持车辆是否检出的判断。'
            '输入特征标准化不读取寿命标签；不可声称输入均值/方差直接告知模型标签范围。自定义代码可能改变特征或预处理，不能仅凭相同配置字段声称是单因素算法对比。'
            '结合物理与算法解释，区分证据和推测。'},
            {'role':'user','content':dumps({'experiment':snapshot,'branch_history':history,'current_evidence':current_evidence,'request':text})}]
        outputs=[]
        archive_scoped=read_only and any(e.get('tool')=='query_archive' and e.get('status')=='started'
                                       and (e['arguments'].get('model') or e['arguments'].get('evaluation')) for e in events)
        if archive_scoped:
            messages[0]['content']+='\n已按用户指定条件查询档案。只解释本轮档案中实际存在的模型与评估集，不补查其他运行。'
        if focus:
            messages[0]['content']+='\n仅解释本次指定运行及评估集。平台已经完成所需分析，请用本轮证据解读。'
        progress=RetrievalProgress()
        for step in range(8):
            checkpoint()
            if remaining()<=0:
                return '\n\n'.join(outputs+['本轮预算已用尽；现有结构化证据已保存，未核实内容暂不作结论。'])
            final=remaining()<=1 or step==7 or progress.stale>=2
            definitions=self.registry.definitions(include_knowledge=True)
            excluded={'run_custom_code','run_expert_review','run_experiment','create_branch'}
            if read_only:excluded.update(('run_reliability','explain_run','render_report'))
            if focus or archive_scoped:excluded.update(('query_archive','inspect_errors','plot_artifacts','compare_runs'))
            definitions=[d for d in definitions if d['function']['name'] not in excluded]
            if final:
                messages.append({'role':'user','content':'本轮检索已无新证据或只剩最后一次调用。禁止再调用任何工具。现在基于已收集证据给出最终答复，说明已核实内容与证据缺口，不编造数字或出处。'})
            response=self.llm.call(ctx.experiment_id,messages,**({} if final else {'tools':definitions}))
            tool_calls=response.tool_calls or []
            if final:tool_calls=[]
            assistant={'role':'assistant','content':response.content or None}
            if tool_calls:assistant['tool_calls']=[t.model_dump(exclude_none=True) for t in tool_calls]
            reasoning=getattr(response,'reasoning_content',None)
            if reasoning is not None:assistant['reasoning_content']=reasoning
            messages.append(assistant)
            if not tool_calls:
                prose=response.content or '已有证据已保留；模型未能给出完整解释，未核实内容暂不作结论。'
                evidence={'snapshot':snapshot,'history':history,'events':events}
                bad=conflicts(prose,evidence)
                if bad and remaining()>0 and not final:
                    correction=self.llm.call(ctx.experiment_id,messages+[{'role':'user','content':
                        f'这些测量数值与工具证据不符：{bad}。请核对并只修正冲突处，保留有依据的数字和自然解释，不再调用工具。'}])
                    prose=correction.content or ''
                    if conflicts(prose,evidence):prose+='\n\n提示：这段解释仍有数值未匹配工具证据，请以右侧结构化指标和诊断表为准。'
                if any(e.get('tool') in ('run_experiment','compare_runs','query_archive') and e.get('status')=='completed' for e in events):
                    prose=without_generated_metric_tables(prose)
                outputs.append(prose);return '\n\n'.join(outputs)
            for tc in tool_calls:
                try:
                    if tc.function.name in excluded:raise ValueError('当前解释不允许执行该工具。新的训练或代码生成必须先确认方案。')
                    result=self.tool(tc.function.name,json.loads(tc.function.arguments),ctx,events,callback)
                    outputs.append(render(tc.function.name,result))
                except (ValueError,KeyError) as error:result={'error':str(error)}
                progress.observe(tc.function.name,result)
                messages.append({'role':'tool','tool_call_id':tc.id,'content':dumps(bounded(result))})
        return '\n\n'.join(outputs+['本轮已达到工具推理轮数预算；已有产物已保存，可继续追问。'])
