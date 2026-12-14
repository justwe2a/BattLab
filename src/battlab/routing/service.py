"""Lazy CPU inference; routing advice never changes explicit experiment arguments."""
import json,re,threading,time
from pathlib import Path
from importlib.util import find_spec
from pydantic import BaseModel,Field
from typing import Literal
from ..storage import ROOT
from .labels import TIERS,TASKS,VERSION
from .rules import baseline,explicit_readonly,unsupported

PROMPT='''你是电池实验平台的双头任务路由器，只返回JSON {"tier":...,"task_type":...}。
tier: quick=知识问答、历史档案、只读结果对比和误差追问；standard=常规建模、生成图、SHAP、可靠性或单个参数分支；deep=多算法系统研究、自定义特征/模型代码、多维消融。
task_type: cycle_life=早期预测总循环寿命；remaining_cycles=动态剩余圈数；soh=未来健康容量比例；fault_presence=车辆正常异常检测；qa_knowledge=知识/机理/论文方法问答；comparison_analysis=历史结果查询/只读比较/误差分析。
“RUL是什么意思”属于quick/qa_knowledge，查过去SOH成绩属于quick/comparison_analysis。明确不训练/只比较已有结果，绝不能因模型名或自定义字样改成建模。要实际计算SHAP或新画图属于standard且task按所解释模型的领域；解释已有图和结果属于quick。自定义多任务同时SOH与RUL若未指定主目标，task选句中最先提出的目标。不需要额外字段或解释。'''

class RouteDecision(BaseModel):
    tier:Literal['quick','standard','deep']
    task_type:Literal['cycle_life','remaining_cycles','soh','fault_presence','qa_knowledge','comparison_analysis']
    confidence:float=0.
    tier_confidence:float=0.
    task_confidence:float=0.
    route_source:Literal['local_roberta','deepseek_fallback','rule_override']='local_roberta'
    router_version:str=VERSION
    device:str='cpu'
    latency_ms:float=0.
    local_latency_ms:float=0.
    threshold:float=0.
    raw_prediction:dict=Field(default_factory=dict)
    readonly:bool=False
    needs_clarification:bool=False
    unsupported:bool=False
    note:str=''

def deepseek_route(store,eid,text):
    from ..llm import LLM
    response=LLM(store).call(eid,[{'role':'system','content':PROMPT},{'role':'user','content':text}],temperature=0,response_format={'type':'json_object'},max_tokens=80)
    result=json.loads(response.content)
    if result.get('tier') not in TIERS or result.get('task_type') not in TASKS:raise ValueError('路由返回了标签体系外的类别')
    return {k:result[k] for k in ('tier','task_type')}

def router_installed():
    return (find_spec('torch') is not None and find_spec('transformers') is not None
            and all((ROOT / name).is_file() for name in (
                'artifacts/models/router/v1/config.json', 'artifacts/models/router/v1/weights.pt',
                'cache/models/chinese-roberta-wwm-ext/config.json')))

class Router:
    def __init__(self):
        self.state='unloaded';self.model=None;self.tokenizer=None;self.config=None;self.error=None;self.lock=threading.RLock()
    def ensure(self):
        if self.model is None and not router_installed():
            raise FileNotFoundError('本地路由依赖或权重未安装')
        with self.lock:
            if self.model is not None:return
            self.state='loading'
            try:
                import torch
                from .model import load
                torch.set_num_threads(2)
                self.model,self.tokenizer,self.config=load('cpu')
                tokens=self.tokenizer('电池术语解释',return_tensors='pt')
                with torch.inference_mode():self.model(**tokens)
                self.state='ready';self.error=None
            except Exception as e:self.state='unavailable';self.error=type(e).__name__;raise
    def warmup(self):
        if self.state in ('ready','loading','unavailable') or not router_installed():return
        self.state='loading'
        def work():
            try:self.ensure()
            except Exception:pass
        threading.Thread(target=work,daemon=True,name='router-cpu-warmup').start()
    def status(self):
        return dict(router_status=self.state,router_device='cpu',router_version=VERSION,router_error=self.error)
    def predict(self,text,calibration=None):
        self.ensure()
        import torch
        start=time.perf_counter()
        with self.lock,torch.inference_mode():
            x=self.tokenizer(text,truncation=True,max_length=self.config['max_length'],return_tensors='pt')
            a,b=self.model(**x);cal=calibration or self.config['calibration']
            pa=(a/cal['temperatures']['tier']).softmax(-1)[0];pb=(b/cal['temperatures']['task']).softmax(-1)[0]
        return dict(tier=TIERS[int(pa.argmax())],task_type=TASKS[int(pb.argmax())],tier_confidence=float(pa.max()),task_confidence=float(pb.max()),confidence=min(float(pa.max()),float(pb.max())),threshold=cal['threshold'],local_latency_ms=(time.perf_counter()-start)*1000)
    def route(self,text,mode='local',store=None,eid=None,fallback=None,explicit_task=None):
        start=time.perf_counter()
        try:
            from ..evolution.runtime import calibration
            cal=calibration(store,eid)
            raw=self.predict(text,calibration=cal) if cal else self.predict(text)
            d=RouteDecision(**raw,raw_prediction=raw.copy())
            if cal:d.router_version='routing-v2'
        except (ImportError,OSError,RuntimeError,ValueError):
            d=RouteDecision(**baseline(text),route_source='rule_override',needs_clarification=True,note='本地路由尚未就绪；保守处理，不自动训练。')
        if unsupported(text):
            d.unsupported=True;d.readonly=True;d.route_source='rule_override';d.tier='quick'
            d.note='当前支持离线寿命/SOH与车辆级正常异常检测；暂不支持故障严重度/类型真值判别或实时BMS/设备控制。'
        elif (re.fullmatch(r'\s*(?:请问\s*)?(?:(?:什么是|what is\s+|define\s+)[\w -]+|[\w -]+(?:是什么|是什么意思))[？?。 .]*',text,re.I)
              and not re.search(r'历史|上次|之前|训练|重跑|结果|误差|本次|当前|这次|漏检|误报',text)):
            d.tier='quick';d.task_type='qa_knowledge';d.readonly=True;d.needs_clarification=False
            d.route_source='rule_override';d.note='明确的术语提问，直接查询知识库。'
        elif explicit_readonly(text):
            task='qa_knowledge' if d.task_type=='qa_knowledge' else 'comparison_analysis'
            if d.tier!='quick' or d.task_type!=task or d.confidence<d.threshold:d.route_source='rule_override'
            d.tier='quick';d.task_type=task;d.readonly=True;d.needs_clarification=False
            d.note='用户明确只读约束优先；不会新建训练方案或执行训练。'
        elif explicit_task is not None:
            # Explicit model/config commands (or edits of a pending plan) are
            # user intent, not an uncertain model guess. Still require confirm.
            if d.tier=='quick' or d.task_type!=explicit_task or d.confidence<d.threshold:d.route_source='rule_override'
            d.tier='standard' if d.tier=='quick' else d.tier;d.task_type=explicit_task
            d.needs_clarification=False;d.note='保留用户明确的模型/协议指令；路由不改写数据集、模型或预算。'
        elif d.confidence<d.threshold or d.needs_clarification:
            if mode=='deepseek' and (fallback or store is not None):
                try:
                    answer=(fallback or (lambda t:deepseek_route(store,eid,t)))(text)
                    d.tier=answer['tier'];d.task_type=answer['task_type'];d.route_source='deepseek_fallback';d.needs_clarification=False
                    d.note='低置信度交由DeepSeek重判；confidence保留本地校准概率，不虚构LLM概率。'
                except Exception:d.needs_clarification=True;d.note='重判服务暂不可用；保留原请求，暂不创建训练方案。'
            elif not d.needs_clarification:
                d.needs_clarification=True;d.note='离线低置信度：请明确是查看已有结果还是开展新实验。'
        if d.needs_clarification:d.tier='quick';d.route_source='rule_override';d.readonly=True
        d.readonly=d.readonly or d.tier=='quick'
        d.latency_ms=(time.perf_counter()-start)*1000
        return d

ROUTER=Router()
