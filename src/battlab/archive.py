"""Read-only experiment archive; return metrics verified against saved predictions."""
import json
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel,Field
from .metrics import recompute
from .presentation import trajectory_timing

class ArchiveInput(BaseModel):
    dataset_id: str | None = None
    target_kind: str | None = None
    model: str | None = None
    evaluation: Literal['cv5_oof','test'] | None = None
    branch_id: str | None = None
    experiment_id: str | None = None
    despike_capacity: bool | None = None
    threshold_scope: str | None = None
    threshold_objective: str | None = None
    vehicle_aggregation: str | None = None
    since: str | None = None
    until: str | None = None
    limit: int = Field(default=10,ge=1,le=50)

class ArchiveOutput(BaseModel):
    runs: list[dict]
    issues: list[dict] = Field(default_factory=list)
    note: str = 'A 级：指标从保存的预测文件重算核对；交叉验证与留出测试分别列出。'

def requested_evaluations(text):
    """Distinguish test-only lookups from the training option 'CV plus test'."""
    from .orchestration.plan_constraints import evaluation_mode
    cv=bool(re.search(r'五折|5\s*折|折外|交叉验证|(?<![a-z])(?:cv5?(?:_oof)?|oof)(?![a-z])|cross[ -]validation',text,re.I))
    test=bool(re.search(r'测试|留出|(?<![a-z])(?:test|hold[ -]?out)(?![a-z])',text,re.I))
    if evaluation_mode(None,text)=='cv5':return ('cv5_oof',)
    if re.search(r'不(?:要|用|看|要看)?\s*(?:五折|交叉验证|CV)|(?:只|仅)(?:查|看|要|比较)?\s*(?:留出|测试)',text,re.I):
        return ('test',)
    return tuple(key for key,asked in [('cv5_oof',cv),('test',test)] if asked)

def query_archive(store, request):
    clauses=["r.status='completed'", "e.deleted=0"];values=[]
    for key,column in [('dataset_id',"json_extract(r.config,'$.dataset_id')"),('target_kind',"coalesce(json_extract(r.config,'$.target_kind'),'total_life')"),('model','r.model'),('branch_id','r.branch_id'),('experiment_id','r.experiment_id'),('despike_capacity',"json_extract(r.config,'$.despike_capacity')")]:
        value=getattr(request,key)
        if value is not None:clauses.append(column+'=?');values.append(value)
    if request.evaluation:
        # Filter before LIMIT so a recent CV-only series cannot hide a tested run.
        clauses.append("json_type(r.result,?)='object'")
        values.append('$.metrics.'+request.evaluation)
    if request.since:clauses.append('r.created_at>=?');values.append(request.since)
    for key in ('threshold_scope','threshold_objective','vehicle_aggregation'):
        value=getattr(request,key)
        if value is not None:
            clauses.append(f"coalesce(json_extract(r.config,'$.{key}'),?)=?")
            values.extend([{'threshold_scope':'shared','threshold_objective':'f1','vehicle_aggregation':'q90'}[key],value])
    if request.until:clauses.append('r.created_at<=?');values.append(request.until+'T23:59:59+00:00' if len(request.until)==10 else request.until)
    values.append(request.limit)
    rows=store.rows('SELECT r.*,e.title,b.description FROM runs r JOIN experiments e ON e.id=r.experiment_id JOIN branches b ON b.id=r.branch_id WHERE '+' AND '.join(clauses)+' ORDER BY r.created_at DESC LIMIT ?',values)
    result=[];issues=[]
    for row in rows:
        try:
            metrics=recompute(Path(row['path'])/'predictions.csv');saved=json.loads(row['result'])['metrics']
            if metrics!=saved:raise ValueError('metrics differ from stored result')
            if request.evaluation:metrics={request.evaluation:metrics[request.evaluation]}
        except (OSError,ValueError,KeyError) as error:
            issues.append({'run_id':row['id'],'reason':'预测文件不可核验，未作为正式成绩返回。'});continue
        config=json.loads(row['config'])
        protocol_notes=[]
        if config.get('target_kind')=='fault_presence':
            protocol_notes=['EV 使用 55 个充电片段传感器统计特征；不使用 MATR 循环窗口、采样步长或 SOH 预测间隔。公共配置中的 sampling_step/soh_horizon 只是未使用的字段，不是 EV 实验步骤。',
                '按品牌×标签在车辆级分层。阈值仅从训练 OOF 车辆分数选择；车辆分数与阈值同为概率评分尺度，片段 SHAP 为 log-odds。',
                '分品牌指标不等于已生成分品牌 ROC/PR 曲线；已有默认分类图为总体车辆曲线。']
        elif config['dataset_id']=='MATR' and config.get('target_kind','total_life')=='total_life':
            protocol_notes=['去尖峰只作用于观测窗内的逐圈放电容量摘要统计特征；不改动原始 Q(V) 曲线或任何 ΔQ 特征。','11/101 是 ΔQ 配对的记录圈号11与101，容量摘要使用2至101圈；10/100同理。']
        elif config['dataset_id']=='MATR':
            protocol_notes=['去尖峰只作用于截至当前观测圈的容量历史；不改动原始 Q(V) 曲线，多时刻任务不使用固定 ΔQ 配对。',
                trajectory_timing(config['target_kind'], config.get('sampling_step'), config.get('soh_horizon')) + '。多时刻样本按电芯分组。']
        result.append(dict(run_id=row['id'],experiment_id=row['experiment_id'],title=row['title'],branch_id=row['branch_id'],branch_description=row['description'],model=row['model'],config=config,metrics=metrics,protocol_notes=protocol_notes,created_at=row['created_at'],verified=True))
    output=ArchiveOutput(runs=result,issues=issues)
    if request.evaluation:output.note='A 级：指标从保存的预测文件重算核对，仅列出指定评估集。'
    return output
