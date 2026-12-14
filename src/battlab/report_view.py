"""Human report view. Full precision and provenance stay in the audit appendix."""
import base64
import ast
import re
import html
import json
from .presentation import MODEL_NAMES, PLOTS, EVALUATIONS, WINDOWS, trajectory_timing

TASKS={'total_life':'早期总寿命预测','remaining_cycles':'动态 RUL','soh':'未来 SOH','fault_presence':'车辆级正常/异常检测'}
LABELS={'n':'样本数','PR_AUC':'PR-AUC','Recall':'召回率','FNR':'漏检率','FPR':'误报率','positive_support':'异常数','negative_support':'正常数','MAPE_percent':'MAPE(%)','n_cells':'电芯数','cell_RMSE':'电芯RMSE','cell_MAE':'电芯MAE'}

def core_source(source):
    if len(source.splitlines())<=45:return source
    lines=source.splitlines();parts=[]
    for node in ast.parse(source).body:
        if isinstance(node,(ast.Import,ast.ImportFrom)) or isinstance(node,ast.FunctionDef) and node.name in ('build_model','engineer_features'):
            parts.append('\n'.join(lines[node.lineno-1:node.end_lineno]))
    return '# 核心入口摘录；辅助类与历史处理函数完整源码见审计附录。\n'+'\n\n'.join(parts)

def excerpt(text):
    text=re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',str(text))
    text=re.sub(r'[`*#]|\|[-: ]+\|','',text).replace('|',' · ')
    text=re.sub(r'\s+',' ',text).strip(' ·')
    if len(text)<=280:return text
    cut=text[:280]
    ends=list(re.finditer(r'[。！？.!?](?:\s|$)',cut))
    if ends and ends[-1].end()>=140:cut=cut[:ends[-1].end()]
    elif re.match(r'[A-Za-z0-9_]',text[280]) and re.search(r'[A-Za-z0-9_]$',cut):
        cut=re.sub(r'[A-Za-z0-9_]+$','',cut)
    return cut.rstrip()+'…'

def metric_span(lo,hi,key,task):
    low,high=number(lo,key,task),number(hi,key,task)
    return f'{LABELS.get(key,key)} 为 {low}' if low==high else f'{LABELS.get(key,key)} 范围 {low}–{high}'

def number(value,key,task):
    if value is None:return '—'
    if isinstance(value,int):return str(value)
    if isinstance(value,float):return f'{value:.{4 if task=="soh" or key in ("AUROC","PR_AUC","F1","Recall","FNR","FPR") else 2 if key=="MAPE_percent" else 3}f}'
    return str(value)

def protocol_condition(config, protocol):
    """Describe the effective task, even when an older run retained unrelated defaults."""
    task = config['target_kind']
    if task == 'fault_presence':
        parts = [config.get(k) or '—' for k in ('ev_scope', 'vehicle_aggregation', 'threshold_scope', 'threshold_objective')]
    elif task in ('remaining_cycles', 'soh'):
        step = protocol.get('sampling_step') or config.get('sampling_step')
        horizon = protocol.get('soh_horizon') or config.get('soh_horizon')
        parts = [trajectory_timing(task, step, horizon)]
    else:
        window = config.get('window') or '—'
        parts = [f"早期前 {config['observation_n']} 圈" if window=='early_n' and config.get('observation_n') else WINDOWS.get(window, window)]
    if task != 'fault_presence' and config.get('window')!='provided_features':
        parts.append('去尖峰' if config.get('despike_capacity') else '原始容量')
    if protocol.get('custom_observation_input'):
        parts.append('另含原始历史处理（多因素变更）')
    return ' / '.join(parts)

def markdown_table(headers, rows):
    """Keep all GFM table rows in one block, even with multiline branch names."""
    def cell(value):
        return ' '.join(str(value).splitlines()).replace('\\', '\\\\').replace('|', '\\|')
    lines = [headers, ['---'] * len(headers), *rows]
    return '\n'.join('|' + '|'.join(map(cell, row)) + '|' for row in lines)

def views(exp,manifest,images):
    esc=lambda x:html.escape(str(x))
    branches={b['id']:b['description'] for b in exp['branches']}
    runs=manifest['runs']; by_id={r['run_id']:r for r in runs}
    tasks=list(dict.fromkeys(r['config']['target_kind'] for r in runs))
    body=[];md=[]
    def paragraph(text):body.append('<p>'+esc(text)+'</p>');md.append(text)
    def heading(text,level=2):body.append(f'<h{level}>'+esc(text)+f'</h{level}>');md.append('#'*level+' '+text)
    def bullets(items):
        body.append('<ul>'+''.join('<li>'+esc(x)+'</li>' for x in items)+'</ul>');md.append('\n'.join('- '+x for x in items))
    heading(exp['title']+' · 实验报告',1)
    paragraph(' · '.join([manifest['created_at'], '实验版本 '+manifest['experiment_release'], '当前平台版本 '+manifest['active_release'], '数据集 '+exp['dataset_id'], '/'.join(TASKS.get(t,t) for t in tasks)]))
    if manifest['code_version']=='unavailable':
        paragraph('未能读取 Git 提交版本，代码版本不可用。实验版本与运行记录见附录。')
    heading('实验目标与数据')
    goals=[part.strip() for g in manifest['goals'] for part in re.split(r'[；。\n]+',g) if part.strip()]
    bullets(goals or [exp['title']])
    card=manifest['data_card']
    paragraph(f"训练实体：{card.get('train_cells','见协议')}；留出实体：{card.get('test_cells','见协议')}。各评估集的实际有效样本数列于下表。")
    heading('结果与现象摘要')
    paragraph(f"本报告包含 {len(runs)} 个已完成运行、{len(selected:=manifest['branch_ids'])} 个分支。所有主表指标均从落盘预测独立重算核对。")
    for task in tasks:
        subset=[r for r in runs if r['config']['target_kind']==task]
        for split in dict.fromkeys(s for r in subset for s in r['metrics']):
            key='PR_AUC' if task=='fault_presence' else 'RMSE'
            vals=[(r,r['metrics'][split].get(key)) for r in subset if split in r['metrics']]
            vals=[(r,v) for r,v in vals if v is not None]
            if vals:
                lo=min(v for _,v in vals);hi=max(v for _,v in vals)
                paragraph(f"{TASKS.get(task,task)} · {EVALUATIONS.get(split,split)}：{metric_span(lo,hi,key,task)}。协议差异见主表，不据此宣称单一算法因果优势。")
                if len(vals)>1 and number(hi,key,task)!=number(lo,key,task):
                    best,value=(max(vals,key=lambda x:x[1]) if key=='PR_AUC' else min(vals,key=lambda x:x[1]))
                    worst,worst_value=(min(vals,key=lambda x:x[1]) if key=='PR_AUC' else max(vals,key=lambda x:x[1]))
                    paragraph(f"当次{EVALUATIONS.get(split,split)}中，{branches[best['branch_id']]}的 {MODEL_NAMES.get(best['model'],best['model'])} 为 {number(value,key,task)}；{branches[worst['branch_id']]}的 {MODEL_NAMES.get(worst['model'],worst['model'])} 为 {number(worst_value,key,task)}。较差结果完整保留。")
    paragraph(f"保留失败、取消或中断记录 {len(manifest['failures'])} 条；原始日志在附录中。")
    heading('跨分支与模型对比 · A 级已核验')
    for task in tasks:
        keys=['n','AUROC','PR_AUC','F1','Recall','FNR','FPR','positive_support','negative_support'] if task=='fault_presence' else ['n','RMSE','MAE','MAPE_percent','n_cells','cell_RMSE','cell_MAE']
        subset=[r for r in runs if r['config']['target_kind']==task]
        keys=[k for k in keys if any(k in m for r in subset for m in r['metrics'].values())]
        for split in dict.fromkeys(s for r in subset for s in r['metrics']):
            heading(TASKS.get(task,task)+' · '+EVALUATIONS.get(split,split),3)
            headers=['分支','模型','协议差异','范围',*[LABELS.get(k,k) for k in keys]];rows=[]
            for r in subset:
                if split not in r['metrics']:continue
                condition=protocol_condition(r['config'],r['protocol'])
                metrics=r['metrics'][split]
                for scope,m in [('总体',metrics),*metrics.get('by_brand',{}).items()]:
                    rows.append([branches[r['branch_id']],MODEL_NAMES.get(r['model'],r['model']),condition,scope,*[number(m.get(k),k,task) for k in keys]])
            body.append('<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>')
            md.append(markdown_table(headers,rows))
    heading('核心图表')
    for bid in selected:
        branch_images=[(a,p) for a,p in images if a['branch_id']==bid]
        if not branch_images:continue
        heading(branches[bid],3)
        for a,p in branch_images:
            r=by_id.get(a.get('run_id'),{})
            evaluation=a.get('evaluation_label') or '评估集未单独登记，请核对图内标注'
            title=f"{branches[bid]} · {evaluation}：{PLOTS.get(a['kind'],a['kind'])}"
            url='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
            body.append(f'<figure><img src="{url}" alt="{esc(title)}"><figcaption>{esc(title)}</figcaption></figure>')
            md.append(f'![{title}]({url})')
    heading('最终生效定制代码')
    effective={}
    for node in manifest['code_nodes']:
        if node['status']=='completed':effective[node['branch_id']]=node
    for bid,node in effective.items():
        heading(branches[bid],3);paragraph('展示该分支最后一次成功执行的源码；历史尝试与完整差异保留在折叠附录。')
        source=core_source(node['source'])
        body.append('<pre><code>'+esc(source)+'</code></pre>');md.append(f'```python\n{source}\n```')
    if not effective:paragraph('本实验未包含已完成的定制代码运行。')
    heading('A/B/C 证据与出处')
    paragraph('A 级：主表来自已核验实验数据。文献证据与模型推断分开列示。')
    for grade in ('B','C'):
        for c in manifest['evidence'][grade]:
            title=c.get('title') or c.get('doc_id') or '适用边界与分析推断'
            loc=f"第 {c['page_start']} 页" if c.get('page_start') is not None else c.get('section') or '未提供分页定位'
            text=c.get('excerpt') or c.get('text') or c.get('quote') or c.get('snippet') or ''
            status={'approved':'已审核','draft_grounded':'待审核','needs_edit':'待修订'}.get(c.get('mechanism_status'),'')
            title={'zhang2023evfault':'Zhang 2023 · EV 故障检测','edge2021degradation':'Edge 2021 · 电池退化综述','matr_baseline_protocol':'MATR 基线协议'}.get(c.get('doc_id'),title)
            paragraph(f"{grade} 级 · {title}"+(f" · {loc} {status}" if c.get('doc_id') else ''))
            if text:paragraph(excerpt(text))
    if manifest.get('expert_reviews'):
        heading('深度专家评审摘要（仅开发期 CV）')
        paragraph('A：已核验 CV 数值；B：已审核机理与文献；C：风险解释和改进建议，仍需实验验证。评审不接收最终测试结果，不推翻确定性核验；下一步建议须独立确认。')
        for review in manifest['expert_reviews']:
            paragraph(review['summary'])
            bullets([risk['level']+' · '+risk['description']+'；依据：'+', '.join(risk['evidence_ids']) for risk in review['risks']])
            bullets(['建议（未执行）：'+r['title']+' — '+r['rationale'] for r in review['next_experiments']])
    heading('适用边界')
    boundaries=[]
    if any(t!='fault_presence' for t in tasks):
        boundaries+=['电芯/实体级分组；特征与预处理仅在训练折拟合。观测窗口与目标类型见主表，动态 RUL/SOH 不读取观测时刻之后的特征。']
        if exp['dataset_id']=='MATR':boundaries+=['MATR 官方 41 个补齐标签保持原协议标注；总寿命与剩余寿命不能混用。']
    if 'fault_presence' in tasks:boundaries+=['车辆级分组；片段继承所属车辆的标签，不提供故障类型、严重度或发生时刻。阈值仅在训练 OOF 选择，OOF 成绩属于开发估计。']
    boundaries+=['特征归因不是已证实的电化学因果；不同观测窗、容量处理与目标不能视作同条件算法消融。保留负结果，不使用已查看测试集调参。']
    bullets(boundaries)
    audit=json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)
    body.append('<details id="audit"><summary>技术复现与机器审计附录</summary><pre>'+esc(audit)+'</pre></details>')
    md.extend(['<details><summary>技术复现与机器审计附录</summary>',f'```json\n{audit}\n```','</details>'])
    return body,md
