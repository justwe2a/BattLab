"""Human labels and evidence attachments shared by chat and plotting."""
MODEL_NAMES={'torch_mlp':'GPU MLP','torch_cnn1d':'GPU CNN1D','custom':'自定义模型','logistic_regression':'Logistic','dummy':'Dummy','variance_linear':'Variance 线性','ridge':'Ridge','xgboost':'XGBoost','elasticnet':'ElasticNet','lightgbm':'LightGBM'}
EVALUATIONS={'cv5_oof':'五折交叉验证','test':'留出测试'}
WINDOWS={'official_11_101':'官方兼容 11/101 圈','recorded_10_100':'记录圈号 10/100','early_n':'早期前 N 圈','provided_features':'已有特征表','history_to_t':'截至观测圈的历史'}
PLOTS={'roc_pr_curve':'车辆 ROC / PR 曲线','confusion_matrix':'车辆混淆矩阵','vehicle_risk_ranking':'车辆风险排序','model_comparison':'模型误差对比','pred_vs_true':'预测 vs 真实散点','cell_capacity_curve':'电芯容量曲线','delta_q_curve':'放电差分曲线','shap_global':'全局特征归因','shap_local':'局部特征贡献','perturbation':'输入扰动退化曲线'}

def trajectory_timing(task, step, horizon):
    """Use only the timing fields relevant to this trajectory target."""
    parts = ['截至观测圈 t 的历史']
    if step:
        parts.append(f'步长 {step} 圈')
    if task == 'remaining_cycles':
        parts.append('当前剩余寿命 RUL(t) = T_eol − t（圈）')
    elif task == 'soh':
        parts.append(f'提前 {horizon} 圈预测 SOH（比例）' if horizon else '未来 SOH（预测间隔未记录）')
    return ' / '.join(parts)

def without_generated_metric_tables(prose):
    """Metric tables are rendered from tools; retain the model's natural explanation."""
    lines=[];skip=False
    for line in prose.splitlines():
        if line.lstrip().startswith('|'):
            if any(metric in line.upper() for metric in ('RMSE','MAE','MAPE')):skip=True
            if skip:continue
        else:skip=False
        lines.append(line)
    return '\n'.join(lines)

def result_table(runs):
    if runs and all(r['config'].get('target_kind')=='fault_presence' for r in runs):
        lines=['| 模型 | 评估集 | AUROC | PR-AUC | F1 | 漏检率 |','|---|---|---:|---:|---:|---:|']
        fmt=lambda v:'—' if v is None else f'{v:.3f}'
        for r in runs:
            for split,m in r['metrics'].items():lines.append(f"| {MODEL_NAMES.get(r['model'],r['model'])} · {r['config'].get('vehicle_aggregation','q90')}/{r['config'].get('threshold_objective','f1')}{'·分品牌' if r['config'].get('threshold_scope')=='per_brand' else ''} | {'车辆 OOF' if split=='cv5_oof' else '留出车辆'} | {fmt(m['AUROC'])} | {fmt(m['PR_AUC'])} | {fmt(m['F1'])} | {fmt(m['FNR'])} |")
        return '\n'.join(lines)+'\n\n阈值只在训练 OOF 车辆选择；F1、召回率、漏检率、误报率及支持数见右侧结构化表。片段标签继承车辆，不代表故障已发生。'
    lines=['| 模型 | 评估集 | RMSE | MAE |','|---|---|---:|---:|']
    for run in runs:
        config=run['config']; task=config.get('target_kind','total_life')
        badge={'total_life':'寿命','remaining_cycles':'RUL','soh':'SOH比例'}[task]
        badge+=' · '+('特征表' if config.get('window')=='provided_features' else '去尖峰' if config['despike_capacity'] else '原始')
        for split,m in run['metrics'].items():
            lines.append(f"| {MODEL_NAMES.get(run['model'],run['model'])} · {badge} | {EVALUATIONS.get(split,split)} | {m['RMSE']:.4g} | {m['MAE']:.4g} |")
    return '\n'.join(lines)


def citations_for(name,result,start=1):
    citations=[]
    if name in ('explain_run','run_reliability'):
        for item in result.get('mechanisms',[]):
            citations.extend(citations_for('lookup_mechanism',{'matches':item['matches']}))
        if result.get('literature',{}).get('hits'):
            citations.extend(citations_for('search_kb',result['literature']))
    if name=='search_kb':
        for hit in result['hits']:
            citations.append(dict(grade='B',doc_id=hit['doc_id'],title=hit['title'],page_start=hit['page_start'],page_end=hit['page_end'],section=hit['section'],excerpt=hit['text'],source_url=hit['source_url'],confidence=result.get('confidence','medium'),weak_evidence=result.get('weak_evidence',True)))
    elif name=='lookup_mechanism':
        for item in result['matches']:
            for source in item.get('sources',[item['source']]):
                citations.append(dict(grade='B' if item['status']=='approved' else 'C',**{**source,'title':source.get('title') or item['feature']},mechanism_status=item['status'],confidence='high' if item['status']=='approved' else 'medium',weak_evidence=item['status']!='approved'))
    elif name=='query_archive':
        for run in result['runs']:
            for split,metrics in run['metrics'].items():
                excerpt=result_table([{**run,'metrics':{split:metrics}}])
                citations.append(dict(grade='A',run_id=run['run_id'],model=run['model'],evaluation=split,
                    branch_description=run['branch_description'],experiment_id=run['experiment_id'],branch_id=run['branch_id'],
                    title=run['title']+' · '+MODEL_NAMES.get(run['model'],run['model']),
                    excerpt=excerpt+'\n\n'+'\n\n'.join(run.get('protocol_notes',[])),
                    source_url='/api/runs/'+run['run_id'],weak_evidence=False))
    for i,citation in enumerate(citations,start):citation['id']=str(i)
    return citations
