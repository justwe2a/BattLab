"""Additive model attribution, distinct from physical direction and causality."""
import numpy as np
import pandas as pd
from pydantic import Field
from typing import Literal
from .schemas import Schema
from .analysis import RunData, analysis_folder, save_analysis, pyplot
from .knowledge.schemas import SearchInput

class ExplainInput(Schema):
    run_id: str
    evaluation: Literal['cv5_oof','test']='cv5_oof'
    vehicle_id: str | None=None
    cell_id: str | None=None
    sample_id: str | None=None
    top_k: int=Field(default=8,ge=1,le=30)
    chemistry: str | None=None
    literature: bool=True

class ExplainOutput(Schema):
    kind: str='explanation'
    run_id: str
    evaluation: str
    method: str
    output_scale: str
    n_evaluation: int
    n_features: int | None = None
    background: list[dict]
    global_importance: list[dict]
    local: dict
    additivity_max_error: float
    mechanisms: list[dict]
    literature: dict
    note: str
    plot_diagnostics: dict=Field(default_factory=dict)
    artifacts: list[dict]=Field(default_factory=list)

def tree_shap():
    """Only interventional tree explanations require the optional package."""
    try:
        import shap
    except (ImportError, OSError) as exc:
        raise ValueError('树模型归因需要可选依赖 shap，请安装后重启服务。当前仍可查看误差或解释线性模型。') from exc
    return shap

def explain(registry,request,ctx):
    row,run=registry.get_run(request.run_id,ctx)
    if request.evaluation not in run.metrics:raise ValueError('该运行没有所选评估集')
    if run.model in ('torch_mlp','torch_cnn1d','custom'):raise ValueError('该模型本轮支持预测与误差分析，尚未实现对应归因方法')
    if run.config.target_kind=='fault_presence':
        from .fault_analysis import explain as explain_fault
        return explain_fault(registry,request,ctx)
    shap=tree_shap() if run.model in ('xgboost','lightgbm') else None
    data=RunData(registry,request.run_id,ctx)
    if data.run.model=='dummy': raise ValueError('均值基线不依赖输入特征，没有可解释的特征贡献')
    folder=analysis_folder(registry.store,ctx,'explain')
    records=[];background=[];max_error=0.;selected=None;all_values=[]
    for fold,fitted,train,valid,origin in data.partitions(request.evaluation):
        x=fitted.inputs(valid);bg=fitted.inputs(train)
        if data.run.model in ('ridge','elasticnet','variance_linear'):
            # Exact interventional linear SHAP; all fold training rows define reference.
            values=(x-bg.mean(0))*fitted.estimator.coef_
            base=float(fitted.estimator.predict(bg.mean(0,keepdims=True))[0])
            method='exact_linear_interventional'
        else:
            # Deterministic training-only background, bounded for multi-time trajectories.
            idx=np.linspace(0,len(bg)-1,min(100,len(bg)),dtype=int)
            explainer=shap.TreeExplainer(fitted.estimator,data=bg[idx],feature_perturbation='interventional',model_output='raw')
            exp=explainer(x);values=np.asarray(exp.values);base=float(np.asarray(exp.base_values).ravel()[0])
            method='TreeSHAP_interventional'
        raw=fitted.raw_predict(valid)
        error=float(np.max(abs(base+values.sum(1)-raw)))
        if not np.allclose(base+values.sum(1),raw,rtol=1e-4,atol=1e-4):raise ValueError(f'SHAP 加和核验失败：{error}')
        max_error=max(max_error,error);all_values.extend(values)
        background.append(dict(fold=fold,cell_ids=sorted(train.cell_id.unique()),rows=len(train),
            used_rows=len(train) if method.startswith('exact') else len(idx),origin=origin,shap_version=shap.__version__ if shap else None))
        for i,row in valid.iterrows():
            key=str(row[data.key])
            for j,name in enumerate(fitted.columns):
                records.append(dict(sample_id=key,cell_id=row.cell_id,fold=fold,feature=name,value=float(row[name]),
                    shap_value=float(values[i,j]),base_value=base))
            matches=(request.sample_id==key if request.sample_id else request.cell_id==row.cell_id if request.cell_id else selected is None)
            if matches and selected is None:
                order=np.argsort(-abs(values[i]))[:request.top_k];features=[]
                for j in order:
                    name=fitted.columns[j];actual=float(row[name]);ref=float(train[name].mean());median=float(train[name].median())
                    direction='increase' if actual>ref else 'decrease' if actual<ref else 'unchanged'
                    features.append(dict(feature=name,value=actual,train_reference_mean=ref,train_reference_median=median,
                        physical_direction=direction,physical_direction_label={'increase':'高于训练均值','decrease':'低于训练均值','unchanged':'等于训练均值'}[direction],
                        shap_value=float(values[i,j]),prediction_direction='推高' if values[i,j]>0 else '拉低' if values[i,j]<0 else '无贡献'))
                selected=dict(cell_id=row.cell_id,sample_id=key,fold=fold,base_value=base,model_output=float(raw[i]),
                    prediction=float(fitted.predict(valid.iloc[[i]])[0]),reference_target=float(row.y_true),features=features)
    if selected is None:raise ValueError('所选评估集中没有该电芯/时刻样本')
    frame=pd.DataFrame(records);frame.to_csv(folder/'attributions.csv',index=False)
    global_values=frame.groupby('feature').shap_value.apply(lambda x:float(abs(x).mean())).sort_values(ascending=False)
    global_importance=[dict(feature=k,mean_abs_shap=v) for k,v in global_values.items()]
    scale='standardized ln(target)' if data.run.target_transform_resolved=='log_zscore' else ('SOH ratio' if data.config.target_kind=='soh' else 'cycles')
    mechanisms=[]
    for item in selected['features']:
        # Absolute/log-absolute minima cannot identify signed physical minima.
        safe=item['feature']!='log_abs_min_delta'
        matches=registry.knowledge.lookup_mechanism(item['feature'],item['physical_direction'],request.chemistry or ('LFP' if data.config.dataset_id=='MATR' else 'general'))['matches'] if safe else []
        approved=[m for m in matches if m['status']=='approved']
        mechanisms.append(dict(feature=item['feature'],physical_direction=item['physical_direction'],matches=matches,
            message='已有已审核条目，仍需结合适用边界。' if approved else '当前模型主要依赖该特征，现有知识库暂无支持具体电化学机制的已审核条目'))
    literature=registry.knowledge.search(SearchInput(query='battery early cycle life '+ ' '.join(x['feature'] for x in selected['features'][:3]),scope='battery',top_k=3)) if request.literature else {}
    plt=pyplot()
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained');top=global_values.head(request.top_k).sort_values()
    ax.barh(top.index,top.values,color='#397f78');ax.set(xlabel=f'Mean absolute contribution ({scale})',title=f'{data.run.model} | {request.evaluation} | global attribution')
    fig.savefig(folder/'shap_global.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');items=list(reversed(selected['features']))
    ax.barh([f"{x['feature']} = {x['value']:.4g}" for x in items],[x['shap_value'] for x in items],color=['#b75f51' if x['shap_value']>0 else '#397f78' for x in items])
    ax.axvline(0,color='gray',lw=.7);ax.set(xlabel=f'Contribution ({scale}); positive raises model output',title=f"{selected['sample_id']} | physical deviation is separate from attribution sign")
    fig.savefig(folder/'shap_local.png',dpi=150,bbox_inches='tight');plt.close(fig)
    result=ExplainOutput(run_id=request.run_id,evaluation=request.evaluation,method=method,output_scale=scale,n_evaluation=len(all_values),
        background=background,global_importance=global_importance,local=selected,additivity_max_error=max_error,
        mechanisms=mechanisms,literature=literature,note='物理方向是相对训练背景的横截面偏离，不是该电芯随时间的变化，更不是 SHAP 符号。对数目标的贡献在标准化 ln 尺度可加，不是寿命圈数贡献；相关特征的独立干预归因不证明因果。').model_dump()
    return save_analysis(registry.store,ctx,folder,result,request.run_id)
