"""Input-only perturbations and group-held-out split conformal calibration."""
import math
import numpy as np
import pandas as pd
from pydantic import Field
from typing import Literal
from .schemas import Schema
from .analysis import RunData,analysis_folder,save_analysis,pyplot
from .modeling import fit_model
from .metrics import read_predictions, recompute
from .features import despike
from .trajectories import history_features
from .knowledge.schemas import SearchInput

class ReliabilityInput(Schema):
    run_ids: list[str]=Field(min_length=1)
    module: Literal['perturbation','conformal','both']='both'
    evaluation: Literal['cv5_oof','test']='test'
    noise_levels: list[float]=Field(default_factory=lambda:[0.,.01,.03,.05])
    missing_levels: list[float]=Field(default_factory=lambda:[.05,.10,.20])
    coverages: list[float]=Field(default_factory=lambda:[.8,.9])
    calibration_cells: int=Field(default=10,ge=2)
    seed: int=0
    feature_columns: list[str]=Field(default_factory=list)
    literature: bool=True

class ReliabilityOutput(Schema):
    kind: str='reliability'
    evaluation: str
    perturbation: list[dict]
    conformal: list[dict]
    calibration_audit: list[dict]
    literature: dict
    note: str
    protocol: dict=Field(default_factory=dict)
    artifacts: list[dict]=Field(default_factory=list)

def perturb_sequence(values,kind,strength,rng):
    q=np.asarray(values,float).copy()
    if not 0<=strength<1:raise ValueError('扰动比例应在 [0,1) 内')
    if kind=='noise':return q*(1+rng.normal(0,strength,len(q)))
    count=int(round(len(q)*strength))
    if count==0:return q
    # Endpoints stay observed: interpolation has no extrapolation or future input.
    count=min(count,len(q)-2)
    if kind=='random_missing':idx=rng.choice(np.arange(1,len(q)-1),count,replace=False)
    else:
        start=int(rng.integers(1,len(q)-count));idx=np.arange(start,start+count)
    q[idx]=np.nan;ok=np.isfinite(q)
    return np.interp(np.arange(len(q)),np.flatnonzero(ok),q[ok])

def perturbed_inputs(registry,data,valid,kind,strength,seed,columns):
    result=valid.copy(deep=True)
    card=registry.engine.datasets.card(data.config.dataset_id)
    if card['table_type']=='feature_table':
        if kind!='noise':raise ValueError('特征表缺少循环序列，不能模拟循环缺失')
        if not columns:raise ValueError('请在图表与诊断中选择可施加相对噪声的观测特征列，或单独评估预测区间')
        if len(set(columns))!=len(columns) or any(c not in card['feature_columns'] for c in columns):
            raise ValueError('仅可选择数据卡中的数值特征列，每列只能选择一次')
        if not 0<=strength<1:raise ValueError('扰动比例应在 [0,1) 内')
        rng=np.random.default_rng(seed)
        result[columns]=result[columns].to_numpy()*(1+rng.normal(0,strength,(len(result),len(columns))))
        return result
    if not hasattr(data,'curves_cache'):
        if data.config.dataset_id=='MATR':
            from .storage import ROOT
            full=pd.read_csv(ROOT/'artifacts/m1_baseline/cycle_audit.csv');full=full[full.processed_index>=0]
            data.curves_cache={str(k):v for k,v in full.groupby('cell_id')}
        else:data.curves_cache={c:registry.engine.datasets.curves(data.config.dataset_id,c) for c in data.frame.cell_id.unique()}
    for i,row in valid.iterrows():
        curve=data.curves_cache[row.cell_id]
        if data.config.target_kind!='total_life': n=int(row.observation_cycle)
        elif data.config.dataset_id=='MATR':n=101 if data.config.window=='official_11_101' else 100
        else:n=data.config.observation_n or card['config']['observation_n']
        curve=curve[curve.merged_summary_cycle<=n].copy()
        # Stable identity-derived seed: same perturbations across models, no label input.
        import zlib
        rng=np.random.default_rng(seed+zlib.crc32(str(row[data.key]).encode()))
        q=perturb_sequence(curve.max_Qd_Ah.to_numpy(),kind,strength,rng)
        curve['max_Qd_Ah']=q
        if data.config.target_kind!='total_life':features=history_features(curve,data.config.despike_capacity)
        else:
            nominal=1.1 if data.config.dataset_id=='MATR' else card['config']['nominal_capacity_ah']
            if data.config.despike_capacity:q=despike(q,nominal)[0]
            x=curve.merged_summary_cycle.to_numpy();slope,intercept=np.polyfit(x,q,1)
            features=dict(capacity_early=float(q[0]),capacity_late=float(q[-1]),capacity_max_minus_early=float(q.max()-q[0]),
                capacity_mean=float(q.mean()),capacity_std=float(q.std(ddof=1)),capacity_slope=float(slope),capacity_intercept=float(intercept))
        for key,value in features.items():
            if key in result:result.at[i,key]=value
    if not result.y_true.equals(valid.y_true):raise AssertionError('扰动改变了标签')
    return result

def calibrate(train,model_name,config,coverages,n_cells,seed):
    """This API accepts training data only, never final evaluation labels."""
    cells=np.array(sorted(train.cell_id.unique()));rng=np.random.default_rng(seed);rng.shuffle(cells)
    if len(cells)<n_cells+5:raise ValueError(f'当前仅有 {len(cells)} 个训练实体，预测区间需 {n_cells} 个独立校准实体和至少 5 个拟合实体。请切换到样本充足的评估集或单独评估噪声。')
    cal_ids=cells[:n_cells];fit_ids=cells[n_cells:]
    fit=train[train.cell_id.isin(fit_ids)];cal=train[train.cell_id.isin(cal_ids)]
    model=fit_model(model_name,config,fit)
    residual=abs(model.predict(cal)-cal.y_true.to_numpy())
    # Multiple times from one cell are not independent calibration samples.
    scores=pd.DataFrame({'cell_id':cal.cell_id,'score':residual}).groupby('cell_id').score.max().to_numpy()
    quantiles={}
    for coverage in coverages:
        if not 0<coverage<1:raise ValueError('覆盖率应在 (0,1) 内')
        k=math.ceil((len(scores)+1)*coverage)
        if k>len(scores):raise ValueError(f'{len(scores)} 个校准电芯无法给出 {coverage:.0%} 的有限 split-conformal 区间')
        quantiles[coverage]=float(np.sort(scores)[k-1])
    return model,quantiles,dict(fit_cell_ids=sorted(fit_ids.tolist()),calibration_cell_ids=sorted(cal_ids.tolist()),
        calibration_scores=scores.tolist(),score='max absolute residual per cell',quantile_rule='ceil((n_cal_cells+1)*coverage)-th ordered score')

def reliability(registry,request,ctx):
    for rid in request.run_ids:
        _,run=registry.get_run(rid,ctx)
        if run.config.target_kind=='fault_presence':raise ValueError('当前可靠性工具仅支持回归；EV 分类请查看冻结阈值下的漏检率/误报率与车辆诊断')
        if run.model in ('custom','torch_cnn1d'):raise ValueError('该模型尚未支持离线可靠性评估，可查看已有预测与误差')
        if request.evaluation not in run.metrics:raise ValueError('该运行没有所选评估集')
        if run.model=='torch_mlp':
            try:
                import torch
            except (ImportError,OSError) as exc:
                raise ValueError('该模型的可靠性评估需要支持 CUDA 的 PyTorch。仍可查看已有预测与误差。') from exc
            if not torch.cuda.is_available():raise ValueError('当前 CUDA 不可用，无法重新运行 GPU 模型。仍可查看已有预测与误差。')
    folder=analysis_folder(registry.store,ctx,'reliability');pert=[];conf=[];audits=[]
    configs=[]
    for rid in request.run_ids:
        data=RunData(registry,rid,ctx);configs.append(data.config)
        if len({(c.dataset_id,c.target_kind,c.window,c.despike_capacity,c.sampling_step,c.soh_horizon) for c in configs})>1:
            raise ValueError('可靠性横向比较需要相同数据、任务、窗口与预处理协议')
        card=registry.engine.datasets.card(data.config.dataset_id)
        partitions=list(data.partitions(request.evaluation))
        if request.module in ('perturbation','both'):
            for kind,levels in [('noise',request.noise_levels),('random_missing',request.missing_levels),('block_missing',request.missing_levels)]:
                if card['table_type']=='feature_table' and kind!='noise':continue
                for level in sorted(set([0.,*levels])):
                    records=[]
                    for fold,model,train,valid,origin in partitions:
                        changed=perturbed_inputs(registry,data,valid,kind,level,request.seed,request.feature_columns)
                        from .engine import prediction_rows
                        records.extend(prediction_rows(valid,model.predict(changed),request.evaluation,fold))
                    path=folder/f'{rid}_{kind}_{level:g}_predictions.csv';pd.DataFrame(records).to_csv(path,index=False)
                    metrics=recompute(path)[request.evaluation]
                    pert.append(dict(run_id=rid,model=data.run.model,target_kind=data.config.target_kind,unit='SOH ratio' if data.config.target_kind=='soh' else 'cycles',kind=kind,strength=level,metrics=metrics,predictions_file=path.name))
        if request.module in ('conformal','both'):
            interval_rows=[]
            for fold,_,train,valid,origin in partitions:
                model,quantiles,audit=calibrate(train,data.run.model,data.config,request.coverages,request.calibration_cells,request.seed)
                import joblib
                joblib.dump(model,folder/f'{rid}_calibrated_fold_{fold}.joblib')
                audit.update(run_id=rid,fold=fold,evaluation_cell_ids=sorted(valid.cell_id.unique()),quantiles=quantiles)
                if set(audit['evaluation_cell_ids'])&set(audit['fit_cell_ids']+audit['calibration_cell_ids']):raise AssertionError('校准/评估电芯重叠')
                audits.append(audit)
                # Predictions and endpoints are built without reading evaluation labels.
                centers=model.predict(valid.drop(columns='y_true'))
                for coverage,q in quantiles.items():
                    for i,row in valid.iterrows():
                        interval_rows.append(dict(cell_id=row.cell_id,sample_id=str(row[data.key]),fold=fold,
                            coverage=coverage,lower=float(centers[i]-q),upper=float(centers[i]+q),y_pred=float(centers[i]),y_true=float(row.y_true)))
            path=folder/f'{rid}_intervals.csv';pd.DataFrame(interval_rows).to_csv(path,index=False)
            # Independent file-based coverage/width recomputation.
            intervals=read_predictions(path)
            for coverage,group in intervals.groupby('coverage'):
                covered=(group.y_true>=group.lower)&(group.y_true<=group.upper)
                cells=pd.DataFrame({'cell_id':group.cell_id,'covered':covered}).groupby('cell_id').covered.all()
                conf.append(dict(run_id=rid,model=data.run.model,target_kind=data.config.target_kind,unit='SOH ratio' if data.config.target_kind=='soh' else 'cycles',target_coverage=float(coverage),
                    empirical_coverage=float(covered.mean()),simultaneous_cell_coverage=float(cells.mean()),
                    mean_width=float((group.upper-group.lower).mean()),n=len(group),n_cells=len(cells),intervals_file=path.name,
                    model_scope='separate split-conformal estimator; not the full-training frozen model'))
            plt=pyplot();fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
            # One (first) observation per cell for legible multi-time display; CSV retains all.
            group=intervals[intervals.coverage==max(request.coverages)].drop_duplicates('cell_id').sort_values('y_true').reset_index(drop=True)
            for i,row in group.iterrows():
                hit=row.lower<=row.y_true<=row.upper
                ax.errorbar(i,row.y_pred,yerr=[[row.y_pred-row.lower],[row.upper-row.y_pred]],fmt='o',ms=3,color='#397f78' if hit else '#b75f51',capsize=2)
            ax.scatter(range(len(group)),group.y_true,marker='x',c='black',s=20,label='Reference')
            ax.set_xticks(range(len(group)),group.cell_id,rotation=90,fontsize=7);ax.legend();ax.set(title=f'{data.run.model} | split conformal {max(request.coverages):.0%} | first time per cell',ylabel='SOH ratio' if data.config.target_kind=='soh' else 'Cycles')
            fig.savefig(folder/f'conformal_{rid}.png',dpi=150,bbox_inches='tight');plt.close(fig)
    if pert:
        kinds=list(dict.fromkeys(p['kind'] for p in pert))
        plt=pyplot();fig,axes=plt.subplots(2,len(kinds),figsize=(13 if len(kinds)>1 else 7,7),layout='constrained',squeeze=False)
        for col,kind in enumerate(kinds):
            for row,key in enumerate(('RMSE','MAE')):
                ax=axes[row,col]
                for rid in request.run_ids:
                    points=[p for p in pert if p['run_id']==rid and p['kind']==kind]
                    if points:ax.plot([p['strength']*100 for p in points],[p['metrics'][key] for p in points],marker='o',label=points[0]['model'])
                ax.set(title=kind,xlabel='Input perturbation (%)',ylabel=key);ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=8)
        fig.savefig(folder/'perturbation.png',dpi=150,bbox_inches='tight');plt.close(fig)
    literature=registry.knowledge.search(SearchInput(query='split conformal prediction exchangeability coverage calibration',scope='methodology',doc_id='angelopoulos2022conformal',top_k=2)) if conf and request.literature else {}
    notes=[]
    if pert:
        if card['table_type']=='feature_table':
            names='、'.join(card.get('feature_names',{}).get(c,c) for c in request.feature_columns)
            notes.append(f'仅对 {names} 施加相对高斯噪声，其他列与标签保持不变。特征表不模拟循环缺失。')
        else:
            notes.append('仅扰动已观测容量，缺失时保留端点并线性插补。MATR 的 ΔQ 特征不变。该评估不模拟物理故障。')
    if conf:
        notes.append(f'区间来自独立拟合的模型，校准仅使用训练集内的 {request.calibration_cells} 个实体。覆盖依赖实体间可交换性，区间不代表单个实体的失效概率。')
        if data.config.target_kind!='total_life':notes.append('多时刻使用电芯最大残差校准同时覆盖。')
    result=ReliabilityOutput(evaluation=request.evaluation,perturbation=pert,conformal=conf,calibration_audit=audits,literature=literature,protocol=request.model_dump(),
        note=''.join(notes)).model_dump()
    return save_analysis(registry.store,ctx,folder,result)
