"""MATR multi-time tasks. Feature extraction receives only an observed prefix."""
import time
import numpy as np
import pandas as pd
from .storage import ROOT
from .features import despike

def history_features(history,clean=False):
    """No target, EOL or complete trajectory is accepted by this function."""
    x=history.merged_summary_cycle.to_numpy(float)
    q=history.max_Qd_Ah.to_numpy(float)
    if clean:q=despike(q)[0]
    if len(q)<3 or not np.isfinite(q).all():raise ValueError('历史容量不足或包含非有限值')
    recent=x>=x[-1]-50
    slope=float(np.polyfit(x[recent],q[recent],1)[0])
    return dict(elapsed_cycles=float(x[-1]),capacity_current=float(q[-1]),
        capacity_reference=float(q[0]),capacity_retention=float(q[-1]/q[0]),
        capacity_mean=float(q.mean()),capacity_std=float(q.std(ddof=1)),
        capacity_slope=float(np.polyfit(x,q,1)[0]),recent_capacity_slope=slope,
        capacity_drop=float(q[0]-q[-1]),capacity_recent_mean=float(q[recent].mean()))

def load_trajectories(config):
    if config.dataset_id!='MATR':raise ValueError('多时刻 RUL/SOH 首版仅支持完整 MATR 轨迹')
    if not config.sampling_step:raise ValueError('请在方案中指定多时刻采样步长')
    if config.target_kind=='soh' and not config.soh_horizon:raise ValueError('SOH 预测需要明确的未来间隔')
    if 'variance_linear' in config.models:raise ValueError('Variance 线性协议只适用于早期总寿命任务')
    started=time.perf_counter()
    base=pd.read_csv(ROOT/'artifacts/m1_baseline/features.csv')
    curves=pd.read_csv(ROOT/'artifacts/m1_baseline/cycle_audit.csv')
    rows=[];diagnostics={}
    for cell in base.itertuples():
        c=curves[(curves.cell_id==cell.cell_id)&(curves.processed_index>=0)].sort_values('merged_summary_cycle')
        if c.merged_summary_cycle.duplicated().any():raise ValueError(f'{cell.cell_id}: 重复循环号')
        diagnostics[cell.cell_id]=[]
        completed=bool(cell.y_true>c.merged_summary_cycle.max())
        for t in range(100,int(cell.y_true),config.sampling_step):
            observed=c[c.merged_summary_cycle<=t]
            if observed.empty or observed.merged_summary_cycle.max()!=t:continue
            target_t=t if config.target_kind=='remaining_cycles' else t+config.soh_horizon
            if config.target_kind=='soh':
                target=c[c.merged_summary_cycle==target_t]
                if target.empty or target_t>=cell.y_true:continue
                # Target is the actual future recorded capacity; never smoothed with future data.
                y=float(target.max_Qd_Ah.iloc[0]/1.1)
            else:y=float(cell.y_true-t)
            if not np.isfinite(y) or y<=0:raise ValueError(f'{cell.cell_id}@{target_t}: 无效目标')
            rows.append(dict(cell_id=cell.cell_id,sample_id=f'{cell.cell_id}@{t}',split=cell.split,
                y_true=y,observation_cycle=t,target_cycle=target_t,feature_max_cycle=int(observed.merged_summary_cycle.max()),
                label_completed=completed,**history_features(observed,config.despike_capacity)))
    if not rows:raise ValueError('协议未产生有效多时刻样本')
    return pd.DataFrame(rows),diagnostics,False,time.perf_counter()-started

def task_protocol(config):
    return dict(target_kind=config.target_kind,unit='SOH ratio' if config.target_kind=='soh' else 'cycles',
        reference_capacity_Ah=1.1,soh_rule='Qd(t+horizon)/1.1; history <= t' if config.target_kind=='soh' else None,
        start_cycle=100,sampling_step=config.sampling_step,soh_horizon=config.soh_horizon,
        grouping='official 41/42 cells; GroupKFold(5) within 41 training cells',
        reference_labels='MATR official total-life labels; 41 completed labels retain +1 convention',
        aggregation='sample RMSE/MAE and equal-cell mean MSE then sqrt / mean MAE',
        mape='secondary only: all positive y; no denominator clipping; near-zero RUL is unstable')
