from .execution import checkpoint
"""Small CUDA baselines. Inner entity holdout selects epochs; outer train refits."""
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def network(kind,n):
    import torch.nn as nn
    if kind=='torch_cnn1d':
        return nn.Sequential(nn.Unflatten(1,(1,n)),nn.Conv1d(1,16,5,padding=2),nn.GELU(),
            nn.Conv1d(16,16,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(8),nn.Flatten(),
            nn.LayerNorm(128),nn.Dropout(.1),nn.Linear(128,1))
    return nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.1),
        nn.Linear(64,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))

@dataclass
class TorchFitted:
    kind: str
    columns: list
    imputer: object
    scaler: object
    weights: dict
    center: float
    scale: float
    transform: str
    classification: bool
    audit: dict

    def inputs(self,frame):return self.scaler.transform(self.imputer.transform(frame[self.columns])).astype('float32')
    def raw_predict(self,frame):
        import torch
        model=network(self.kind,len(self.columns));model.load_state_dict(self.weights);model.to('cuda').eval()
        x=self.inputs(frame);parts=[]
        with torch.inference_mode():
            for i in range(0,len(x),2048):parts.append(model(torch.from_numpy(x[i:i+2048]).cuda()).flatten().cpu().numpy())
        del model;torch.cuda.empty_cache()
        return np.concatenate(parts).astype(float)
    def predict(self,frame):
        z=self.raw_predict(frame)
        if self.classification:return 1/(1+np.exp(-np.clip(z,-80,80)))
        z=z*self.scale+self.center
        return np.exp(z) if self.transform=='log_zscore' else z

def fit_torch(kind,config,frame,columns,classification=False):
    import torch
    if not torch.cuda.is_available():raise ValueError('CUDA 不可用；GPU 模型不静默降级')
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    entity='vehicle_id' if classification else 'cell_id'
    units=frame[[entity,'y_true']].drop_duplicates(entity).sort_values(entity)
    strat=units.y_true if classification and units.y_true.value_counts().min()>=2 else None
    a,b=train_test_split(units[entity],test_size=.2,random_state=0,stratify=strat)
    inner=frame[frame[entity].isin(a)];valid=frame[frame[entity].isin(b)]
    transform='log_zscore' if config.target_transform=='log_zscore' and not classification else 'none'
    max_epochs=12 if classification else 60;patience=8;batch=1024 if classification else 32
    def train(fit,validation=None,epochs=max_epochs):
        torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(fit[columns])
        scaler=StandardScaler().fit(imp.transform(fit[columns]))
        x=torch.tensor(scaler.transform(imp.transform(fit[columns])),dtype=torch.float32,device='cuda')
        yy=fit.y_true.to_numpy(float)
        if transform=='log_zscore':
            if (yy<=0).any():raise ValueError('对数目标要求正值')
            yy=np.log(yy)
        center=float(yy.mean()) if not classification else 0.;scale=max(float(yy.std()),1e-8) if not classification else 1.
        y=torch.tensor((yy-center)/scale,dtype=torch.float32,device='cuda')
        model=network(kind,len(columns)).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        weight=torch.tensor(float((yy==0).sum()/max((yy==1).sum(),1)),device='cuda') if classification else None
        loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=weight) if classification else torch.nn.MSELoss()
        if validation is not None:
            vx=torch.tensor(scaler.transform(imp.transform(validation[columns])),dtype=torch.float32,device='cuda')
            vy=validation.y_true.to_numpy(float);vy=np.log(vy) if transform=='log_zscore' else vy
            vy=torch.tensor((vy-center)/scale,dtype=torch.float32,device='cuda')
        best=float('inf');best_epoch=1;stale=0;history=[]
        for epoch in range(1,epochs+1):
            checkpoint()
            model.train();order=torch.randperm(len(x),device='cuda')
            for indices in order.split(batch):
                checkpoint()
                optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(x[indices]).flatten(),y[indices]);loss.backward();optimizer.step()
            if validation is not None:
                model.eval()
                with torch.no_grad():score=float(loss_fn(model(vx).flatten(),vy))
                history.append(score)
                if score<best-1e-6:best=score;best_epoch=epoch;stale=0
                else:stale+=1
                if stale>=patience:break
        weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        del model,optimizer,x,y;torch.cuda.empty_cache()
        return imp,scaler,weights,center,scale,best_epoch,history
    *_,selected,history=train(inner,valid)
    imp,scaler,weights,center,scale,_,_=train(frame,epochs=selected)
    torch.cuda.synchronize()
    audit=dict(device='cuda',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
        fit_cell_ids=sorted(frame[entity].unique().tolist()),fit_vehicle_ids=sorted(frame[entity].unique().tolist()),
        early_stop_fit_ids=sorted(a.tolist()),early_stop_valid_ids=sorted(b.tolist()),
        early_stop_source='outer training entities only; preprocessing fit on inner train; refit outer train at selected epochs',
        feature_columns=columns,selected_epochs=selected,max_epochs=max_epochs,patience=patience,batch_size=batch,
        learning_rate=.001,weight_decay=.01,dropout=.1,seed=0,inner_validation_loss=history,
        duration_seconds=time.perf_counter()-start,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)
    return TorchFitted(kind,columns,imp,scaler,weights,center,scale,transform,classification,audit)

def capacity_sequences(frame,config):
    """Only the same observed summary positions as the accepted feature window."""
    from .features import FeatureCache,WINDOWS,despike
    from .storage import ROOT
    curves=pd.read_csv(ROOT/'artifacts/m1_baseline/cycle_audit.csv')
    last=WINDOWS[config.window][1];rows=[]
    for r in frame.to_dict('records'):
        c=curves[(curves.cell_id==r['cell_id'])&(curves.processed_index>=0)&(curves.processed_index<last)].sort_values('processed_index')
        q=c.max_Qd_Ah.to_numpy()
        if len(q)!=last:raise ValueError('观测窗容量序列长度不一致')
        if config.despike_capacity:q=despike(q)[0]
        rows.append({**{k:r[k] for k in ('cell_id','split','y_true')},**{f'capacity_step_{i:03}':float(v) for i,v in enumerate(q)}})
    return pd.DataFrame(rows)
