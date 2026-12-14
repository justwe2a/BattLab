"""Persistable fold-local estimators, preprocessing and output transforms."""
from dataclasses import dataclass
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler

METADATA = {'cell_id', 'split', 'y_true', 'sample_id', 'observation_cycle',
            'target_cycle', 'feature_max_cycle', 'label_completed'}

def feature_columns(frame, name):
    return ['log_var_delta'] if name == 'variance_linear' else [c for c in frame if c not in METADATA]

@dataclass
class FittedModel:
    estimator: object
    columns: list
    mean: object
    scale: object
    transform: str
    y_mean: float
    y_scale: float
    dtype: object
    audit: dict

    def inputs(self, frame):
        x = frame[self.columns].to_numpy(dtype=self.dtype)
        return (x-self.mean)/self.scale if self.mean is not None else x

    def raw_predict(self, frame):
        return np.asarray(self.estimator.predict(self.inputs(frame)))

    def predict(self, frame):
        p = self.raw_predict(frame)
        return np.exp(p*self.y_scale+self.y_mean) if self.transform == 'log_zscore' else p

def fit_model(name, config, train):
    columns = feature_columns(train, name)
    if name in ('torch_mlp','torch_cnn1d'):
        from .torch_models import fit_torch
        return fit_torch(name,config,train,columns)
    dtype = np.float32 if name == 'variance_linear' else np.float64
    x = train[columns].to_numpy(dtype=dtype)
    y = train.y_true.to_numpy(dtype=dtype)
    audit = dict(fit_cell_ids=train.cell_id.tolist(), feature_columns=columns,
                 x_fit_mean=x.mean(0).astype(float).tolist(), y_fit_mean=float(y.mean()))
    mean = scale = None
    if name == 'variance_linear':
        mean=x.mean(0); scale=np.maximum(x.std(0,ddof=1),1e-8)
        audit['scaler']='sample_zscore'
    elif name in ('ridge','elasticnet'):
        scaler=StandardScaler().fit(x); mean=scaler.mean_; scale=scaler.scale_
        audit['scaler']='StandardScaler'
    else: audit['scaler']='none'
    if mean is not None:
        x=(x-mean)/scale
        audit.update(scaler_mean=mean.astype(float).tolist(),scaler_scale=scale.astype(float).tolist())
    transform=config.target_transform
    if transform=='auto': transform='log_zscore' if name=='variance_linear' else 'none'
    ym=0.; ys=1.
    if transform=='log_zscore':
        if np.any(y<=0): raise ValueError('对数目标变换要求正标签')
        ly=np.log(y); ym=ly.mean(); ys=max(ly.std(ddof=1),1e-8)
        y=(ly-ym)/ys; audit.update(log_y_mean=float(ym),log_y_std=float(ys))
    if name=='dummy': model=DummyRegressor(strategy='mean')
    elif name=='variance_linear': model=LinearRegression()
    elif name=='ridge': model=Ridge(alpha=1.,random_state=0)
    elif name=='elasticnet': model=ElasticNet(alpha=1.,l1_ratio=.5,max_iter=20000,random_state=0)
    elif name=='lightgbm':
        from lightgbm import LGBMRegressor
        model=LGBMRegressor(n_estimators=100,learning_rate=.05,num_leaves=7,
            min_child_samples=5,reg_lambda=1.,verbosity=-1,n_jobs=2,random_state=0)
    elif name=='xgboost':
        from xgboost import XGBRegressor
        model=XGBRegressor(n_estimators=100,max_depth=6,learning_rate=.3,subsample=1.,colsample_bytree=1.,
            reg_alpha=0.,reg_lambda=1.,objective='reg:squarederror',tree_method='hist',device='cpu',n_jobs=2,random_state=0)
    else: raise ValueError(f'不支持的模型：{name}')
    model.fit(x,y)
    audit['model_parameters']={k:('NaN' if isinstance(v,float) and np.isnan(v) else v) for k,v in model.get_params().items()}
    return FittedModel(model,columns,mean,scale,transform,ym,ys,dtype,audit)

def fit_predict(name,config,train,valid):
    fitted=fit_model(name,config,train)
    return fitted.predict(valid),{**fitted.audit,'predict_cell_ids':valid.cell_id.tolist()},fitted.transform
