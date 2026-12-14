from .execution import emit, checkpoint, Cancelled
"""Vehicle-held-out supervised weak-label baseline; no segment random splits."""
import time
from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from .datasets.ev_fault import load,card,META
from .fault_metrics import aggregate,choose_threshold,recompute_fault,classification_metrics
from .storage import uid,now,dumps
from .schemas import RunView

@dataclass
class FaultModel:
    estimator: object
    imputer: object
    scaler: object
    columns: list
    audit: dict
    def inputs(self,frame):
        x=self.imputer.transform(frame[self.columns].replace([np.inf,-np.inf],np.nan))
        return self.scaler.transform(x) if self.scaler else x
    def predict(self,frame):return np.asarray(self.estimator.predict_proba(self.inputs(frame))[:,1],dtype=np.float64)
    def raw_predict(self,frame):
        x=self.inputs(frame)
        if hasattr(self.estimator,'decision_function'):return self.estimator.decision_function(x)
        if self.estimator.__class__.__name__.startswith('XGB'):return self.estimator.predict(x,output_margin=True)
        return self.estimator.predict(x,raw_score=True)

def fit(name,frame,config=None):
    columns=[c for c in frame if c not in META]
    if name=='torch_mlp':
        from .torch_models import fit_torch
        from .schemas import ExperimentConfig
        return fit_torch(name,config or ExperimentConfig(),frame,columns,True)
    imputer=SimpleImputer(strategy='median',keep_empty_features=True)
    x=imputer.fit_transform(frame[columns].replace([np.inf,-np.inf],np.nan));y=frame.y_true.to_numpy()
    scaler=StandardScaler().fit(x) if name=='logistic_regression' else None
    if scaler:x=scaler.transform(x)
    if name=='dummy':estimator=DummyClassifier(strategy='prior')
    elif name=='logistic_regression':estimator=LogisticRegression(class_weight='balanced',random_state=0,max_iter=2000)
    elif name=='xgboost':
        from xgboost import XGBClassifier
        estimator=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,reg_lambda=1,n_jobs=2,random_state=0,scale_pos_weight=float((y==0).sum()/(y==1).sum()),eval_metric='logloss')
    elif name=='lightgbm':
        from lightgbm import LGBMClassifier
        estimator=LGBMClassifier(n_estimators=100,num_leaves=7,learning_rate=.05,min_child_samples=20,reg_lambda=1,class_weight='balanced',n_jobs=2,random_state=0,verbosity=-1)
    else:raise ValueError('EV supports dummy / logistic_regression / xgboost / lightgbm')
    estimator.fit(x,y)
    return FaultModel(estimator,imputer,scaler,columns,dict(fit_vehicle_ids=sorted(frame.vehicle_id.unique()),fit_rows=len(frame),
        model_parameters={k:(str(v) if isinstance(v,float) and not np.isfinite(v) else v) for k,v in estimator.get_params().items()},positive_segments=int(y.sum()),negative_segments=int((y==0).sum()),imputation='training median',scaling='training StandardScaler' if scaler else 'none'))

def split_frame(frame,test_fraction):
    vehicles=frame[['vehicle_id','brand','y_true']].drop_duplicates().sort_values('vehicle_id').reset_index(drop=True)
    train,test=train_test_split(vehicles,test_size=test_fraction,stratify=vehicles.brand+":"+vehicles.y_true.astype(str),random_state=0)
    result=frame.copy();result['split']=np.where(result.vehicle_id.isin(train.vehicle_id),'train','test')
    k=min(5,int(train.groupby(['brand','y_true']).size().min()))
    if k<2:raise ValueError('Too few training vehicles for stratified CV; choose a larger brand scope')
    return result,train.reset_index(drop=True),test.reset_index(drop=True),k

def run_fault(store,eid,bid,config):
    if config.dataset_id!='ev_zhang2023' or config.target_kind!='fault_presence':raise ValueError('EV dataset requires fault_presence')
    if config.despike_capacity or config.target_transform not in ('none','auto'):raise ValueError('EV classification does not use capacity despiking or target transforms')
    if any(m not in ('dummy','logistic_regression','xgboost','lightgbm','torch_mlp') for m in config.models):raise ValueError('Unsupported EV classifier')
    config=config.model_copy(update={'window':'provided_features','target_transform':'none','observation_n':None})
    emit('loading_features')
    started=time.perf_counter();frame,vehicles,test_vehicles,k=split_frame(load(config.ev_scope),config.test_fraction)
    load_time=time.perf_counter()-started;train=frame[frame.split=='train'];test=frame[frame.split=='test'];results=[]
    splits=list(StratifiedKFold(k,shuffle=True,random_state=0).split(vehicles,vehicles.brand+":"+vehicles.y_true.astype(str)))
    for name in dict.fromkeys(config.models):
        emit('model_started', model=name)
        rid=uid('run');folder=store.directory/eid/bid/rid;folder.mkdir(parents=True)
        store.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)',(rid,eid,bid,name,'running',dumps(config.model_dump()),None,str(folder),now()))
        started=time.perf_counter();rows=[];folds=[]
        try:
            for fold,(a,b) in enumerate(splits):
                emit('cv_fold', model=name, current=fold+1, total=k)
                fit_ids=vehicles.iloc[a].vehicle_id;valid_ids=vehicles.iloc[b].vehicle_id
                fit_frame=train[train.vehicle_id.isin(fit_ids)];valid=train[train.vehicle_id.isin(valid_ids)]
                fitted=fit(name,fit_frame,config);joblib.dump(fitted,folder/f'fold_{fold}.joblib')
                rows.append(valid[['vehicle_id','brand','segment_id','y_true']].assign(split='cv5_oof',fold=fold,y_score=fitted.predict(valid)))
                folds.append(dict(fold=fold,**fitted.audit,predict_vehicle_ids=sorted(valid_ids.tolist())))
            oof_segments=pd.concat(rows,ignore_index=True);oof=aggregate(oof_segments,config.vehicle_aggregation)
            threshold=choose_threshold(oof,config.threshold_objective) # test features and labels are not arguments
            thresholds={str(brand):choose_threshold(g,config.threshold_objective) for brand,g in oof.groupby('brand')} if config.threshold_scope=='per_brand' else {str(b):threshold for b in oof.brand.unique()}
            test_fit=None
            if config.eval_mode=='cv5_and_test':
                emit('test_fit', model=name)
                fitted=fit(name,train,config);joblib.dump(fitted,folder/'model.joblib');test_fit=fitted.audit
                if hasattr(fitted,'weights'):
                    import torch
                    torch.save(fitted.weights,folder/'weights.pt')
                rows.append(test[['vehicle_id','brand','segment_id','y_true']].assign(split='test',fold=-1,y_score=fitted.predict(test)))
            emit('evaluating_metrics', model=name)
            segments=pd.concat(rows,ignore_index=True);pred=aggregate(segments,config.vehicle_aggregation)
            for f in (segments,pred):
                f['threshold']=f.brand.map(thresholds);f['y_pred']=(f.y_score>=f.threshold).astype(int)
            segments.to_csv(folder/'segment_predictions.csv',index=False);pred.to_csv(folder/'predictions.csv',index=False)
            metrics=recompute_fault(folder/'predictions.csv');segment_metrics=recompute_fault(folder/'segment_predictions.csv')
            for split,g in pred.groupby('split'):
                if metrics[split]!=classification_metrics(g):raise ValueError('Independent classification metric mismatch')
            frame.to_parquet(folder/'features.parquet',index=False)
            protocol=dict(score_dtype='float64 before aggregation, threshold comparison and CSV serialization',target_kind='fault_presence',aggregation=config.vehicle_aggregation,cv_folds=k,seed=0,test_fraction=config.test_fraction,
                train_vehicles=vehicles.to_dict('records'),test_vehicles=test_vehicles.to_dict('records'),threshold=threshold if config.threshold_scope=='shared' else None,
                threshold_scope=config.threshold_scope,thresholds_by_brand=thresholds,threshold_objective=config.threshold_objective,stratification='vehicle-level (brand,label)',threshold_source=f'training OOF vehicles only; maximize {config.threshold_objective}, then Recall, then threshold',threshold_vehicle_ids=sorted(oof.vehicle_id.tolist()),
                cv_note='OOF threshold metrics are development estimates after threshold selection; not an unbiased nested-CV estimate',
                pr_auc_definition='average_precision_score (step-wise AP)',label_note=card(config.ev_scope)['label_note'],
                training_note='supervised segment classifier uses vehicle-inherited weak labels; this is not a reproduction of DyAD')
            duration=time.perf_counter()-started
            meta=dict(run_id=rid,model=name,config=config.model_dump(),folds=folds,test_fit=test_fit,task_protocol=protocol,
                segment_metrics=segment_metrics,dataset_card=card(config.ev_scope),feature_load_seconds=load_time,duration_seconds=duration)
            for filename,value in [('run.json',meta),('metrics.json',metrics),('segment_metrics.json',segment_metrics),('diagnostics.json',{})]:
                (folder/filename).write_text(dumps(value),encoding='utf-8')
            result=RunView(run_id=rid,branch_id=bid,model=name,config=config,metrics=metrics,target_transform_resolved='none',duration_seconds=duration,
                cache_hit=True,test_exposed=config.eval_mode=='cv5_and_test')
            result.artifact_ids=[store.add_artifact(eid,bid,p.name,p,rid)['artifact_id'] for p in folder.iterdir()]
            store.execute('UPDATE runs SET status=?,result=? WHERE id=?',('completed',dumps(result.model_dump()),rid));results.append(result)
        except Exception as e:
            store.execute('UPDATE runs SET status=?,result=? WHERE id=?',('cancelled' if isinstance(e,Cancelled) else 'failed',dumps({'error':str(e)}),rid));raise
    return results
