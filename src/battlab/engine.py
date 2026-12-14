"""Fold-local model fitting, saved predictions, independent metrics and branch runs."""
from .execution import emit, checkpoint, Cancelled
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold,GroupKFold
from .features import FeatureCache,FEATURE_VERSION
from .metrics import recompute
from .storage import uid,now,dumps
from .schemas import RunView
from .ingestion.datasets import Datasets

from .modeling import fit_predict, fit_model
from .trajectories import load_trajectories,task_protocol
import joblib

def prediction_rows(frame,predictions,split,fold):
    extra=[c for c in ('sample_id','observation_cycle','target_cycle','feature_max_cycle','label_completed') if c in frame]
    return [dict(cell_id=r['cell_id'],split=split,fold=fold,y_true=float(r['y_true']),y_pred=float(p),**{c:r[c] for c in extra})
            for r,p in zip(frame.to_dict('records'),predictions)]

class Engine:
    def __init__(self,store,cache=None):
        self.store=store;self.cache=cache or FeatureCache()
        self.datasets=Datasets(store)

    def run(self,eid,bid,config):
        emit('loading_features')
        self.store.scoped('branches',bid,eid)
        if config.target_kind=='fault_presence' or config.dataset_id=='ev_zhang2023':
            from .fault_engine import run_fault
            return run_fault(self.store,eid,bid,config)
        if config.target_kind!='total_life':config=config.model_copy(update={'window':'history_to_t'})
        if config.dataset_id=='MATR' and config.target_kind=='total_life' and config.window not in ('official_11_101','recorded_10_100'):raise ValueError('MATR 需要明确官方或记录圈号窗口')
        if config.dataset_id!='MATR':
            card=self.datasets.card(config.dataset_id)
            config=config.model_copy(update={'window':'provided_features' if card['table_type']=='feature_table' else 'early_n',
                'observation_n':None if card['table_type']=='feature_table' else config.observation_n or card['config']['observation_n']})
        frame,anomalies,hit,load_time=load_trajectories(config) if config.target_kind!='total_life' else (self.cache.load(config.window,config.despike_capacity) if config.dataset_id=='MATR' else self.datasets.load(config))
        train=frame[frame.split=='train'].reset_index(drop=True)
        test=frame[frame.split=='test'].reset_index(drop=True)
        results=[]
        base_frame=frame
        for name in dict.fromkeys(config.models):
            emit('model_started', model=name)
            frame=base_frame
            if name=='torch_cnn1d':
                if config.dataset_id!='MATR' or config.target_kind!='total_life':raise ValueError('CNN1D 仅支持 MATR 早期总寿命')
                from .torch_models import capacity_sequences
                frame=capacity_sequences(base_frame,config)
            train=frame[frame.split=='train'].reset_index(drop=True);test=frame[frame.split=='test'].reset_index(drop=True)
            rid=uid('run');directory=self.store.directory/eid/bid/rid;directory.mkdir(parents=True)
            self.store.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)',
                (rid,eid,bid,name,'running',dumps(config.model_dump()),None,str(directory),now()))
            started=time.perf_counter()
            try:
                predictions=[];folds=[]
                splits=GroupKFold(5).split(train,groups=train.cell_id) if config.target_kind!='total_life' else KFold(5,shuffle=True,random_state=0).split(train)
                for fold,(fit_idx,val_idx) in enumerate(splits):
                    emit('cv_fold', model=name, current=fold+1, total=5)
                    fit,valid=train.iloc[fit_idx],train.iloc[val_idx]
                    fitted=fit_model(name,config,fit)
                    p=fitted.predict(valid);audit={**fitted.audit,"predict_cell_ids":valid.cell_id.tolist()};transform=fitted.transform
                    joblib.dump(fitted,directory/f"fold_{fold}.joblib")
                    folds.append({'fold':fold,**audit})
                    predictions.extend(prediction_rows(valid,p,'cv5_oof',fold))
                test_fit=None
                if config.eval_mode=='cv5_and_test':
                    emit('test_fit', model=name)
                    fitted=fit_model(name,config,train)
                    p=fitted.predict(test);test_fit={**fitted.audit,"predict_cell_ids":test.cell_id.tolist()};transform=fitted.transform
                    joblib.dump(fitted,directory/"model.joblib")
                    if hasattr(fitted,'weights'):
                        import torch
                        torch.save(fitted.weights,directory/'weights.pt')
                    predictions.extend(prediction_rows(test,p,'test',-1))
                emit('evaluating_metrics', model=name)
                pred_frame=pd.DataFrame(predictions)
                pred_frame.to_csv(directory/'predictions.csv',index=False)
                metrics=recompute(directory/'predictions.csv')
                for split,group in pred_frame.groupby('split'):
                    e=group.y_pred.to_numpy()-group.y_true.to_numpy()
                    actual=[np.sqrt(np.mean(e*e)),np.mean(abs(e)),np.mean(abs(e)/group.y_true.to_numpy())*100]
                    stored=[metrics[split][k] for k in ('RMSE','MAE','MAPE_percent')]
                    if not np.allclose(actual,stored,rtol=1e-12,atol=1e-9):raise ValueError('落盘指标核验不一致')
                duration=time.perf_counter()-started
                result=RunView(run_id=rid,branch_id=bid,model=name,config=config,metrics=metrics,
                    target_transform_resolved=transform,duration_seconds=duration,cache_hit=hit,
                    test_exposed=config.eval_mode=='cv5_and_test')
                # A copy makes diagnostics independent of future cache refreshes.
                frame.to_parquet(directory/'features.parquet',index=False)
                for filename,value in [('metrics.json',metrics),('diagnostics.json',anomalies),
                    ('run.json',{'run_id':rid,'experiment_id':eid,'branch_id':bid,'model':name,
                     'config':config.model_dump(),'task_protocol':task_protocol(config) if config.target_kind!='total_life' else {'target_kind':'total_life','unit':'cycles'},'seed':0,'feature_version':'trajectory_v1' if config.target_kind!='total_life' else FEATURE_VERSION,
                     'folds':folds,'test_fit':test_fit,'feature_load_seconds':load_time,
                     'target_transform_resolved':transform,'duration_seconds':duration,
                     'capacity_rule':'isolated deviation > 0.10*Cnom; stable neighbours < 0.05*Cnom; interpolate only inside observation window',
                     'dataset_card':self.datasets.card(config.dataset_id),
                     'evaluation_note':f'cv5_oof: {len(train)} samples / {train.cell_id.nunique()} training cells; test: {len(test)} samples / {test.cell_id.nunique()} held-out cells'})]:
                    (directory/filename).write_text(dumps(value),encoding='utf-8')
                result.artifact_ids=[self.store.add_artifact(eid,bid,p.name,p,rid)['artifact_id'] for p in directory.iterdir()]
                self.store.execute('UPDATE runs SET status=?,result=? WHERE id=?',('completed',dumps(result.model_dump()),rid))
                results.append(result)
            except Exception as error:
                self.store.execute('UPDATE runs SET status=?,result=? WHERE id=?',('cancelled' if isinstance(error,Cancelled) else 'failed',dumps({'error':str(error)}),rid))
                raise
        return results
