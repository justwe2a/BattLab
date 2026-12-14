"""Frozen model access and immutable analysis artifacts shared by M4 tools."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .metrics import read_predictions
from .modeling import fit_model
from .schemas import ExperimentConfig
from .storage import uid, dumps

class RunData:
    def __init__(self, registry, run_id, context):
        self.row,self.run=registry.get_run(run_id,context)
        self.path=Path(self.row['path'])
        self.frame=pd.read_parquet(self.path/'features.parquet')
        self.predictions=read_predictions(self.path/'predictions.csv')
        self.meta=json.loads((self.path/'run.json').read_text(encoding='utf-8'))
        self.train=self.frame[self.frame.split=='train'].reset_index(drop=True)
        self.test=self.frame[self.frame.split=='test'].reset_index(drop=True)
        self.key='sample_id' if 'sample_id' in self.frame else 'cell_id'
        self.config=ExperimentConfig.model_validate(self.meta['config'])

    def partitions(self,evaluation):
        if evaluation not in self.run.metrics: raise ValueError('该运行没有所选评估集')
        pred=self.predictions[self.predictions.split==evaluation]
        for fold,rows in pred.groupby('fold',sort=True):
            if evaluation=='test': train=self.train; pool=self.test; filename='model.joblib'
            else:
                ids=set(self.meta['folds'][int(fold)]['fit_cell_ids'])
                train=self.train[self.train.cell_id.isin(ids)];pool=self.train
                filename=f'fold_{int(fold)}.joblib'
            valid=pool.set_index(self.key,drop=False).loc[rows[self.key]].reset_index(drop=True)
            path=self.path/filename
            # Only load platform-owned artifacts. Older accepted runs can be reproduced
            # without changing their artifacts, and must match their saved predictions.
            fitted=joblib.load(path) if path.exists() else fit_model(self.run.model,self.config,train)
            if not np.allclose(fitted.predict(valid),rows.y_pred,rtol=1e-5,atol=1e-4):
                raise ValueError('模型与已保存预测不一致，请创建新运行再分析')
            yield int(fold),fitted,train,valid,('saved_frozen_model' if path.exists() else 'reconstructed_and_verified')

def analysis_folder(store,ctx,kind):
    path=store.directory/ctx.experiment_id/ctx.branch_id/'analyses'/uid(kind)
    path.mkdir(parents=True)
    return path

def save_analysis(store,ctx,folder,result,run_id=None):
    (folder/'analysis.json').write_text(dumps(result),encoding='utf-8')
    artifacts=[]
    for path in folder.iterdir():
        artifacts.append(store.add_artifact(ctx.experiment_id,ctx.branch_id,
            path.stem if path.suffix=='.png' else result['kind'],path,run_id))
    return {**result,'artifacts':artifacts}

def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt
