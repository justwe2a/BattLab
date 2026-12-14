"""Fixed worker scaffold. It never receives evaluation labels or scoring code."""
import sys
from pathlib import Path
import json
import traceback
import importlib.util

def main():
    import pandas as pd
    import numpy as np
    spec=importlib.util.spec_from_file_location('custom_module',Path('custom_module.py').resolve())
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    train=pd.read_parquet('train.parquet');apply=pd.read_parquet('apply.parquet')
    y=train.pop('y_train').to_numpy();train_ids=train.pop('entity_id');train.pop('sample_id')
    ids=apply.pop('sample_id');apply_entities=apply.pop('entity_id')
    fit_index,apply_index=train.index.copy(),apply.index.copy()
    if hasattr(module,'engineer_observations'):
        histories=[[pd.DataFrame(x) for x in json.loads(Path(f'history_{part}.json').read_text(encoding='utf-8'))] for part in ('fit','apply')]
        train,apply=module.engineer_observations(train.copy(),apply.copy(),*histories)
    if hasattr(module,'engineer_features'):
        train,apply=module.engineer_features(train.copy(),apply.copy())
    if len(train)!=len(y) or len(apply)!=len(ids):raise ValueError('特征工程不能删改样本行数或顺序')
    if not train.index.equals(fit_index) or not apply.index.equals(apply_index):raise ValueError('特征工程必须保留输入行索引和顺序')
    if not train.columns.equals(apply.columns):raise ValueError('训练与应用特征列必须一致')
    config=json.loads(Path('worker.json').read_text())
    transform=config.get('target_transform')=='log_zscore' and not config['classification']
    center=0.;scale=1.
    if transform:
        if (y<=0).any():raise ValueError('对数目标要求正值')
        y=np.log(y);center=float(y.mean());scale=max(float(y.std()),1e-8);y=(y-center)/scale
    model=module.build_model();model.fit(train,y)
    if config['classification']:
        predictions=np.asarray(model.predict_proba(apply))[:,1]
    else:predictions=np.asarray(model.predict(apply)).reshape(-1)
    if transform:predictions=np.exp(predictions*scale+center)
    if len(predictions)!=len(ids) or not np.isfinite(predictions).all():raise ValueError('预测长度或有限性不符合契约')
    pd.DataFrame({'sample_id':ids,'prediction':predictions}).to_csv('predictions.csv',index=False)
    if config['classification'] and hasattr(module,'aggregate_vehicle_scores'):
        scores=module.aggregate_vehicle_scores(pd.DataFrame({'vehicle_id':apply_entities,'sample_id':ids,'y_score':predictions}))
        scores[['vehicle_id','y_score']].to_csv('vehicle_scores.csv',index=False)
    Path('worker_status.json').write_text(json.dumps({'rows':len(ids),'train_entities':len(set(train_ids)), 'evaluation_labels_present':False}))

if __name__=='__main__':
    with open('worker.log','w',encoding='utf-8',buffering=1) as log:
        sys.stdout=sys.stderr=log
        try:main()
        except Exception:traceback.print_exc();sys.exit(1)
