"""Independent classification metrics read only persisted scores and labels."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix

def classification_metrics(frame,include_brands=True):
    y=frame.y_true.to_numpy(int);p=frame.y_pred.to_numpy(int);score=frame.y_score.to_numpy(float)
    if not set(y)<= {0,1} or not set(p)<= {0,1} or not np.isfinite(score).all():raise ValueError('Invalid classification predictions')
    if not np.array_equal(p,(score>=frame.threshold.to_numpy()).astype(int)):raise ValueError('Frozen threshold disagrees with predictions')
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel();pos=int(tp+fn);neg=int(tn+fp);both=pos>0 and neg>0
    reasons={}
    if not both:reasons.update(AUROC='evaluation has only one class',PR_AUC='evaluation has only one class')
    if not pos:reasons.update(Recall='no positive support',FNR='no positive support',F1='no positive support')
    if not neg:reasons['FPR']='no negative support'
    result=dict(n=len(frame),AUROC=float(roc_auc_score(y,score)) if both else None,
        PR_AUC=float(average_precision_score(y,score)) if both else None,
        F1=float(2*tp/(2*tp+fp+fn)) if pos else None,Recall=float(tp/pos) if pos else None,
        FNR=float(fn/pos) if pos else None,FPR=float(fp/neg) if neg else None,
        confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]],positive_support=pos,negative_support=neg,reasons=reasons,threshold=float(frame.threshold.iloc[0]) if frame.threshold.nunique()==1 else None,by_brand={})
    if include_brands and 'brand' in frame:
        result['by_brand']={str(brand):classification_metrics(g,False) for brand,g in frame.groupby('brand')}
    return result

def recompute_fault(path):
    frame=pd.read_csv(path,float_precision="round_trip")
    key='segment_id' if 'segment_id' in frame else 'vehicle_id'
    if frame.duplicated(['split',key]).any():raise ValueError('Duplicate prediction identity')
    if frame.groupby('vehicle_id').split.nunique().max()>1:raise ValueError('Vehicle crosses evaluation splits')
    return {str(split):classification_metrics(group) for split,group in frame.groupby('split')}

def aggregate(frame,rule):
    rows=[]
    for (vehicle,split),g in frame.groupby(['vehicle_id','split'],sort=True):
        if g.y_true.nunique()!=1 or g.fold.nunique()!=1:raise ValueError('Inconsistent vehicle labels/folds')
        # A constant prior must remain exactly constant regardless of segment count.
        # Summation rounding otherwise introduces a spurious ranking for Dummy.
        if rule not in ('q90','mean'):raise ValueError('Unknown vehicle aggregation')
        score=float(g.y_score.iloc[0]) if g.y_score.nunique()==1 else float(g.y_score.quantile(.9)) if rule=='q90' else float(g.y_score.mean())
        rows.append(dict(vehicle_id=vehicle,brand=str(g.brand.iloc[0]) if 'brand' in g else vehicle.split(':')[0],split=split,fold=int(g.fold.iloc[0]),n_segments=len(g),y_true=int(g.y_true.iloc[0]),y_score=score))
    return pd.DataFrame(rows)

def choose_threshold(oof,objective='f1'):
    if objective not in ('f1','f2'):raise ValueError('Unknown threshold objective')
    if set(oof.split)!={'cv5_oof'}:raise ValueError('Threshold selection only accepts training OOF vehicles')
    if oof.vehicle_id.duplicated().any() or oof.y_true.nunique()!=2:raise ValueError('Need unique OOF vehicles of both classes')
    best=None
    for threshold in sorted(oof.y_score.unique()):
        trial=oof.assign(threshold=float(threshold),y_pred=(oof.y_score>=threshold).astype(int))
        metrics=classification_metrics(trial);tn,fp=metrics['confusion_matrix'][0];fn,tp=metrics['confusion_matrix'][1]
        beta2=4 if objective=='f2' else 1
        score=(1+beta2)*tp/((1+beta2)*tp+beta2*fn+fp) if tp+fn else 0
        rank=(score,metrics['Recall'],float(threshold))
        if best is None or rank>best[0]:best=(rank,float(threshold))
    return best[1]
