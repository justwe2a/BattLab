"""Pure recomputation from saved logits/predictions, no model execution."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax,logsumexp
from sklearn.metrics import f1_score,balanced_accuracy_score

def ece(probabilities,labels,bins=10):
    p=np.asarray(probabilities);y=np.asarray(labels);confidence=p.max(1);correct=p.argmax(1)==y
    value=0.
    for i in range(bins):
        mask=(confidence>=i/bins)&(confidence<(i+1)/bins) if i<bins-1 else (confidence>=i/bins)&(confidence<=1)
        if mask.any():value+=mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    return float(value)

def temperature(logits,labels):
    z=np.asarray(logits,dtype=float);y=np.asarray(labels)
    def nll(log_t):
        scaled=z/np.exp(log_t)
        return float(np.mean(logsumexp(scaled,axis=1)-scaled[np.arange(len(y)),y]))
    result=minimize_scalar(nll,bounds=(-3,3),method='bounded')
    return float(np.exp(result.x))

def select_threshold(confidence,correct):
    c=np.asarray(confidence);y=np.asarray(correct,dtype=bool)
    if y.all():return 0.
    if not y.any():return 1.000001
    candidates=np.r_[0.,np.unique(c),1.000001]
    return float(max(candidates,key=lambda t:(balanced_accuracy_score(y,c>=t),float((c>=t).mean()))))

def summary(rows):
    from .labels import TIERS,TASKS
    a=np.array([r['gold_tier'] for r in rows]);b=np.array([r['gold_task'] for r in rows])
    pa=np.array([r['tier'] for r in rows]);pb=np.array([r['task_type'] for r in rows]);trap=np.array([r['trap'] for r in rows])
    joint=(a==pa)&(b==pb)
    return dict(n=len(rows),tier_macro_f1=float(f1_score(a,pa,labels=TIERS,average='macro',zero_division=0)),task_macro_f1=float(f1_score(b,pb,labels=TASKS,average='macro',zero_division=0)),joint_accuracy=float(joint.mean()),trap_n=int(trap.sum()),trap_joint_accuracy=float(joint[trap].mean()) if trap.any() else None,trap_quick_accuracy=float((pa[trap]=='quick').mean()) if trap.any() else None)
