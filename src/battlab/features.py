"""MATR configuration-keyed features; per-cell processing uses no future cycles."""
import json
import threading
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew,kurtosis
from .storage import ROOT
from .datasets.matr import MATRStore

FEATURE_VERSION='v2'
FEATURE_COLUMNS=['log_var_delta','log_abs_min_delta','mean_delta','skew_delta','kurtosis_delta',
                 'capacity_early','capacity_late','capacity_max_minus_early','capacity_mean',
                 'capacity_std','capacity_slope','capacity_intercept']
WINDOWS={'official_11_101':(10,100),'recorded_10_100':(9,99)}
_lock=threading.RLock()

def despike(values, nominal=1.1):
    """Isolated deviation >10% Cnom, with stable immediate neighbours (<5% Cnom).

    Detection is simultaneous on original values. Endpoints are never interpolated.
    Only the supplied observed window is inspected; there is no dataset-level fit.
    """
    raw=np.asarray(values,dtype=float); cleaned=raw.copy(); events=[]
    for i in range(1,len(raw)-1):
        neighbours=np.concatenate([raw[max(0,i-2):i],raw[i+1:min(len(raw),i+3)]])
        median=float(np.median(neighbours))
        if abs(raw[i]-median)>.10*nominal and max(abs(raw[i-1]-median),abs(raw[i+1]-median))<.05*nominal:
            cleaned[i]=(raw[i-1]+raw[i+1])/2
            events.append({'index':i,'original_Ah':float(raw[i]),'replacement_Ah':float(cleaned[i]),
                           'neighbour_median_Ah':median})
    return cleaned,events

def smooth(values):
    return np.array([np.median(values[max(0,i-10):min(len(values),i+11)]) for i in range(len(values))])

def paths():
    return {1:ROOT/'data/raw/matr/MATR_batch_20170512.mat',2:ROOT/'data/raw/matr/MATR_batch_20170630.mat'}

def delta_q(cell,window):
    early,late=WINDOWS[window]
    with MATRStore(paths()) as store:
        view=store.view(cell)
        a=store.values(view.cycle_data.location(early-1),'Qdlin')
        b=store.values(view.cycle_data.location(late-1),'Qdlin')
        file=store.groups(cell)[0];index=int(cell.split('c')[1])
        voltage=np.asarray(file[file['batch']['Vdlin'][index,0]]).ravel()
        if len(voltage)!=len(a):raise ValueError(f'Qdlin/Vdlin 实际形状不一致: {a.shape}/{voltage.shape}')
        return voltage,b-a

class FeatureCache:
    def __init__(self,directory=None):
        self.directory=Path(directory or ROOT/'artifacts/feature_cache')
        self.directory.mkdir(parents=True,exist_ok=True)

    def curves(self,cell):
        frame=pd.read_csv(ROOT/'artifacts/m1_baseline/cycle_audit.csv')
        result=frame[(frame.cell_id==cell)&(frame.processed_index>=0)].copy()
        if result.empty:raise ValueError(f'未知电芯: {cell}')
        return result

    def load(self,window,despike_capacity):
        started=time.perf_counter()
        key=f'{FEATURE_VERSION}_{window}_despike{int(despike_capacity)}'
        table_path=self.directory/(key+'.parquet');meta_path=self.directory/(key+'.json')
        sources=[ROOT/'artifacts/m1_baseline/features.csv',ROOT/'artifacts/m1_baseline/cycle_audit.csv',*paths().values()]
        signature=[{'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in sources]
        with _lock:
            if table_path.exists() and meta_path.exists():
                meta=json.loads(meta_path.read_text(encoding='utf-8'))
                if meta['sources']==signature:
                    return pd.read_parquet(table_path),meta['anomalies'],True,time.perf_counter()-started
            base=pd.read_csv(sources[0]);curves=pd.read_csv(sources[1])
            early,late=WINDOWS[window];rows=[];diagnostics={}
            with MATRStore(paths()) as store:
                for row in base.to_dict('records'):
                    cell=row['cell_id']
                    c=curves[(curves.cell_id==cell)&(curves.processed_index>=0)&(curves.processed_index<late)]
                    raw=c.max_Qd_Ah.to_numpy();cleaned,events=despike(raw)
                    for event in events:event['recorded_cycle']=float(c.iloc[event['index']].merged_summary_cycle)
                    diagnostics[cell]=events
                    q=cleaned if despike_capacity else raw
                    if window=='official_11_101':
                        # Reuse verified M1 delta-Q statistics exactly, including float32 feature.
                        features={name:row[name] for name in FEATURE_COLUMNS[:5]}
                    else:
                        view=store.view(cell)
                        delta=store.values(view.cycle_data.location(late-1),'Qdlin')-store.values(view.cycle_data.location(early-1),'Qdlin')
                        delta=smooth(delta);delta=delta[~np.isnan(delta)]
                        features={'log_var_delta':float(np.float32(np.log10(delta.var(ddof=1)+1e-8))),
                            'log_abs_min_delta':float(np.log10(abs(delta.min())+1e-8)),
                            'mean_delta':float(delta.mean()),'skew_delta':float(skew(delta,bias=False)),
                            'kurtosis_delta':float(kurtosis(delta,bias=False,fisher=True))}
                    slope,intercept=np.polyfit(c.merged_summary_cycle.to_numpy(),q,1)
                    features.update(capacity_early=float(q[0]),capacity_late=float(q[-1]),
                        capacity_max_minus_early=float(q.max()-q[0]),capacity_mean=float(q.mean()),
                        capacity_std=float(q.std(ddof=1)),capacity_slope=float(slope),capacity_intercept=float(intercept))
                    if not all(np.isfinite(v) for v in features.values()):raise ValueError(f'非有限特征: {cell}')
                    rows.append({'cell_id':cell,'split':row['split'],'y_true':row['y_true'],**features})
            frame=pd.DataFrame(rows)
            frame.to_parquet(table_path,index=False)
            meta_path.write_text(json.dumps({'sources':signature,'anomalies':diagnostics},ensure_ascii=False),encoding='utf-8')
            return frame,diagnostics,False,time.perf_counter()-started
