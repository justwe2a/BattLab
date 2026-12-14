"""One experiment-facing dataset interface for MATR and imported snapshots."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .service import Ingestion
from ..features import FeatureCache,despike,paths
from ..storage import ROOT

class Datasets:
    def __init__(self,store):self.store=store;self.imports=Ingestion(store);self.matr=FeatureCache()

    def catalog_card(self,sid):
        if sid=='ev_zhang2023':
            from ..datasets.ev_fault import CACHE
            if not all((CACHE/brand/file).is_file() for brand in ('brand2','brand3')
                       for file in ('audit.json','segments.parquet','vehicles.parquet')):
                return dict(dataset_id=sid,name='EV 故障检测（Zhang 2023）',table_type='ev_segments',
                    available=False,unavailable_reason='EV 数据待准备。请按安装文档放入官方归档并生成 Parquet 缓存，或先导入样例表格。')
        card=self.card(sid)
        if sid=='MATR' and not all(p.is_file() for p in (
            *paths().values(),ROOT/'artifacts/m1_baseline/features.csv',ROOT/'artifacts/m1_baseline/cycle_audit.csv'
        )):
            return dict(card,available=False,unavailable_reason='MATR 数据待准备。请按安装文档放入两批 .mat 并生成特征与循环审计文件，或先导入样例表格。')
        return dict(card,available=True)

    def card(self,sid):
        if sid=='ev_zhang2023':
            from ..datasets.ev_fault import card
            return card()
        if sid!='MATR':return self.imports.card(sid)
        return {'dataset_id':'MATR','name':'MATR · 官方基准','table_type':'matr','entities':83,
            'train_cells':41,'test_cells':42,'split':'official_41_42','nominal_capacity_ah':1.1,
            'label_note':'41 个末记录+1补齐标签，42 个观察到 EOL；目标为总寿命',
            'phenomena':['容量尖峰；主测试已在 M1 用于诊断'],'config':{'observation_n':101}}

    def load(self,config):
        if config.dataset_id=='MATR':return self.matr.load(config.window,config.despike_capacity)
        started=time.perf_counter();card=self.card(config.dataset_id)
        if 'variance_linear' in config.models:raise ValueError('导入表没有 Q(V)，支持 dummy / ridge / xgboost')
        row=self.store.get('dataset_snapshots',config.dataset_id);folder=Path(row['path'])
        n=config.observation_n or card['config']['observation_n']
        cache=folder/f'features_n{n}_spike{int(config.despike_capacity)}.parquet'
        data=pd.read_parquet(folder/'entities.parquet');events={c:[] for c in data.cell_id}
        if card['table_type']=='feature_table':
            if config.despike_capacity:raise ValueError('特征表没有原始容量，不能执行容量去尖峰')
            return data,events,True,time.perf_counter()-started
        curves=pd.read_parquet(folder/'curves.parquet')
        nominal=card['config']['nominal_capacity_ah']
        if config.despike_capacity and nominal is None:raise ValueError('去尖峰需要在导入时明确额定容量，不能假定自定义电池为 1.1 Ah')
        # Small per-cell statistics, never reads future capacity into a feature.
        rows=[]
        for row in data.to_dict('records'):
            c=curves[curves.cell_id==row['cell_id']];early=c[c.cycle<=n]
            if len(early)<3 or c.cycle.max()<n or row['y_true']<=n:raise ValueError(f"{row['cell_id']} 的观测窗无效或晚于寿命")
            q=early.capacity.to_numpy()
            if nominal:
                clean,anomalies=despike(q,nominal)
                for event in anomalies:event['recorded_cycle']=float(early.iloc[event['index']].cycle)
                events[row['cell_id']]=anomalies
                if config.despike_capacity:q=clean
            row.update(capacity_early=float(q[0]),capacity_late=float(q[-1]),capacity_mean=float(q.mean()),
                capacity_std=float(q.std(ddof=1)),capacity_slope=float(np.polyfit(early.cycle,q,1)[0]),
                capacity_max_minus_early=float(q.max()-q[0]))
            rows.append(row)
        hit=cache.exists()
        result=pd.read_parquet(cache) if hit else pd.DataFrame(rows)
        if not hit:result.to_parquet(cache,index=False)
        return result,events,hit,time.perf_counter()-started

    def curves(self,sid,cell):
        if sid=='MATR':return self.matr.curves(cell)
        row=self.store.get('dataset_snapshots',sid);path=Path(row['path'])/'curves.parquet'
        if not path.exists():raise ValueError('特征表没有原始容量曲线；可查看预测散点与特征误差')
        frame=pd.read_parquet(path);frame=frame[frame.cell_id==cell]
        if frame.empty:raise ValueError('该数据集中没有此实体')
        return frame.rename(columns={'cycle':'merged_summary_cycle','capacity':'max_Qd_Ah'})
