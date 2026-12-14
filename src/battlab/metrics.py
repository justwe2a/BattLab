"""Independent prediction-file evaluation; never consumes model/scaler objects."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from .schemas import Metrics

def read_predictions(path, **kwargs):
    """Keep user-supplied identifiers such as 01, 1 and 001 distinct."""
    import pandas as pd
    return pd.read_csv(path, dtype={'cell_id': str, 'sample_id': str}, **kwargs)

def recompute(path):
    with Path(path).open(encoding="utf-8") as header:
        if "y_score" in next(csv.reader(header)):
            from .fault_metrics import recompute_fault
            return recompute_fault(path)
    groups=defaultdict(list)
    with Path(path).open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):groups[row['split']].append(row)
    result={}
    for split,rows in groups.items():
        key='sample_id' if 'sample_id' in rows[0] else 'cell_id'
        if len({r[key] for r in rows})!=len(rows):raise ValueError('重复样本预测')
        differences=[];percent=[]
        for row in rows:
            y,p=float(row['y_true']),float(row['y_pred'])
            if not (math.isfinite(y) and math.isfinite(p) and y>0):raise ValueError('无效预测值')
            differences.append(p-y);percent.append(abs(p-y)/y*100)
        n=len(rows)
        result[split]=Metrics(n=n,RMSE=math.sqrt(math.fsum(d*d for d in differences)/n),
            MAE=math.fsum(map(abs,differences))/n,MAPE_percent=math.fsum(percent)/n).model_dump(exclude_none=True)
        if key=='sample_id':
            cells=defaultdict(list)
            for row,difference in zip(rows,differences): cells[row['cell_id']].append(difference)
            # Equal-cell weighting: average cell MSE before the square root.
            result[split].update(n_cells=len(cells),
                cell_RMSE=math.sqrt(math.fsum(math.fsum(d*d for d in v)/len(v) for v in cells.values())/len(cells)),
                cell_MAE=math.fsum(math.fsum(abs(d) for d in v)/len(v) for v in cells.values())/len(cells))
    if not result:raise ValueError('预测文件为空')
    return result
