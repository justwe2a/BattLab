"""Clearly synthetic battery examples for import/UI tests, not scientific evidence."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    folder=Path(__file__).resolve().parents[1]/'data/samples';folder.mkdir(parents=True,exist_ok=True)
    if all((folder/name).exists() for name in ('synthetic_features.csv','synthetic_cycles.xlsx')):
        print(folder);return
    rng=np.random.RandomState(0);features=[];cycles=[]
    for i in range(20):
        cell=f'sample_{i+1:02d}';life=180+12*i
        features.append({'cell_id':cell,'cycle_life':life,'capacity_ah':1.1-rng.uniform(.005,.02),
            'early_slope':-.22/life+rng.normal(0,.00002),'resistance_mohm':20+1000/life+rng.normal(0,.2)})
        for cycle in range(1,life+1):
            capacity=1.1-.22*cycle/life+rng.normal(0,.0005)
            if i==4 and cycle==40:capacity=1.65
            cycles.append({'cell_id':cell,'cycle':cycle,'capacity_mah':capacity*1000,'cycle_life':life})
    pd.DataFrame(features).to_csv(folder/'synthetic_features.csv',index=False)
    with pd.ExcelWriter(folder/'synthetic_cycles.xlsx',engine='openpyxl') as writer:
        pd.DataFrame(cycles).to_excel(writer,sheet_name='cycles',index=False)
        pd.DataFrame({'说明':['合成学习样例，不代表实测电池','容量单位 mAh，额定容量 1.1 Ah','可用观测窗 100；总寿命列为预设标签']}).to_excel(writer,sheet_name='说明',index=False)
    print(folder)

if __name__=='__main__':main()
