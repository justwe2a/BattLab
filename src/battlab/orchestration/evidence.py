"""Spot clear numeric conflicts without banning numbers or domain explanations."""
import math
import re

def numeric_evidence(value):
    result=[]
    if isinstance(value,dict):
        for v in value.values():result.extend(numeric_evidence(v))
    elif isinstance(value,list):
        for v in value:result.extend(numeric_evidence(v))
    elif isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):result.append(float(value))
    return result

def conflicts(text,evidence):
    """Only check explicit measured claims, allowing normal precision rounding.

    Not a general fact checker: citations, years, suggestions and physical discussion
    are not treated as fabricated metrics. Quantitative tables remain authoritative.
    """
    text=re.sub(r'[*`]', '',text).replace('−','-')
    numbers=numeric_evidence(evidence)+[1.1,5,10,11,100,101,.8,80,20,0]
    def by_key(value,key):
        values=[]
        if isinstance(value,dict):
            for k,v in value.items():
                if k.lower()==key.lower() and isinstance(v,(float,int)):values.append(float(v))
                else:values.extend(by_key(v,key))
        elif isinstance(value,list):
            for v in value:values.extend(by_key(v,key))
        return values
    claims=re.findall(r'(RMSE|MAE|MAPE|容量(?:值)?|capacity|样本数|\bn)\s*(?:为|是|=|:|：|of|is)?\s*(?:约|≈|about|approximately)?\s*(-?\d+(?:\.\d+)?)',text,re.I)
    bad=[]
    if evidence.get('snapshot',{}).get('dataset_id')=='MATR' and re.search(r'电芯来自.{0,15}车|同一辆车内的电芯|电芯.{0,8}共享装配与历史',text):
        bad.append('MATR 是实验室循环电芯，没有车辆归属；不能编造车辆分组')
    for name,s in claims:
        key={'mape':'MAPE_percent','样本数':'n'}.get(name.lower(),name)
        candidates=by_key(evidence,key) if name.lower() in ('rmse','mae','mape','n','样本数') else numbers
        if candidates and not any(abs(float(s)-n)<=max(.5*10**(-len(s.split('.')[1]) if '.' in s else 0),abs(n)*.0001) for n in candidates):bad.append(f'{name}={s}')
    feature_counts=by_key(evidence,'n_features')
    for count in re.findall(r'(\d+)\s*维(?:传感器|统计|输入)?特征',text):
        if feature_counts and int(count) not in feature_counts:bad.append(f'特征维数={count}，实际={feature_counts}')
    return bad
