import json
import hashlib
import shutil
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from pydantic import Field
from ..schemas import Schema
from ..storage import uid,now,dumps

class Mapping(Schema):
    entity: str | None = None
    target: str | None = None
    cycle: str | None = None
    capacity: str | None = None
    features: list[str] = Field(default_factory=list)

class ImportConfig(Schema):
    sheet: str | None = None
    table_type: Literal['feature_table','cycle_summary'] = 'feature_table'
    mapping: Mapping
    observation_n: int = Field(default=100,ge=3)
    capacity_unit: Literal['Ah','mAh'] | None = None
    target_rule: Literal['column','threshold','last_cycle'] = 'column'
    nominal_capacity_ah: float | None = Field(default=None,gt=0)
    eol_fraction: float = Field(default=.8,gt=0,lt=1)
    name: str = ''

ALIASES={'entity':('cell_id','entity_id','battery_id','id','电芯id','电芯编号','电池编号'),
         'target':('cycle_life','life','target','y_true','寿命','总寿命'),
         'cycle':('cycle','cycle_number','cycle_index','循环','循环号'),
         'capacity':('capacity','capacity_ah','capacity_mah','qd','discharge_capacity','放电容量','容量')}

def table_warnings(frame, mapping, unit):
    """Track which selections each warning describes so remapping can retire it."""
    missing={c:int(frame[c].isna().sum()) for c in frame if frame[c].isna().any()}
    if missing:yield [], f'原表缺失值：{missing}；确认时 ID、标签及所选特征必须完整'
    if mapping.entity and mapping.cycle:
        values=pd.DataFrame({'entity':frame[mapping.entity].astype(str).str.strip(),
                             'cycle':pd.to_numeric(frame[mapping.cycle], errors='coerce')})
        duplicates=int(values.duplicated().sum())
        if duplicates:yield ['entity','cycle'], f'重复实体/循环号：{duplicates} 行，请在源文件修正后重新上传'
        gaps=values.sort_values('cycle').groupby('entity').cycle.diff()
        if gaps.gt(1).any():yield ['entity','cycle'], '存在缺失循环号，不会补造循环，特征基于实际记录'
    for role in ('target','cycle','capacity'):
        column=getattr(mapping,role)
        if column and pd.to_numeric(frame[column],errors='coerce').isna().any():
            yield [role], f'{column} 存在缺失或非数值类型'
    if mapping.capacity and unit=='Ah' and pd.to_numeric(frame[mapping.capacity],errors='coerce').median()>20:
        yield ['capacity','unit'], '容量列标为 Ah 但数值较大，请核对是否为 mAh'

class Ingestion:
    def __init__(self,store):self.store=store

    def upload(self,filename,source):
        suffix=Path(filename).suffix.lower()
        if suffix not in ('.csv','.xlsx'):raise ValueError('仅支持 .csv / .xlsx')
        iid=uid('import');folder=self.store.directory/'imports'/iid;folder.mkdir(parents=True)
        path=folder/('original'+suffix)
        with path.open('wb') as output:shutil.copyfileobj(source,output)
        with path.open('rb') as original:digest=hashlib.file_digest(original,'sha256').hexdigest()
        info={'size_bytes':path.stat().st_size,'sha256':digest,'format':suffix}
        self.store.execute('INSERT INTO imports(id,filename,path,created_at,source_info) VALUES(?,?,?,?,?)',(iid,Path(filename).name,str(path),now(),dumps(info)))
        return {'import_id':iid,'filename':Path(filename).name}

    def read(self,iid,sheet=None):
        row=self.store.get('imports',iid);path=Path(row['path'])
        try:
            if path.suffix=='.xlsx':
                with pd.ExcelFile(path,engine='openpyxl') as book:
                    sheets=book.sheet_names;selected=sheet or sheets[0]
                    if selected not in sheets:raise ValueError('工作表不存在')
                    frame=pd.read_excel(book,sheet_name=selected,dtype=object)
            else:
                sheets=[];selected=None
                try:frame=pd.read_csv(path,dtype=object,encoding='utf-8-sig')
                except UnicodeDecodeError:frame=pd.read_csv(path,dtype=object,encoding='gb18030')
        except (OSError,ValueError) as error:raise ValueError(f'文件解析失败：{error}') from error
        frame.columns=[str(c).strip() for c in frame.columns]
        if frame.empty:raise ValueError('表格没有数据行')
        return row,frame,sheets,selected

    def preview(self,iid,sheet=None):
        row,frame,sheets,selected=self.read(iid,sheet)
        mapping={};ambiguities=[];candidates={}
        for role,names in ALIASES.items():
            matches=[c for c in frame if c.lower().replace(' ','') in names]
            mapping[role]=matches[0] if len(matches)==1 else None
            if len(matches)>1:
                candidates[role]=matches
                ambiguities.append(f'{role} 有多个候选：{matches}，请选择')
        table_type='cycle_summary' if mapping['cycle'] else 'feature_table'
        used={mapping['entity'],mapping['target'],*candidates.get('entity',[]),*candidates.get('target',[])}
        mapping['features']=[] if table_type=='cycle_summary' else [
            c for c in frame if c not in used and pd.to_numeric(frame[c],errors='coerce').notna().all()]
        if mapping['entity'] is None:ambiguities.append('请选择实体 ID 列，不会自动生成 ID')
        if mapping['target'] is None:ambiguities.append('请选择目标寿命列，或明确采用阈值／最后循环标签规则')
        unit=None
        if mapping['capacity'] and table_type=='cycle_summary':
            name=mapping['capacity'].lower()
            unit='mAh' if 'mah' in name else 'Ah' if 'ah' in name else None
            if not unit:ambiguities.append('容量单位未知，请明确 Ah 或 mAh')
        warnings=list(table_warnings(frame,Mapping(**mapping),unit))
        return {'import_id':iid,'filename':row['filename'],'source_info':json.loads(row['source_info']),'sheets':sheets,'sheet':selected,
            'columns':frame.columns.tolist(),'rows':len(frame),'sample':json.loads(frame.head(10).to_json(orient='records')),
            'inferred':{'sheet':selected,'table_type':table_type,'mapping':mapping,'capacity_unit':unit,
                        'observation_n':100,'target_rule':'column','nominal_capacity_ah':None,'eol_fraction':.8,'name':row['filename']},
            'warnings':[msg for _,msg in warnings],'warning_roles':[keys for keys,_ in warnings],
            'ambiguities':ambiguities,'candidates':candidates}

    def confirm(self,iid,config):
        row,frame,_,_=self.read(iid,config.sheet);m=config.mapping
        required=[m.entity]+([m.target] if config.target_rule=='column' else [])
        if config.table_type=='cycle_summary':required += [m.cycle,m.capacity]
        else:
            if config.target_rule!='column':raise ValueError('特征表必须提供目标寿命列')
            if not m.features:raise ValueError('至少选择一个数值特征')
            required+=m.features
        if any(c is None or c not in frame for c in required):raise ValueError('必需列未映射或不存在')
        if len(required)!=len(set(required)):raise ValueError('ID、目标和特征/循环/容量列不能复用')
        if config.table_type=='feature_table':
            m=m.model_copy(update={'cycle':None,'capacity':None})
        else:
            m=m.model_copy(update={'features':[],'target':m.target if config.target_rule=='column' else None})
        config=config.model_copy(update={'mapping':m})
        if frame[m.entity].isna().any() or frame[m.entity].astype(str).str.strip().eq('').any():raise ValueError('实体 ID 缺失')
        data=pd.DataFrame({'cell_id':frame[m.entity].astype(str).str.strip()})
        for column in required[1:]:
            numeric=pd.to_numeric(frame[column],errors='coerce')
            if not np.isfinite(numeric.to_numpy(dtype=float)).all():raise ValueError(f'{column} 有缺失或非有限数值，未生成快照')
        if config.table_type=='feature_table':
            if data.cell_id.duplicated().any():raise ValueError('特征表要求每个实体一行，存在重复 ID')
            data['y_true']=pd.to_numeric(frame[m.target]).to_numpy(dtype=float)
            feature_columns=[f'feature_{i}' for i in range(len(m.features))]
            for key,column in zip(feature_columns,m.features):data[key]=pd.to_numeric(frame[column]).to_numpy(dtype=float)
            curves=None
        else:
            if config.capacity_unit is None:raise ValueError('请确认容量单位 Ah / mAh')
            data['cycle']=pd.to_numeric(frame[m.cycle]).to_numpy(dtype=float)
            data['capacity']=pd.to_numeric(frame[m.capacity]).to_numpy(dtype=float)/(1000 if config.capacity_unit=='mAh' else 1)
            if (data.cycle<0).any() or (data.cycle%1!=0).any():raise ValueError('循环号必须为非负整数')
            if (data.capacity<=0).any():raise ValueError('放电容量必须大于零')
            if data.duplicated(['cell_id','cycle']).any():raise ValueError('存在重复实体/循环号；请先修正源数据')
            if config.target_rule=='column':data['y_true']=pd.to_numeric(frame[m.target]).to_numpy(dtype=float)
            targets=[]
            for cell,g in data.groupby('cell_id',sort=False):
                g=g.sort_values('cycle');observed=g[g.cycle<=config.observation_n]
                if len(observed)<3 or g.cycle.max()<config.observation_n:raise ValueError(f'{cell} 不足指定观测窗，请调小 N 或补充数据')
                if config.target_rule=='column':
                    if g.y_true.nunique()!=1:raise ValueError(f'{cell} 的目标寿命不一致')
                    y=float(g.y_true.iloc[0])
                elif config.target_rule=='last_cycle':y=float(g.cycle.max())
                else:
                    if config.nominal_capacity_ah is None:raise ValueError('阈值标签必须确认额定容量')
                    crossed=g[g.capacity<=config.nominal_capacity_ah*config.eol_fraction]
                    if crossed.empty:raise ValueError(f'{cell} 未达到 EOL 阈值；不会把末循环伪装为 EOL')
                    y=float(crossed.cycle.iloc[0])
                if y<=config.observation_n:raise ValueError(f'{cell} 寿命必须晚于观测窗，防止使用失效后特征')
                targets.append({'cell_id':cell,'y_true':y})
            curves=data[['cell_id','cycle','capacity']].sort_values(['cell_id','cycle'])
            data=pd.DataFrame(targets);feature_columns=['capacity_early','capacity_late','capacity_mean','capacity_std','capacity_slope','capacity_max_minus_early']
        if (data.y_true<=0).any():raise ValueError('目标寿命必须为正数')
        if len(data)<7:raise ValueError('至少需要 7 个实体，以支持固定 80/20 留出与训练部分五折 CV')
        order=np.random.RandomState(0).permutation(len(data));test=order[:int(np.ceil(len(data)*.2))]
        data['split']='train';data.loc[data.index[test],'split']='test'
        sid=uid('dataset');folder=self.store.directory/'datasets'/sid;folder.mkdir(parents=True)
        data.to_parquet(folder/'entities.parquet',index=False)
        if curves is not None:curves.to_parquet(folder/'curves.parquet',index=False)
        card={'dataset_id':sid,'name':config.name or row['filename'],'source_info':json.loads(row['source_info']),'table_type':config.table_type,'entities':len(data),
            'train_cells':int((data.split=='train').sum()),'test_cells':int((data.split=='test').sum()),
            'split':'entity_80_20_seed0','feature_columns':feature_columns,'feature_names':dict(zip(feature_columns,m.features)) if m.features else {},
            'config':config.model_dump(),'target_kind':'total_cycle_life','capacity_unit':'Ah' if curves is not None else None,
            'label_note':'最后记录循环标签（可能右删失），不声称真实 EOL' if config.target_rule=='last_cycle' else '提供的总寿命标签' if config.target_rule=='column' else '首次低于额定容量乘 EOL 比例的记录圈号',
            'phenomena':[msg for _,msg in table_warnings(frame,m,config.capacity_unit)],
            'cloud_data_policy':'本地文件与逐行数据不发送到云端；实验对话仅使用摘要、指标与必要诊断'}
        (folder/'data_card.json').write_text(dumps(card),encoding='utf-8')
        self.store.execute('INSERT INTO dataset_snapshots VALUES(?,?,?,?,?,?)',(sid,iid,card['name'],str(folder),dumps(card),now()))
        return card

    def card(self,sid):return json.loads(self.store.get('dataset_snapshots',sid)['card'])
