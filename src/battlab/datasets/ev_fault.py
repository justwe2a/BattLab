"""Stream official Zhang archives into immutable, sensor-only segment features."""
import ctypes
import io
import json
import pickle
import tarfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ..storage import ROOT,dumps

RAW=ROOT/'data/raw/ev_zhang2023'
CACHE=ROOT/'data/processed/ev_zhang2023/v1'
EXPECTED=['volt','current','soc','max_single_volt','min_single_volt','max_temp','min_temp','timestamp']
META={'vehicle_id','segment_id','brand','y_true','original_partition','source_member','charge_segment','split','fold'}

def peak_memory_mib():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (k, ctypes.c_size_t) for k in ("peak_rss", "rss", "peak_paged", "paged",
                                          "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not get_info(process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.peak_rss / 2**20


def decode(blob):
    if blob.startswith(b'PK'):
        import torch
        return torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
    return pickle.loads(blob)

def metadata(path):
    labels={};columns=None;count=0
    with tarfile.open(path,'r|gz') as tf:
        for entry in tf:
            if not entry.isfile():continue
            if entry.name.endswith('column.pkl'):columns=decode(tf.extractfile(entry).read())
            elif '/label/' in entry.name and entry.name.endswith('.csv'):
                table=pd.read_csv(tf.extractfile(entry))
                if not {'car','label'}<=set(table):continue
                for car,label in table[['car','label']].itertuples(index=False,name=None):
                    car=str(int(car));label=int(label)
                    if car in labels and labels[car]!=label:raise ValueError(f'Conflicting vehicle label: {car}')
                    labels[car]=label
            elif entry.name.endswith('.pkl'):count+=1
    if columns!=EXPECTED:raise ValueError(f'Actual columns: {columns}; inspect before extraction')
    return columns,labels,count

def extract(array,columns):
    a=np.asarray(array,float)
    if a.ndim!=2 or a.shape[1]!=len(columns):raise ValueError(f'Actual shape {a.shape}; columns {columns}')
    result={};d={name:a[:,i] for i,name in enumerate(columns)}
    for name in columns[:-1]:
        q=d[name];finite=q[np.isfinite(q)]
        for suffix,value in [('mean',np.mean(finite) if len(finite) else np.nan),('std',np.std(finite) if len(finite) else np.nan),
            ('min',np.min(finite) if len(finite) else np.nan),('max',np.max(finite) if len(finite) else np.nan),
            ('start',q[0]),('end',q[-1]),('change',q[-1]-q[0])]:result[name+'_'+suffix]=float(value)
    for name,values in [('voltage_spread',d['max_single_volt']-d['min_single_volt']),('temperature_spread',d['max_temp']-d['min_temp'])]:
        result[name+'_mean']=float(np.nanmean(values));result[name+'_max']=float(np.nanmax(values))
    dt=np.diff(d['timestamp']);valid=np.isfinite(dt)&(dt>0)
    result['duration_timestamp_units']=float(d['timestamp'][-1]-d['timestamp'][0])
    # No ampere-hour claim: archive does not itself define physical calibration/units.
    current=(np.abs(d['current'][:-1])+np.abs(d['current'][1:]))/2
    result['current_time_integral_native']=float(np.sum(current[valid]*dt[valid])) if valid.all() else np.nan
    return result

def build_brand(brand):
    path=RAW/f'battery_{brand}.tar.gz';folder=CACHE/brand;card_path=folder/'audit.json'
    if card_path.exists():return json.loads(card_path.read_text(encoding='utf-8'))
    folder.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    columns,labels,expected=metadata(path)
    peak=peak_memory_mib();missing=np.zeros(len(columns),dtype=np.int64)
    minima=np.full(len(columns),np.inf);maxima=np.full(len(columns),-np.inf)
    counts={};shapes={};anomalies={'nonincreasing_timestamp_segments':0,'negative_voltage_spread_segments':0,'negative_temperature_spread_segments':0,'soc_outside_0_100_segments':0}
    writer=None;batch=[];seen=set();n=0
    try:
        with tarfile.open(path,'r|gz') as tf:
            for entry in tf:
                if not entry.isfile() or not entry.name.endswith('.pkl') or entry.name.endswith('column.pkl'):continue
                array,meta=decode(tf.extractfile(entry).read());a=np.asarray(array,float)
                if a.ndim!=2 or a.shape[1]!=len(columns):raise ValueError(f'{entry.name}: shape={a.shape}, keys={list(meta)}')
                car=str(int(meta['car']));vehicle=f'{brand}:{car}'
                if car not in labels:raise ValueError(f'Missing vehicle label: {car}')
                segment=f"{brand}:{entry.name}"
                if segment in seen:raise ValueError(f'Duplicate segment: {segment}')
                seen.add(segment);counts[vehicle]=counts.get(vehicle,0)+1;shapes[str(a.shape)]=shapes.get(str(a.shape),0)+1
                missing+=(~np.isfinite(a)).sum(0);minima=np.fmin(minima,np.nanmin(a,axis=0));maxima=np.fmax(maxima,np.nanmax(a,axis=0))
                anomalies['nonincreasing_timestamp_segments']+=int(np.any(np.diff(a[:,7])<=0))
                anomalies['negative_voltage_spread_segments']+=int(np.any(a[:,3]<a[:,4]))
                anomalies['negative_temperature_spread_segments']+=int(np.any(a[:,5]<a[:,6]))
                anomalies['soc_outside_0_100_segments']+=int(np.any((a[:,2]<0)|(a[:,2]>100)))
                row=dict(vehicle_id=vehicle,segment_id=segment,brand=brand,y_true=labels[car],original_partition=entry.name.split('/')[1],
                    source_member=entry.name,charge_segment=str(meta['charge_segment']),**extract(a,columns))
                batch.append(row);n+=1
                if len(batch)>=1000:
                    table=pa.Table.from_pylist(batch)
                    if writer is None:writer=pq.ParquetWriter(folder/'segments.parquet',table.schema,compression='zstd')
                    writer.write_table(table);batch=[];peak=max(peak,peak_memory_mib())
        if batch:
            table=pa.Table.from_pylist(batch)
            if writer is None:writer=pq.ParquetWriter(folder/'segments.parquet',table.schema,compression='zstd')
            writer.write_table(table)
    finally:
        if writer:writer.close()
    vehicles=pd.DataFrame([dict(vehicle_id=v,y_true=labels[v.split(':')[1]],n_segments=k,brand=brand) for v,k in sorted(counts.items())])
    vehicles.to_parquet(folder/'vehicles.parquet',index=False)
    card=dict(brand=brand,archive=str(path),archive_bytes=path.stat().st_size,vehicles=len(vehicles),class_counts={str(k):int(v) for k,v in vehicles.y_true.value_counts().items()},
        labelled_vehicles=len(labels),label_only_vehicle_ids=sorted(set(labels)-{v.split(':')[1] for v in counts}),segments=n,expected_segments=expected,columns=columns,shapes=shapes,segments_per_vehicle=vehicles.n_segments.describe().to_dict(),
        nonfinite=dict(zip(columns,missing.tolist())),sensor_ranges={c:[float(lo),float(hi)] for c,lo,hi in zip(columns,minima,maxima)},anomalies=anomalies,
        features=[k for k in row if k not in META],duration_seconds=time.perf_counter()-started,peak_rss_mib=max(peak,peak_memory_mib()),
        label_note='车辆正常/异常标签；片段继承所属车辆标签，不表示故障发生时刻、类型或严重度。',
        units_note='保留官方处理数据的原生量纲；未确认标定，电流时间积分不宣称 Ah，未计算不存在的传感器量。')
    card_path.write_text(dumps(card),encoding='utf-8');return card

def audit_all():
    return [build_brand(p.name.removeprefix('battery_').removesuffix('.tar.gz')) for p in sorted(RAW.glob('battery_brand[23].tar.gz'),reverse=True)]

def load(scope='brand2+3'):
    brands=['brand2','brand3'] if scope=='brand2+3' else [scope]
    frames=[]
    for brand in brands:
        build_brand(brand);frames.append(pd.read_parquet(CACHE/brand/'segments.parquet'))
    return pd.concat(frames,ignore_index=True)

def card(scope='brand2+3'):
    brands=['brand2','brand3'] if scope=='brand2+3' else [scope]
    audits=[build_brand(b) for b in brands]
    return dict(dataset_id='ev_zhang2023',name='EV 故障检测（Zhang 2023）',table_type='ev_segments',entities=sum(a['vehicles'] for a in audits),
        train_cells=int(sum(a['vehicles'] for a in audits)*.75),test_cells=sum(a['vehicles'] for a in audits)-int(sum(a['vehicles'] for a in audits)*.75),split='vehicle_stratified_seed0',label_note=audits[0]['label_note'],phenomena=[audits[0]['units_note'],
        '默认 brand2+3：149 辆有效车，124 正常 / 25 异常；按品牌×标签车辆分层。品牌字段不参与模型输入，评估同时报告分品牌指标。','brand2 车辆230只有标签无片段，排除；1144个片段温度上下界倒挂保留，未静默修正。'],config={'observation_n':None},audits=audits,
        available_brands=[p.name for p in CACHE.iterdir() if (p/'audit.json').exists()],scope=scope)
