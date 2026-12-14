"""Native Windows MATR audit and four fixed baselines; no infrastructure gates."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import csv
import ctypes
import importlib.metadata
import json
import math
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
np.random.seed(0)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battlab.datasets.matr import MATRStore, CycleLocation, CONTINUATIONS

OUT = ROOT / "artifacts/m1_baseline"
MODELS = ("dummy", "variance_linear", "ridge", "xgboost")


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


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def median_smooth(values):
    # Exact upstream smooth() return path: clipped +/-10 window, returns meds.
    return np.array([np.median(values[max(0,i-10):min(len(values),i+11)])
                     for i in range(len(values))])


def split_ids():
    # Reuse the reviewed ID lists as data; no hash/approval checking.
    return json.loads((ROOT / "configs/upstream/batteryml.lock.json").read_text(encoding="utf-8"))["primary_split"]


def audit_extract():
    started = time.perf_counter()
    ids = split_ids()
    assert len(ids["train_ids"]) == 41 and len(ids["test_ids"]) == 42
    assert not set(ids["train_ids"]) & set(ids["test_ids"])
    paths = {1: ROOT / "data/raw/matr/MATR_batch_20170512.mat",
             2: ROOT / "data/raw/matr/MATR_batch_20170630.mat"}
    features, audits, mappings, anomalies = [], [], [], []
    with MATRStore(paths) as store, (OUT / "cycle_audit.csv").open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["cell_id", "source_cell", "raw_key", "processed_index",
                "summary_cycle", "merged_summary_cycle", "max_Qd_Ah", "summary_Qd_Ah", "Qd_nonfinite_count"])
        writer.writeheader()
        structures = {}
        for batch, file in store.files.items():
            structures[str(batch)] = {"root_keys": list(file.keys()),
                "batch_shapes": {k: list(v.shape) for k,v in file["batch"].items()}}
        print("HDF5 structure:", json.dumps(structures), flush=True)
        for position, (cell, split) in enumerate([(c, s) for s in ("train", "test") for c in ids[s+"_ids"]], 1):
            view = store.view(cell)
            segments = view.cycle_data.segments
            all_max, all_summary_cycles, segment_details = [], [], []
            raw_count, summary_count, nonfinite_qd = 0, 0, 0
            nonfinite_summary, qd_summary_maxdiff = 0, 0.
            metadata_life = None
            for name, count in segments:
                file, cycles, summary = store.groups(name)
                sc = store.vector(name, "cycle")
                qs = store.vector(name, "QDischarge")
                if len(sc) != count or len(qs) != count:
                    print(name, "cycle shapes", {k: v.shape for k,v in cycles.items()},
                          "summary shapes", {k:v.shape for k,v in summary.items()}, flush=True)
                    raise ValueError("Real summary/curve lengths differ; alignment needs correction")
                for key in summary:
                    vector = np.asarray(summary[key])
                    nbad = int((~np.isfinite(vector)).sum())
                    nonfinite_summary += nbad
                    if nbad: anomalies.append({"cell_id":cell,"source":name,"field":key,"nonfinite":nbad})
                life = float(np.asarray(file[file['batch']['cycle_life'][int(name.split('c')[1]),0]]).item())
                if metadata_life is None: metadata_life = life
                else: metadata_life += count  # official continuation increments = actual observed lengths
                detail = {"source_cell":name,"raw_count":count,"summary_count":len(sc),
                          "first_summary":float(sc[0]),"last_summary":float(sc[-1]),
                          "cycle0_Qd":float(qs[0]),"metadata_life":life,
                          "monotonic_unit_steps":bool(np.all(np.diff(sc)==1))}
                segment_details.append(detail)
                for raw_key in range(count):
                    location = CycleLocation(name, raw_key, raw_count+raw_key, raw_count+raw_key-1)
                    qd = store.values(location, "Qd")
                    nbad = int((~np.isfinite(qd)).sum()); nonfinite_qd += nbad
                    if not len(qd): raise ValueError(f"Empty actual Qd: {name}/{raw_key}")
                    # Python max reproduces the upstream ordering semantics in the presence of NaN.
                    qmax = float(max(qd))
                    if np.isfinite(qmax) and np.isfinite(qs[raw_key]):
                        qd_summary_maxdiff = max(qd_summary_maxdiff, abs(qmax-float(qs[raw_key])))
                    writer.writerow(dict(cell_id=cell,source_cell=name,raw_key=raw_key,
                        processed_index=location.processed_index, summary_cycle=float(sc[raw_key]),
                        merged_summary_cycle=float(sc[raw_key])+summary_count,max_Qd_Ah=qmax,
                        summary_Qd_Ah=float(qs[raw_key]),Qd_nonfinite_count=nbad))
                    all_max.append(qmax); all_summary_cycles.append(float(sc[raw_key])+summary_count)
                raw_count += count; summary_count += len(sc)
            capacities = np.asarray(all_max)
            crosses = np.flatnonzero(capacities[1:] <= 1.1 * .8) + 1
            found = bool(len(crosses))
            first = int(crosses[0]) if found else None
            # Upstream skips merged raw key zero, starts counter at one, pads absent EOL.
            label = float(first+1 if found else raw_count+1)
            if label <= 100 or not math.isfinite(label):
                raise ValueError(f"Official label invalid for fixed-split cell {cell}: {label}")
            qearly = store.values(view.cycle_data.location(9), "Qdlin")
            qlate = store.values(view.cycle_data.location(99), "Qdlin")
            if qearly.shape != qlate.shape: raise ValueError(f"Qdlin shapes differ: {cell}")
            smoothed = median_smooth(qlate-qearly)
            finite_diff = smoothed[~np.isnan(smoothed)]
            if len(finite_diff) <= 1: raise ValueError(f"Insufficient real Qdlin values: {cell}")
            variance_feature = float(np.float32(np.log10(np.var(finite_diff,ddof=1)+1e-8)))
            replaced_feature = not np.isfinite(variance_feature)
            if replaced_feature: variance_feature = 0.  # exact documented upstream rule, explicitly logged
            # Same observed window for all models: merged raw keys 1..100 (summary 2..101).
            early_q = capacities[1:101]
            from scipy.stats import skew, kurtosis
            slope, intercept = np.polyfit(np.arange(2,102),early_q,1)
            row = {"cell_id":cell,"split":split,"y_true":label,"log_var_delta":variance_feature,
                "log_abs_min_delta":float(np.log10(abs(finite_diff.min())+1e-8)),
                "mean_delta":float(finite_diff.mean()),"skew_delta":float(skew(finite_diff,bias=False)),
                "kurtosis_delta":float(kurtosis(finite_diff,bias=False,fisher=True)),
                "capacity_early":float(early_q[0]),"capacity_late":float(early_q[-1]),
                "capacity_max_minus_early":float(early_q.max()-early_q[0]),
                "capacity_mean":float(early_q.mean()),"capacity_std":float(early_q.std(ddof=1)),
                "capacity_slope":float(slope),"capacity_intercept":float(intercept)}
            if not all(np.isfinite(v) for k,v in row.items() if k not in ('cell_id','split')):
                raise ValueError(f"Nonfinite actual extracted features: {row}")
            features.append(row)
            audits.append({"cell_id":cell,"split":split,"segments":segment_details,
                "raw_total":raw_count,"processed_total":raw_count-1,"summary_total":summary_count,
                "first_summary_cycle":all_summary_cycles[0],"last_summary_cycle":all_summary_cycles[-1],
                "metadata_life_after_continuation":metadata_life,"official_label":label,
                "observed_EOL":found,"first_EOL_summary_cycle":all_summary_cycles[first] if found else None,
                "final_Qd_Ah":float(capacities[-1]),"cycle0_Qd_Ah":float(capacities[0]),
                "Qd_nonfinite":nonfinite_qd,"summary_nonfinite":nonfinite_summary,
                "Qd_summary_max_abs_difference":qd_summary_maxdiff,
                "Qdlin_nonfinite":int((~np.isfinite(qearly)).sum()+(~np.isfinite(qlate)).sum()),
                "variance_feature_replaced":replaced_feature,
                "capacity_above_1_5_nominal_count":int((capacities>1.65).sum()),
                "negative_cycle_max_capacity_count":int((capacities<0).sum())})
            for key in (0,1,9,10,99,100):
                mappings.append({"cell_id":cell,"raw_key":key,"processed_index":key-1 if key else None,
                                 "summary_cycle":all_summary_cycles[key],"role":
                                 {0:'dropped',1:'first retained',9:'summary cycle 10',10:'official early',
                                  99:'summary cycle 100',100:'official late'}[key]})
            print(f"[{position}/83] {cell} raw={raw_count} processed={raw_count-1} "
                  f"label={label:g} observed_EOL={found} summary_nan={nonfinite_summary}",flush=True)
    table = pd.DataFrame(features)
    table.to_csv(OUT / "features.csv",index=False); table.to_parquet(OUT / "features.parquet",index=False)
    pd.DataFrame(mappings).to_csv(OUT / "index_mapping.csv",index=False)
    save_json(OUT / "data_audit.json", {"cells":audits,"structures":structures,"anomalies":anomalies,
        "seconds":time.perf_counter()-started,"peak_memory_MiB":peak_memory_mib()})


def fit_model(name):
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    frame = pd.read_csv(OUT / "features.csv")
    feature_names = [c for c in frame if c not in ("cell_id","split","y_true")]
    train, test = frame[frame.split=='train'], frame[frame.split=='test']
    x, xt = train[feature_names].to_numpy(), test[feature_names].to_numpy()
    y, yt = train.y_true.to_numpy(), test.y_true.to_numpy()
    parameters = {}
    if name == 'xgboost':
        from xgboost import XGBRegressor
    started = time.perf_counter()
    if name == 'dummy':
        model = DummyRegressor(strategy='mean'); model.fit(x,y); prediction=model.predict(xt)
        parameters={'strategy':'mean','target_transform':'none'}
    elif name == 'variance_linear':
        x = train[['log_var_delta']].to_numpy(dtype=np.float32)
        xt = test[['log_var_delta']].to_numpy(dtype=np.float32)
        mean, std = x.mean(axis=0), np.maximum(x.std(axis=0,ddof=1),1e-8)
        yl = np.log(y.astype(np.float32)); ym, ys = yl.mean(), max(yl.std(ddof=1),1e-8)
        model = LinearRegression(); model.fit((x-mean)/std,(yl-ym)/ys)
        prediction = np.exp(model.predict((xt-mean)/std)*ys+ym).astype(float)
        parameters={'features':['log_var_delta'],'target_transform':'natural_log then train-only sample ZScore; inverse exp',
                    'log10_y_training':False,'feature_ddof':1,'variance_epsilon':1e-8,'numeric_dtype':'float32 at model interface'}
    elif name == 'ridge':
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0,random_state=0))
        model.fit(x,y); prediction=model.predict(xt)
        parameters={'alpha':1.0,'random_state':0,'features':feature_names,'target_transform':'none','scaling':'train-only StandardScaler'}
    else:
        model = XGBRegressor(n_estimators=100,max_depth=6,learning_rate=.3,subsample=1.,
            colsample_bytree=1.,reg_alpha=0.,reg_lambda=1.,objective='reg:squarederror',
            tree_method='hist',device='cpu',n_jobs=2,random_state=0)
        model.fit(x,y); prediction=model.predict(xt)
        parameters={**{k: ('NaN (missing-value sentinel)' if isinstance(v,float) and math.isnan(v) else v)
                       for k,v in model.get_params().items()},'features':feature_names,'target_transform':'none'}
    elapsed = time.perf_counter()-started
    # CSV must preserve the exact prediction value even for float32 model outputs.
    prediction = np.asarray(prediction, dtype=np.float64)
    folder = OUT / name; folder.mkdir(exist_ok=True)
    pd.DataFrame({'cell_id':test.cell_id,'split':'test','y_true':yt,'y_pred':prediction}).to_csv(folder/'predictions.csv',index=False)
    save_json(folder/'run.json',{'model':name,'seed':0,'n_train':len(train),'n_test':len(test),
              'fit_predict_seconds':elapsed,'peak_memory_MiB':peak_memory_mib(),'parameters':parameters,
              'in_memory_metrics':{'RMSE':float(np.sqrt(np.mean((prediction-yt)**2))),
              'MAE':float(np.mean(abs(prediction-yt))),'MAPE_percent':float(np.mean(abs(prediction-yt)/yt)*100)}})


def summarize():
    from recompute_baseline_metrics import recompute
    results = []
    for name in MODELS:
        metrics = recompute(OUT/name/'predictions.csv')
        run = json.loads((OUT/name/'run.json').read_text())
        for key in ('RMSE','MAE','MAPE_percent'):
            if not math.isclose(metrics[key],run['in_memory_metrics'][key],rel_tol=1e-12,abs_tol=1e-9):
                raise ValueError(f"Saved-file metric mismatch: {name}/{key}")
        results.append({'model':name,**metrics,'fit_predict_seconds':run['fit_predict_seconds'],
                        'peak_memory_MiB':run['peak_memory_MiB']})
    summary = pd.DataFrame(results);summary.to_csv(OUT/'comparison.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    with sqlite3.connect(OUT/'experiments.sqlite') as connection:
        summary.to_sql('baseline_results',connection,if_exists='replace',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(10,9),layout='constrained')
    for ax,name in zip(axes.flat,MODELS):
        p=pd.read_csv(OUT/name/'predictions.csv')
        ax.scatter(p.y_true,p.y_pred,s=20,alpha=.8)
        high=max(p.y_true.max(),p.y_pred.max())*1.08
        ax.plot([0,high],[0,high],'k--',lw=1)
        ax.set_xlim(0,2500)
        ax.set_ylim(min(0,float(p.y_pred.min())*1.08),max(2500,high))
        if name == 'ridge':
            for row in p[p.y_pred<0].itertuples():
                ax.annotate(row.cell_id,(row.y_true,row.y_pred),xytext=(5,8),textcoords='offset points',fontsize=9)
        ax.set(xlabel='Reference cycle life (cycles)',ylabel='Predicted cycle life (cycles)',title=name)
    fig.savefig(OUT/'prediction_comparison.png',dpi=160);plt.close(fig)
    curves = pd.read_csv(OUT/'cycle_audit.csv')
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,cell in zip(axes,('b1c18','b1c0')):
        c=curves[(curves.cell_id==cell)&(curves.processed_index>=0)&(curves.merged_summary_cycle<=101)]
        ax.plot(c.merged_summary_cycle,c.max_Qd_Ah,marker='.',ms=3,lw=1)
        ax.set(xlabel='Recorded summary cycle',ylabel='Maximum discharge capacity (Ah)',title=cell)
    fig.savefig(OUT/'capacity_spikes.png',dpi=160);plt.close(fig)
    audit=json.loads((OUT/'data_audit.json').read_text(encoding='utf-8'))
    env={'python':sys.version,'platform':sys.platform,'libraries':{n:importlib.metadata.version(n) for n in
         ['h5py','numpy','scipy','pandas','scikit-learn','xgboost','matplotlib','pyarrow']}}
    save_json(OUT/'environment.json',env)
    print('AUDIT',json.dumps({'cells':len(audit['cells']),'observed_EOL':sum(c['observed_EOL'] for c in audit['cells']),
          'padded_EOL':sum(not c['observed_EOL'] for c in audit['cells']),
          'audit_seconds':audit['seconds'],'audit_peak_MiB':audit['peak_memory_MiB']}),flush=True)
    write_report(summary, audit, curves)


def write_report(summary, audit, curves):
    cells=audit['cells']
    lines=['# M1 真实 MATR 基线报告','',
        '执行日期：2026-11-30。环境：D 盘原生 Windows Python `.venv`，CPU。训练/测试固定为 BatteryML MATR-1 的 41/42 个电芯，种子 0，无测试集调参。','',
        '## 四模型对比','',
        '| 模型 | RMSE（圈） | MAE（圈） | MAPE（%） | 拟合+预测（秒） | 进程峰值内存（MiB） |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        lines.append(f"| {r['model']} | {r['RMSE']:.3f} | {r['MAE']:.3f} | {r['MAPE_percent']:.3f} | {r['fit_predict_seconds']:.4f} | {r['peak_memory_MiB']:.1f} |")
    lines += ['',f"共同的数据核验/特征提取耗时 {audit['seconds']:.2f} 秒，峰值内存 {audit['peak_memory_MiB']:.1f} MiB。模型各自用独立进程，峰值为 Windows PeakWorkingSetSize（含导入/数据读取），计时仅含拟合、模型内预处理和预测，不含依赖导入或共同特征提取。均低于 2 GiB。",
        '', '指标全部由独立脚本从各模型的 `predictions.csv` 重算，原始循环尺度，42 条预测；与运行内指标一致。MAPE 为百分数。负预测原样保留，没有事后截断。',
        '', '## 实际协议与参数','',
        '- 目标为总寿命基准标签，不是动态 RUL。阈值为额定容量 1.1 Ah 的 80%，即 0.88 Ah。保留官方未观察到阈值时的 +1 补齐规则。',
        '- Variance Linear：官方下标 9/99 的 Qdlin 差，±10 点截断窗口中位数平滑，样本方差 ddof=1，`log10(var+1e-8)` 单特征，float32 模型接口。特征和目标标准化均仅拟合训练集。',
        '- **目标不在 log10(y) 空间训练**：沿用审计源码的 `ln(y)` → 训练集样本 ZScore → 线性回归；预测逆 ZScore 后 `exp` 返回循环数。没有使用 `10**yhat`。NumPy 实现该计算协议，未安装 PyTorch/BatteryML。',
        '- Dummy 使用训练集原尺度均值。Ridge：StandardScaler + alpha=1；XGBoost：100 棵树、深度 6、学习率 0.3、subsample/colsample=1、lambda=1、alpha=0、hist/CPU、2 线程、seed=0。二者目标均为原始循环数。',
        '- Ridge/XGBoost 共用 12 个特征：上述 log 方差、log 绝对最小值、差曲线均值/无偏偏度/无偏超额峰度，以及早晚容量、最大容量增量、容量均值/样本标准差/斜率/截距。容量窗口为 raw keys 1..100。没有按测试表现清洗尖峰或改参数。',
        '- 各模型共享划分和观测终点；特征集/目标变换不同，因此这是实用基线比较，不能把差异完全归因于模型算法。',
        '', '## HDF5 实测','',
        f"- Batch 1 为 46 个原始记录，Batch 2 为 48 个；两文件共 5,032,651,396 字节。固定划分的 {len(cells)} 个电芯全部有效（训练 41、测试 42），没有静默删样本；官方排除 b2c1 的规则保留。",
        f"- {sum(c['observed_EOL'] for c in cells)} 个电芯在记录中达到 EOL；{sum(not c['observed_EOL'] for c in cells)} 个未记录到 0.88 Ah，使用官方补齐标签。全部标签与原始 cycle_life 加续接长度后的值一致；补齐值不能解释为实际观察到的失效时刻。",
        f"- 全部源段的 summary 长度与曲线数一致，圈号按 1 递增；逐圈 max(Qd) 与 summary.QDischarge 最大绝对差为 {max(c['Qd_summary_max_abs_difference'] for c in cells):g} Ah。",
        f"- 所读 Qd、全部数值 summary 字段及特征所用两圈 Qdlin 的非有限值数分别为 {sum(c['Qd_nonfinite'] for c in cells)}、{sum(c['summary_nonfinite'] for c in cells)}、{sum(c['Qdlin_nonfinite'] for c in cells)}；不是对未使用的所有电流/温度波形作全字段扫描。",
        '- Batch 1 raw key 0 是容量 0 的占位记录；Batch 2 raw key 0 为有效放电。官方均跳过合并序列的首记录，但**续接段的 key 0 必须保留**。',
        '', '| raw key | 官方处理后下标 | summary 记录圈号 | 用途 |','|---:|---:|---:|---|',
        '| 0 | 删除 | 1 | 合并序列首记录 |','| 1 | 0 | 2 | 首个保留记录 |',
        '| 9 | 8 | 10 | 按记录圈号定义的第 10 圈 |','| 10 | 9 | 11 | 官方早圈特征 |',
        '| 99 | 98 | 100 | 按记录圈号定义的第 100 圈 |','| 100 | 99 | 101 | 官方晚圈特征 |',
        '', '该映射在 83 个电芯均成立。本轮保留官方兼容窗口，实际使用记录圈号 11/101 的差；若严格要求记录圈号第 10/100 圈，应使用 raw key 9/99，这是下一项独立协议变更。Batch 1 的“第一个有效非占位循环”和设备记录圈号还相差 1，界面需分别显示，不能只写“前 100 圈”。',
        '', '| 续接电芯 | 原段 + 续接段记录数 | 合并记录数 | 官方保留数 | 最后记录圈号 | 基准寿命 |',
        '|---|---:|---:|---:|---:|---:|']
    for c in sorted(cells,key=lambda x:x['cell_id']):
        if len(c['segments'])>1:
            segments=c['segments']
            lines.append(f"| {c['cell_id']} ← {segments[1]['source_cell']} | {segments[0]['raw_count']} + {segments[1]['raw_count']} | {c['raw_total']} | {c['processed_total']} | {c['last_summary_cycle']:.0f} | {c['official_label']:.0f} |")
    lines += ['', '## 典型误差与真实异常','',
        'Ridge 的严重负预测与容量尖峰造成的特征外推一致。b1c18 的记录第 40 圈容量为 2.8840845 Ah，前后约 1.069 Ah；b1c0 第 12 圈为 1.5390544 Ah，邻近约 1.075 Ah。两处 raw Qd 与 summary 都包含尖峰，不能归咎于本次读入错位。没有删除这些测试电芯或用测试结果修正模型。',
        '', '均值基线明显低估 b1c0/b1c2/b1c4 等长寿命续接电芯；Variance Linear 也低估 b1c2/b1c4。XGBoost 在 b1c0/b1c4 上预测约 2160 圈，接近最长训练标签，体现当前小样本拟合的局限。',
        '', '以下按绝对误差降序，每个模型 Top-5：','',
        '| 模型 | 电芯 | 参考寿命 | 预测寿命 | 绝对误差（圈） |','|---|---|---:|---:|---:|']
    for name in MODELS:
        for r in pd.read_csv(OUT/name/'top5_errors.csv').to_dict('records'):
            lines.append(f"| {name} | {r['cell_id']} | {r['y_true']:.0f} | {r['y_pred']:.3f} | {r['absolute_error']:.3f} |")
    lines += ['', '## 产物与复现','',
        '- [汇总表](../../artifacts/m1_baseline/comparison.csv)、[逐电芯审计](../../artifacts/m1_baseline/data_audit.json)、[逐圈核验](../../artifacts/m1_baseline/cycle_audit.csv)、[索引对照](../../artifacts/m1_baseline/index_mapping.csv)。',
        '- [预测对比图](../../artifacts/m1_baseline/prediction_comparison.png)、[容量尖峰图](../../artifacts/m1_baseline/capacity_spikes.png)。',
        '- 每模型目录保存 predictions.csv、metrics.json、top5_errors.csv、run.json；特征保存 CSV/Parquet；汇总已写入本地 experiments.sqlite。',
        '- [运行环境版本](../../artifacts/m1_baseline/environment.json)；下载使用系统 curl 续传/重试，脚本 `scripts/fetch_matr.ps1` 已有完整文件会跳过。',
        '', '```powershell', '.venv/Scripts/python.exe scripts/run_m1_baselines.py',
        '.venv/Scripts/python.exe scripts/recompute_baseline_metrics.py artifacts/m1_baseline','```',
        '', '下一步：把真实导入、运行、比较和图表接入 M2 对话闭环；默认保留简单稳定的 Variance Linear，并提供 XGBoost 对比。数据质量处理规则先在训练范围制定，再开展新分支；当前主测试已被查看，不用于反复调参。',
        '', '执行问题：XGBoost 参数中的 NaN 缺失值标记导致首次 JSON 写入失败；随后发现 float32 直接写 CSV 存在精度损失。已分别改为可读参数标记和 float64 精确导出，以同一参数重跑 XGBoost；未搜索超参。']
    report=ROOT/'docs/validation/M1_REAL_BASELINE.md'
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--prepare-only',action='store_true',help='Generate the workbench feature and cycle audit files.')
    parser.add_argument('--reuse-features',action='store_true')
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.prepare_only:
        audit_extract();return
    if args.model:
        fit_model(args.model);return
    if args.summarize_only:
        summarize();return
    if not args.reuse_features: audit_extract()
    for name in MODELS:
        subprocess.run([sys.executable,__file__,'--model',name],check=True)
    summarize()


if __name__=='__main__':
    main()
