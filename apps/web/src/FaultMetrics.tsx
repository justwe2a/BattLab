import type {Run,Branch} from './types';
import {MetricRow,runLabel,type RunSelection} from './ModelAnalysis';
export default function FaultMetrics({runs,evaluation,branches,selection}:{runs:Run[];evaluation:string;branches:Branch[];selection:RunSelection}) {
 const fmt=(v:number|null|undefined)=>v==null?'—':v.toFixed(3);
 const visible=runs.filter(r=>r.result?.metrics[evaluation]);
 const condition=(r:Run)=>[r.config.ev_scope,r.config.vehicle_aggregation,r.config.threshold_objective?.toUpperCase(),r.config.threshold_scope==='per_brand'?'分品牌阈值':'共享阈值',Math.round(100*(r.config.test_fraction??.25))+'% 留出'];
 const varied=condition(visible[0]).map((_,i)=>new Set(visible.map(r=>condition(r)[i])).size>1);
 const keys=['AUROC','PR_AUC','F1','Recall','FNR','FPR'] as const;
 const names={AUROC:'AUROC',PR_AUC:'PR-AUC',F1:'F1',Recall:'召回率',FNR:'漏检率',FPR:'误报率'};
 return <><p className="muted">车辆级主指标 · 阈值由训练 OOF 选择并冻结。OOF 阈值指标为开发估计；片段继承标签，不指示发生时刻。</p>
 <p className="conditions">{condition(visible[0]).filter((_,i)=>!varied[i]).join(" · ")}</p>
 <div className="metrics-table comparison-table vehicle-results" tabIndex={0} aria-label="车辆故障检测对比"><table><thead><tr><th>模型 / 分支</th>{keys.map(k=><th key={k}>{names[k]}</th>)}</tr></thead>
 <tbody>{visible.map(r=>{const m=r.result!.metrics[evaluation];return <MetricRow key={r.id} run={r} name={runLabel(r,runs)} branch={branches.find(b=>b.id===r.branch_id)?.description} selection={selection}
   difference={condition(r).filter((_,i)=>varied[i]).join(" · ")} note={"正常 "+m.negative_support+" / 异常 "+m.positive_support+(m.threshold!=null?" · 阈值 "+fmt(m.threshold):"")}>
 {keys.map(k=><td key={k} data-label={names[k]} title={m.reasons?.[k]}>{fmt(m[k])}</td>)}</MetricRow>})}</tbody></table></div>
 <details className="run-details"><summary>分品牌指标与混淆矩阵</summary>
 {runs.filter(r=>r.result?.metrics[evaluation]).map(r=>{const m=r.result!.metrics[evaluation];return <section key={r.id}>
 <h4>{runLabel(r,runs)} · {branches.find(b=>b.id===r.branch_id)?.description} · {condition(r).join(" · ")}</h4>
 <div className="metrics-table vehicle-results"><table><thead><tr><th>范围 / 支持数</th>{keys.map(k=><th key={k}>{names[k]}</th>)}<th>混淆矩阵 [[TN,FP],[FN,TP]]</th></tr></thead><tbody>
 {Object.entries({overall:m,...m.by_brand}).map(([brand,v])=><tr key={brand}><td>{brand==='overall'?'总体':brand}<small>正常 {v.negative_support} / 异常 {v.positive_support}</small><small>冻结阈值 {fmt(v.threshold)}</small></td>{keys.map(k=><td key={k} data-label={names[k]} title={v.reasons?.[k]}>{fmt(v[k])}</td>)}<td className="matrix" data-label="混淆矩阵 [[TN,FP],[FN,TP]]">{JSON.stringify(v.confusion_matrix)}</td></tr>)}
 </tbody></table></div></section>})}</details></>;
}
