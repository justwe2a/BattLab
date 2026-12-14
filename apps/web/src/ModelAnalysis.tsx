import { useEffect, useState, type ReactNode } from 'react';
import { api } from './api';
import type { Artifact, DataCard, Run } from './types';
import { modelLabel } from './ChatContent';
import type { Citation } from './KnowledgePanel';

export function runLabel(run:Run, runs:Run[]) {
  const repeats=runs.filter(r=>r.branch_id===run.branch_id && r.model===run.model);
  const name=modelLabel[run.model] || run.model;
  return repeats.length>1 ? `${name} · 第 ${repeats.findIndex(r=>r.id===run.id)+1} 次` : name;
}

const needsShap=(run:Run)=>run.model==='xgboost'||(run.model==='lightgbm'&&run.config.target_kind!=='fault_presence');
export const canExplain=(run:Run,shapAvailable:boolean)=>
  ['ridge','elasticnet','variance_linear','logistic_regression','xgboost','lightgbm'].includes(run.model) &&
  (!needsShap(run)||shapAvailable);
export const canAssess=(run:Run,torchAvailable:boolean)=>run.config.target_kind!=='fault_presence' &&
  !['custom','torch_cnn1d'].includes(run.model) && (run.model!=='torch_mlp'||torchAvailable);

// Calibration reserves 10 entities and fitting requires another 5 within each fold.
export function assessmentOptions(run:Run,card:DataCard|undefined,evaluation:string) {
  const train=card?.dataset_id===run.config.dataset_id ? card.train_cells : 0;
  const available=evaluation==='test' ? train : train-Math.ceil(train/5);
  return {train, available, intervalReady:available>=15, hasNoiseInput:!['dummy','variance_linear'].includes(run.model)};
}

export type RunSelection = {
  selectedId?:string;
  onSelect:(run:Run)=>void;
  busy:boolean;
};

export function MetricRow({run, name, branch, selection, children, difference, note}: {
  run:Run; name:string; branch?:string; selection:RunSelection; children:ReactNode; difference?:string; note?:string;
}) {
  const selected=selection.selectedId===run.id;
  return <tr className="selectable-run" aria-selected={selected}
    onClick={()=>{if(!selection.busy)selection.onSelect(run)}}>
    <td><button className="choose-run" disabled={selection.busy} aria-pressed={selected}
      aria-label={`查看 ${name} · ${branch} 的诊断`} title={`查看诊断 · ${run.id}`}>{name}</button>
      <small className="metric-branch" title={branch}>{branch}</small>
      {difference&&<small className="condition-diff">{difference}</small>}
      {note&&<small>{note}</small>}</td>
    {children}
  </tr>;
}

type AnalysisProps = {
  artifacts: Artifact[]; run?: Run; card?: DataCard; busy: boolean; evaluation: string;
  shapAvailable:boolean; torchAvailable:boolean;
  tool: (name:string,args:unknown)=>void; cite:(c:Citation)=>void;
};

function AnalysisActions({run, card, busy, evaluation, tool, shapAvailable, torchAvailable}:
  Omit<AnalysisProps,'artifacts'|'cite'|'run'> & {run:Run}) {
  const [columns,setColumns]=useState<string[]>([]);
  if(!run.result?.metrics[evaluation])return <p className="muted">本次运行没有所选评估集。</p>;
  const fault=run.config.target_kind==='fault_presence';
  const featureTable=run.config.window==='provided_features';
  const explainable=canExplain(run,shapAvailable);
  const assessable=canAssess(run,torchAvailable);
  const noExplanation=needsShap(run)&&!shapAvailable
    ? '此模型的归因需要安装 shap 并重启服务。仍可分析误差或查看线性模型的归因。'
    : run.model==='dummy'?'先验基线没有可解释的特征贡献。':'此模型暂不支持 SHAP 归因。';
  const {train, available, intervalReady, hasNoiseInput}=assessmentOptions(run,card,evaluation);
  const noiseReady=hasNoiseInput&&(!featureTable||columns.length>0);
  function assess(module:'perturbation'|'conformal'|'both'){
    tool('run_reliability',{run_ids:[run.id],evaluation,module,
      ...(featureTable&&module!=='conformal'?{feature_columns:columns}:{})});
  }
  return <>
    {assessable&&featureTable&&hasNoiseInput&&<fieldset disabled={busy}>
      <legend>选择可加相对噪声的数值特征</legend>
      <div className="checkbox-grid">
        {card?.feature_columns?.map(key=><label key={key}>
          <input type="checkbox" checked={columns.includes(key)} onChange={event=>setColumns(
            event.target.checked?[...columns,key]:columns.filter(c=>c!==key)
          )}/>{card.feature_names?.[key]||key}
        </label>)}
      </div>
      <span className="muted">仅扰动所选列，标签保持不变。特征表无法模拟循环缺失。</span>
    </fieldset>}
    <div className="analysis-actions">
      <button disabled={busy||!explainable} title={explainable?'':noExplanation}
        onClick={()=>tool('explain_run',{run_id:run.id,evaluation})}>解释该模型（SHAP）</button>
      {assessable&&<>
        {hasNoiseInput&&<button disabled={busy||!noiseReady} onClick={()=>assess('perturbation')}>
          {featureTable?'评估所选列噪声':'评估噪声与缺失'}
        </button>}
        <button disabled={busy||!intervalReady} onClick={()=>assess('conformal')}>评估预测区间</button>
        {!featureTable&&hasNoiseInput&&intervalReady&&<button disabled={busy} onClick={()=>assess('both')}>噪声鲁棒性与预测区间</button>}
      </>}
      {fault&&['roc_pr_curve','confusion_matrix','vehicle_risk_ranking'].map((kind,i)=><button key={kind} disabled={busy}
        onClick={()=>tool('plot_artifacts',{kind,run_ids:[run.id],evaluation})}>{['ROC / PR','混淆矩阵','车辆风险排序'][i]}</button>)}
    </div>
    {!explainable&&<p className="muted">{noExplanation}</p>}
    {fault&&<p className="muted">按车辆评估。代表片段的归因不能确定故障发生时刻。</p>}
    {!fault&&run.model==='torch_mlp'&&!torchAvailable&&<p className="muted">请安装 PyTorch 后再评估此模型的可靠性。</p>}
    {assessable&&!hasNoiseInput&&<p className="muted">此模型未使用可扰动的输入特征。</p>}
    {assessable&&(intervalReady
      ? <p className="muted">预测区间使用独立拟合的模型，从训练集内划出 10 个实体校准，目标覆盖率为 80% 和 90%。</p>
      : <p className="muted">预测区间至少需要 15 个训练实体（10 个校准、至少 5 个拟合）。{evaluation==='test'?'训练集仅有':'最小折的训练集仅有'} {available} 个。
        {evaluation!=='test'&&train>=15 ? run.result.metrics.test?'请切换至留出测试。':'可新建实验，在方案中选「五折 CV + 留出测试」，运行后切到留出测试评估区间。':'请使用训练实体充足的评估集。'}</p>)}
  </>;
}

export default function ModelAnalysis({ artifacts, run, cite, ...actions }: AnalysisProps) {
  const {evaluation}=actions;
  const [results,setResults]=useState<any[]>([]);
  const [error,setError]=useState('');
  // Reliability artifacts can cover multiple runs and carry no single run_id.
  const ids=run ? artifacts.filter(a=>a.path.endsWith('analysis.json') && (!a.run_id || a.run_id===run.id)).map(a=>a.id).join(',') : '';
  useEffect(()=>{let live=true;setError('');
    Promise.all(ids?ids.split(',').map(id=>api(`/artifacts/${id}`)):[])
      .then(r=>{if(live)setResults(r);}).catch(e=>{if(live)setError(String(e));});
    return()=>{live=false;};
  },[ids]);
  if(!run)return null;
  const label=(name:string)=>actions.card?.feature_names?.[name]||name;
  const matched=results.filter(r=>r.evaluation===evaluation &&
    (r.run_id===run.id || r.protocol?.run_ids?.includes(run.id))).slice(-4);
  return <section className="model-analysis" id="model-analysis">
    <h3>模型解释与离线可靠性</h3>
    <AnalysisActions key={run.id+evaluation} run={run} {...actions}/>
    {error&&<p role="alert">{error}</p>}
    {matched.map((r,i)=><details key={ids+i} className="analysis-result" open={i===matched.length-1}>
      <summary>{r.kind==='explanation'?'SHAP 归因与机理线索':'可靠性实测'} · {r.evaluation==='test'?'留出测试':'五折验证'}</summary>
      {r.kind==='explanation'?<>
        <p><strong>{r.local.cell_id}</strong> · 贡献单位：{r.output_scale}。{r.note}</p>
        {r.local.vehicle_decision&&<p className="evidence-badge">车辆聚合风险 {r.local.vehicle_decision.y_score.toFixed(4)} / 训练 OOF 冻结阈值 {r.local.vehicle_decision.threshold.toFixed(4)} · {r.local.vehicle_decision.aggregation}/{r.local.vehicle_decision.threshold_objective} · 预测{r.local.vehicle_decision.y_pred?'异常':'正常'} / 参考{r.local.vehicle_decision.y_true?'异常':'正常'}。下表贡献采用片段 log-odds 尺度。</p>}
        <div className="metrics-table"><table><thead><tr><th>特征 / 原值</th><th>物理偏离</th><th>预测贡献</th></tr></thead><tbody>
          {r.local.features.map((f:any)=><tr key={f.feature}><td>{label(f.feature)}<small>{f.value.toPrecision(4)} · 训练均值 {f.train_reference_mean.toPrecision(4)}</small></td><td>{f.physical_direction_label}</td><td>{f.prediction_direction} {f.shap_value.toPrecision(4)}</td></tr>)}
        </tbody></table></div>
        {r.mechanisms.map((m:any)=><div className="mechanism-link" key={m.feature}>
          <strong>{label(m.feature)}</strong><p className="muted">{m.message}</p>
          {m.matches.map((x:any)=><div key={x.id}><span className="tag">{x.status==='approved'?'已审核':'草稿 / 待改'}</span><p>{x.mechanism}</p>
            <button onClick={()=>cite({...x.source,id:x.id,grade:x.status==='approved'?'B':'C'})}>{x.source.title||x.source.doc_id} · {x.source.page_start?`p.${x.source.page_start}`:x.source.section||'原文章节'}</button>
          </div>)}
        </div>)}
      </>:<>
        <p className="muted">{r.note}</p>
        {!!r.conformal.length&&<table className="compact-results"><thead><tr><th>模型 / 目标覆盖</th><th>实测覆盖</th><th>平均宽度</th></tr></thead><tbody>
          {r.conformal.filter((c:any)=>c.run_id===run.id).map((c:any,j:number)=><tr key={j}><td>{modelLabel[c.model]} · {Math.round(c.target_coverage*100)}%</td><td>{(c.empirical_coverage*100).toFixed(1)}%<small>整电芯 {(c.simultaneous_cell_coverage*100).toFixed(1)}%</small></td><td>{c.mean_width.toPrecision(4)}</td></tr>)}
        </tbody></table>}
        {!!r.perturbation.length&&<details><summary>各扰动强度实测指标</summary><table><thead><tr><th>模型 / 扰动</th><th>RMSE</th><th>MAE</th></tr></thead><tbody>{r.perturbation.filter((p:any)=>p.run_id===run.id).map((p:any,j:number)=><tr key={j}><td>{modelLabel[p.model]} · {({noise:'相对噪声',random_missing:'随机缺失',block_missing:'连续缺失'} as any)[p.kind]} {p.strength*100}%</td><td>{p.metrics.RMSE.toPrecision(4)}</td><td>{p.metrics.MAE.toPrecision(4)}</td></tr>)}</tbody></table></details>}
      </>}
      {r.literature?.hits?.map((h:any)=><button className="citation-number" key={h.chunk_id} onClick={()=>cite({id:h.chunk_id,grade:'B',...h,excerpt:h.text})}>{h.title} · {h.page_start?`p.${h.page_start}`:h.section||'原文章节'}</button>)}
    </details>)}
  </section>;
}
