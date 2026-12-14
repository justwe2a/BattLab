import { modelLabel, windowLabel } from "./ChatContent";
import FaultMetrics from "./FaultMetrics";
import { MetricRow, runLabel, type RunSelection } from "./ModelAnalysis";
import type { Branch, Config, Plan, Run } from "./types";

export const targetLabel: Record<string,string> = {
  total_life:"早期总寿命预测", remaining_cycles:"动态 RUL 预测",
  soh:"未来 SOH 估计", fault_presence:"车辆级异常检测",
};

function describe(config: Config) {
  const { target_kind: task="total_life" } = config;
  const settings: Record<string,string> = {
    任务: targetLabel[task],
    模型: config.models.map(m=>modelLabel[m]||m).join("、"),
    评估: config.eval_mode==="cv5" ? "仅交叉验证" : "交叉验证与留出测试",
  };
  if(task==="fault_presence"){
    settings.数据范围=config.ev_scope||"brand2+3";
    settings.车辆聚合=config.vehicle_aggregation||"q90";
    settings.阈值目标=(config.threshold_objective||"f1").toUpperCase();
    settings.阈值范围=config.threshold_scope==="per_brand"?"分品牌":"共享";
    if(config.test_fraction!=null)settings.留出比例=(config.test_fraction*100)+"%";
  } else {
    if(task==="total_life"){
      settings.观测窗=config.window==="early_n" ? "前 "+config.observation_n+" 圈" : windowLabel[config.window]||config.window;
    }else{
      settings.采样步长=config.sampling_step+" 圈";
      if(task==="soh")settings.提前间隔=config.soh_horizon+" 圈";
    }
    if (config.window!=="provided_features")settings.容量处理=config.despike_capacity?"去尖峰":"原始容量";
    settings.目标变换=({auto:"按模型选择",none:"原尺度",log_zscore:"对数与标准化"} as Record<string,string>)[config.target_transform]||config.target_transform;
  }
  return settings;
}

export function ChangeSummary({plan,config}:{plan:Plan; config:Config}) {
  if(!plan.base_config)return null;
  const before=describe(plan.base_config), after=describe(config);
  const changes=Array.from(new Set([...Object.keys(before),...Object.keys(after)])).filter(key=>before[key]!==after[key]);
  return <div className="change-summary" aria-live="polite">
    <strong>{plan.retry_of?"与上次尝试相比":"与来源方案相比"}</strong>
    {changes.length ? <>
      {changes.map(key=><div key={key}>{key}　{before[key]||"不适用"} → <b>{after[key]||"不适用"}</b></div>)}
      <small>其余基线参数不变</small>
    </> : <span>基线参数相同，可展开微调</span>}
  </div>;
}

const fmt=(n:number, task:string)=>n.toLocaleString("en-US",{maximumFractionDigits:task==="soh"?6:3});
const taskOf=(r:Run)=>r.config.target_kind||"total_life";
type Props={runs:Run[]; evaluation:string; branches:Branch[]; selection:RunSelection};

export default function RunComparison({runs,evaluation,branches,selection}:Props){
  const shown=runs.filter(r=>r.result?.metrics[evaluation]);
  const tasks=Array.from(new Set(shown.map(taskOf)));
  const names=new Map(branches.map(b=>[b.id,b.description]));
  if(!shown.length)return <p className="empty-small">所选范围没有这组结果。可切换评估集查看，五折和留出指标分开显示。</p>;
  return <>
    {shown.length<runs.length && <p className="muted">已显示 {shown.length} 次运行，另有 {runs.length-shown.length} 次未评估此集合。</p>}
    {tasks.map(task=>{
      const group=shown.filter(r=>taskOf(r)===task);
      if(task==="fault_presence")return <FaultMetrics key={task} runs={group} evaluation={evaluation} branches={branches} selection={selection}/>;
      const settings=group.map(r=>describe({...r.config,
        target_transform:r.result?.target_transform_resolved||r.config.target_transform}));
      const differences=Object.keys(settings[0]).filter(k=>k!=="模型"&&k!=="任务"&&k!=="评估"&&new Set(settings.map(row=>row[k])).size>1);
      const common=Object.keys(settings[0]).filter(k=>!["模型","任务","评估"].includes(k)&&!differences.includes(k));
      const dynamic=task==="soh"||task==="remaining_cycles";
      return <section key={task} className="metric-group">
        <h4>{targetLabel[task]} <span>{group.length} 次 · {task==="soh"?"容量比例":"圈"}</span></h4>
        <p>{common.map(k=>k+" "+settings[0][k]).join(" · ")}{dynamic && " · 下行按电芯等权"}</p>
        <div className="metrics-table comparison-table" tabIndex={0} aria-label={targetLabel[task]+"对比"}>
          <table>
            <thead><tr><th>模型 / 分支</th><th>样本</th><th>RMSE ↓</th><th>MAE ↓</th><th>MAPE %</th></tr></thead>
            <tbody>{group.map((r,i)=>{
              const m=r.result!.metrics[evaluation];
              return <MetricRow key={r.id} run={r} name={runLabel(r,runs)} branch={names.get(r.branch_id)} selection={selection}
                difference={differences.map(k=>k+" "+settings[i][k]).join(" · ")}>
                <td>{m.n}{m.n_cells!=null&&<small>{m.n_cells} 芯</small>}</td>
                <td className="metric-value">{fmt(m.RMSE,task)}{m.cell_RMSE!=null&&<small>{fmt(m.cell_RMSE,task)}</small>}</td>
                <td>{fmt(m.MAE,task)}{m.cell_MAE!=null&&<small>{fmt(m.cell_MAE,task)}</small>}</td>
                <td>{fmt(m.MAPE_percent,"percent")}</td>
              </MetricRow>;
            })}</tbody>
          </table>
        </div>
      </section>;
    })}
    <details className="run-details">
      <summary>运行详情 · 配置与证据文件</summary>
      {shown.map(r=><div key={r.id}>
        <strong>{runLabel(r,runs)} · {names.get(r.branch_id)} · {targetLabel[taskOf(r)]}</strong>
        <p>实际目标变换 · {r.result?.target_transform_resolved}</p>
        <pre>{JSON.stringify({run_id:r.id,branch_id:r.branch_id,config:r.config,
          evaluation,metrics:r.result!.metrics[evaluation],evidence:"predictions.csv 独立重算"},null,2)}</pre>
      </div>)}
    </details>
  </>;
}
