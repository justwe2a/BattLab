import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Citation } from "./KnowledgePanel";

type ChatCitation = Citation & {model?:string;branch_description?:string;evaluation?:string};
type ArchiveRow = {run_id:string;model:string;branch_description?:string;metrics:Record<string,unknown>};

// Older messages used one citation for multiple evaluations, and the earliest
// reports only retained the Markdown table. Decode these without rewriting them.
function archiveLinks(c:ChatCitation,runs:ArchiveRow[]):ChatCitation[]{
  if(!c.run_id||c.evaluation)return [c];
  const run=runs.find(r=>r.run_id===c.run_id);
  const rows=(c.excerpt||"").split("\n").filter(line=>line.startsWith("|"));
  const first=rows[2]?.split("|")[1]?.trim();
  const branch=run?.branch_description||first?.split(" / ").slice(1).join(" / ");
  const model=run?.model||c.title?.split(" · ").at(-1);
  const splits=run ? Object.keys(run.metrics) : [
    ...(rows.some(line=>/五折|交叉验证|OOF|cv5/.test(line)) ? ["cv5_oof"] : []),
    ...(rows.some(line=>/留出|测试集/.test(line)) ? ["test"] : []),
  ];
  return (splits.length?splits:[undefined]).map(evaluation=>({...c,model,branch_description:branch,evaluation}));
}

export function citationLabel(c:ChatCitation){
  if(c.run_id){
    const label=c.model && (modelLabel[c.model] || c.model);
    const branch=c.branch_description || "实验档案";
    const split=c.evaluation==="test" ? "留出测试" : c.evaluation==="cv5_oof" ? "五折验证" : "查看运行";
    return [label,branch.length>22?branch.slice(0,21)+"…":branch,split].filter(Boolean).join(" · ");
  }
  const known:Record<string,string>={zhang2023evfault:'Zhang 2023',edge2021degradation:'Edge 2021',severson2019:'Severson 2019',tran2020faultalgo:'Tran 2020'};
  const title=known[c.doc_id||''] || (c.title||'本地文献').slice(0,34);
  const location=c.page_start?`p.${c.page_start}${c.page_end&&c.page_end!==c.page_start?`–${c.page_end}`:''}`:(c.section||'原文章节').replace(/^XML\s*[:·]?\s*/i,'').slice(0,48);
  return `${title} · ${location}`;
}

export const modelLabel: Record<string, string> = {
  torch_mlp:"GPU MLP",torch_cnn1d:"GPU CNN1D",custom:"自定义模型",
  dummy: "Dummy",
  logistic_regression:"Logistic",
  variance_linear: "Variance 线性",
  ridge: "Ridge",
  xgboost: "XGBoost",
  elasticnet: "ElasticNet",
  lightgbm: "LightGBM",
};
export const windowLabel: Record<string, string> = {
  official_11_101: "官方兼容 11/101 圈",
  recorded_10_100: "记录圈号 10/100",
  early_n: "早期前 N 圈",
  provided_features: "已有特征表",
  history_to_t:"截至观测圈的历史",
};
export const plotLabel: Record<string, string> = {
  roc_pr_curve:"车辆 ROC / PR 曲线", confusion_matrix:"车辆混淆矩阵", vehicle_risk_ranking:"车辆风险排序",
  model_comparison: "模型误差对比",
  pred_vs_true: "预测 vs 真实散点",
  cell_capacity_curve: "电芯容量曲线",
  delta_q_curve: "放电差分曲线",
  shap_global:"全局特征归因",shap_local:"局部特征贡献",perturbation:"扰动退化曲线",
};

function compactTables(content: string) {
  const lines=content.split('\n'); const output:string[]=[];
  for(let i=0;i<lines.length;i++) {
    const cells=lines[i].split('|').slice(1,-1).map(x=>x.trim());
    const model=cells.findIndex(x=>x==='模型');
    const split=cells.findIndex(x=>/评估/.test(x));
    const rmse=cells.findIndex(x=>/RMSE/.test(x));
    const mae=cells.findIndex(x=>/^MAE/.test(x));
    if(cells.length>4&&model>=0&&split>=0&&rmse>=0&&mae>=0) {
      output.push('| 模型 | 评估集 | RMSE | MAE |','|---|---|---:|---:|');
      i++;
      while(i+1<lines.length&&lines[i+1].trim().startsWith('|')) {
        i++;const row=lines[i].split('|').slice(1,-1).map(x=>x.trim());
        output.push('| '+[model,split,rmse,mae].map(j=>row[j]||'').join(' | ')+' |');
      }
    } else output.push(lines[i]);
  }
  return output.join('\n');
}
function readable(content: string) {
  return compactTables(content)
    .split("\n")
    .filter(
      (line) =>
        !/[A-Z]:[\\/].*\.png/i.test(line) &&
        !/\b(?:run|branch)_[a-z0-9]+\b/.test(line),
    )
    .join("\n")
    .replace(/despike_capacity\s*=\s*true/gi, "去尖峰容量")
    .replace(/despike_capacity\s*=\s*false/gi, "原始容量")
    .replaceAll("target_transform=auto", "自动目标变换")
    .replaceAll("source_extracted", "原文提取")
    .replaceAll("cv5_oof", "五折交叉验证")
    .replaceAll("early_n", "早期前 N 圈")
    .replaceAll("despike=False", "原始容量")
    .replaceAll("去尖峰=False", "原始容量")
    .replaceAll("去尖峰=True", "去尖峰容量")
    .replaceAll("variance_linear", "Variance 线性")
    .replaceAll("official_11_101", "官方兼容 11/101 圈")
    .replaceAll("recorded_10_100", "记录圈号 10/100");
}
export default function ChatContent({
  payload,
  isUser,
  openRun,
  openCitation,
  openChart,
}: {
  payload: Record<string, any>;
  isUser?: boolean;
  openRun?: (runId:string,evaluation?:string) => void;
  openCitation: (c: Citation) => void;
  openChart: (id: string) => void;
}) {
  if(isUser)return <div className="markdown" style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{String(payload.content||"")}</div>;
  function open(c:ChatCitation){
    if(c.run_id && openRun)openRun(c.run_id,c.evaluation);
    else openCitation(c);
  }
  const unique = new Map<string,ChatCitation>();
  const links=(payload.citations || []) as ChatCitation[];
  for (const c of links.flatMap(c=>archiveLinks(c,payload.metric_runs||[]))) {
    const key=JSON.stringify([c.doc_id,c.run_id,c.evaluation,c.page_start,c.page_end,c.section,c.excerpt]);
    if(!unique.has(key))unique.set(key,c);
  }
  const citations = [...unique.values()].map((c,i)=>({...c,originalId:c.id,id:String(i+1)}));
  const text = readable(String(payload.content || "")).replace(
    /\[(\d+)\](?!\()/g,
    (all, id) =>
      citations.some((c) => c.originalId === id) ? `[${citations.find(c=>c.originalId===id)!.id}](#citation-${citations.find(c=>c.originalId===id)!.id})` : all,
  );
  return (
    <>
      <div className="markdown">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            a: ({ href, children }) =>
              href?.startsWith("#citation-") ? (
                <button
                  className="citation-number"
                  onClick={() => {
                    const c = citations.find((c) => c.id === href.slice(10));
                    if (c) open(c);
                  }}
                >
                  {children}
                </button>
              ) : (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              ),
          }}
        >
          {text}
        </ReactMarkdown>
      </div>
      {payload.routing && <details className="run-details"><summary>本轮路由详情</summary><dl>
        <dt>决策来源</dt><dd>{({local_roberta:'本地中文模型',deepseek_fallback:'DeepSeek 低置信度重判',rule_override:'显式约束 / 保守规则'} as Record<string,string>)[payload.routing.route_source]}</dd>
        <dt>档位 / 任务</dt><dd>{payload.routing.tier} / {payload.routing.task_type}</dd>
        <dt>本地校准置信度 / 推理耗时</dt><dd>{(100 * payload.routing.confidence).toFixed(1)}% / {payload.routing.local_latency_ms?.toFixed(1)} ms · CPU</dd>
        <dt>说明</dt><dd>{payload.routing.note || '按冻结模型与验证集阈值路由。'}</dd>
      </dl></details>}
      {!!payload.metric_runs?.length && <details className="run-details"><summary>完整运行条件与精确指标</summary><pre>{JSON.stringify(payload.metric_runs,null,2)}</pre></details>}
      {!payload.metric_runs?.length && /\|[^\n]*RMSE/.test(String(payload.content||'')) && <details className="run-details"><summary>完整原始表格与实验条件</summary><pre>{String(payload.content)}</pre></details>}
      {!!payload.charts?.length && (
        <div className="chart-pills">
          {payload.charts.map((c: any) => (
            <button
              key={c.artifact_id}
              onClick={() => openChart(c.artifact_id)}
            >
              查看图表：{c.title}
            </button>
          ))}
        </div>
      )}
      {!!citations.length && (
        <div className="citation-list">
          {citations.map((c) => (
            <button key={c.id} onClick={() => open(c)} title={c.run_id?[c.title,c.branch_description,"查看运行"].filter(Boolean).join(" · "):c.title}>
              [{c.id}] {citationLabel(c)}
            </button>
          ))}
        </div>
      )}
    </>
  );
}
