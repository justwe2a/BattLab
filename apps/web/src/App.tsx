import ReviewPanel from './ReviewPanel';
import TaskProgress from "./TaskProgress";
import SystemOverview, {routerLabel} from "./SystemOverview";
import EvolutionPanel from "./EvolutionPanel";
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  ArrowUp,
  BarChart3,
  Beaker,
  Check,
  ChevronDown,
  Database,
  GitBranch,
  Image,
  MessageSquare,
  Plus,
  Settings2,
  Sparkles,
  Upload,
  X,
  LoaderCircle,
  Menu,
} from "lucide-react";
import { api, post } from "./api";
import type {
  Experiment,
  DataCard,
  Config,
  Plan,
  ErrorResult,
  Run,
} from "./types";
import RunComparison, { ChangeSummary, targetLabel } from "./RunComparison";
import CodeHistory from "./CodeHistory";
import ModelAnalysis, { runLabel, canExplain, canAssess, assessmentOptions } from "./ModelAnalysis";
import ImportPanel from "./ImportPanel";
import KnowledgePanel, {
  CitationDrawer,
  type Citation,
} from "./KnowledgePanel";
import ChatContent, { modelLabel, windowLabel, plotLabel } from "./ChatContent";

type History = {
  id: string;
  title: string;
  state: string;
  archived?:number;
  dataset_id: string;
}[];
const stateLabel: Record<string, string> = {
  new: "准备实验",
  planning: "正在拟定方案",
  analyzing: "正在分析结果",
  awaiting_confirmation: "等待确认方案",
  running: "正在执行实验",
  ready: "结果已就绪",
  failed: "运行遇到问题",
  cancelled: "已停止运行",
  interrupted: "服务重启中断",
};
const fmt = (n: number) =>
  n.toLocaleString("en-US", { maximumFractionDigits: 3 });
const chartTitle = (kind:string) => kind.startsWith("conformal_") ? "预测区间与实测值" : plotLabel[kind] || kind;

function PlanCard({
  plan,
  busy,
  canAutoReview,
  torchAvailable,
  save,
  confirm,
}: {
  plan: Plan;
  busy: boolean;
  canAutoReview: boolean;
  torchAvailable: boolean;
  save: (config: Config, autoReview: boolean) => void;
  confirm: () => void;
}) {
  const [removed,setRemoved]=useState<string[]>([]);
  const [config, setConfig] = useState(plan.config),
    [open, setOpen] = useState(!!plan.retry_of);
  useEffect(() => setConfig(plan.config), [plan.version, plan.branch_id]);
  const [autoReview,setAutoReview]=useState(!!plan.auto_review);
  useEffect(()=>setAutoReview(!!plan.auto_review),[plan.version,plan.branch_id]);
  const changeTask=(task:string)=>{
    const trajectory=task!=="total_life";
    const omitted=trajectory?config.models.filter(m=>["variance_linear","torch_cnn1d"].includes(m)):[];
    setRemoved(omitted);
    setConfig({...config,target_kind:task,models:config.models.filter(m=>!omitted.includes(m)),
      ...(trajectory?{sampling_step:config.sampling_step??100,soh_horizon:config.soh_horizon??50}:{}),
      window:trajectory?"history_to_t":plan.config.window==="history_to_t"?"official_11_101":plan.config.window});
  };
  const positive=(n:number|null|undefined)=>Number.isInteger(n)&&Number(n)>0;
  const invalid=!config.models.length ? "请至少选择一个适用模型。" :
    config.models.some(m=>m.startsWith("torch_"))&&!torchAvailable ? "此环境缺少 PyTorch，请移除 GPU 模型或先安装依赖。" :
    config.window==="early_n" && (!positive(config.observation_n)||Number(config.observation_n)<3) ? "观测窗至少需要 3 个完整循环。" :
    ["remaining_cycles","soh"].includes(config.target_kind||"")&&!positive(config.sampling_step) ? "采样步长需为正整数。" :
    config.target_kind==="soh"&&!positive(config.soh_horizon) ? "提前间隔需为正整数。" : "";
  const dirty = JSON.stringify(config) !== JSON.stringify(plan.config) || autoReview!==!!plan.auto_review;
  return (
    <section className="plan-card">
      <div className="section-heading">
        <span className="eyebrow">
          <Sparkles size={14} /> EXPERIMENT PLAN
        </span>
        <span className="tag">v{plan.version}</span>
      </div>
      <h3>{plan.retry_of?"检查配置后重新运行":plan.base_config?"确认分支改动":"先确定方法，再让实验自己运行"}</h3>
      {plan.retry_of && <p>已保留上次任务和产物。本次将创建新的运行。</p>}
      <ChangeSummary plan={plan} config={config}/>
      <p>{plan.goal}</p>
      {plan.custom_request&&<div className="plan-note"><strong>准备定制</strong><p>{plan.custom_request}</p><p>定制输入：{plan.custom_observation_input==='raw_history'?'原始容量历史（仅观测时刻以前；代码负责处理）':'现有协议特征（保留方案预处理）'}</p><p>对比基线：{config.models.map(m=>modelLabel[m]||m).join('、')}</p><p>边界：实体/车辆级分组、每折仅提供训练标签；EV 阈值在外部以 OOF 选择。PyTorch 自定义网络在 CPU 隔离执行。</p><p>预算上限：最多 3 轮代码尝试，每轮执行最多 60 秒；仅修复报错，不按测试成绩改代码。</p></div>}
      <div className="plan-facts">
        <div>
          <span>数据与划分</span>
          <strong>{plan.dataset}</strong>
          <small>{plan.split==="entity_80_20_seed0"?"按实体划分 · 80% 训练 / 20% 留出":plan.split}</small>
        </div>
        <div>
          <span>验证方法</span>
          <strong>{config.target_kind==="fault_presence"?"车辆分层 CV（最多五折）":"训练实体内 5 折 CV"}</strong>
          <small>
            {config.eval_mode === "cv5_and_test"
              ? "另列留出测试结果"
              : "暂不评估留出测试集"}
          </small>
        </div>
      </div>
      <div className="model-tags">
        {config.models.map((m) => (
          <span key={m}>{modelLabel[m] || m}</span>
        ))}
      </div>
      <p className="plan-note">{targetLabel[config.target_kind||"total_life"]} ·
        {config.target_kind==="fault_presence"?`范围 ${config.ev_scope} · 聚合 ${config.vehicle_aggregation} · ${config.threshold_scope==="per_brand"?"分品牌阈值":"共享阈值"} · 阈值目标 ${config.threshold_objective?.toUpperCase()} · 品牌×标签分层留出 ${(config.test_fraction??.25)*100}% · 阈值仅训练 OOF选择`:config.target_kind && config.target_kind!=="total_life" ? `截至观测圈历史 · 每 ${config.sampling_step} 圈采样${config.target_kind==="soh"?` · 提前 ${config.soh_horizon} 圈`:""}` : config.dataset_id === "MATR"
          ? windowLabel[config.window]
          : config.window === "provided_features"
            ? "已提供的数值特征"
            : `记录圈号 ≤ ${config.observation_n}`}{" "}
        · {config.target_kind==="fault_presence"?"车辆级标签":config.window==="provided_features"?"每行一个实体":config.despike_capacity ? "物理去尖峰" : "保留原始容量"} · 目标变换{" "}
        {({auto:"按模型选择",none:"原尺度",log_zscore:"对数与标准化"} as Record<string,string>)[config.target_transform] || config.target_transform}
      </p>
      <button className="text-button" onClick={() => setOpen(!open)}>
        <Settings2 size={14} />
        微调常用参数
        <ChevronDown size={14} />
      </button>
      {open && (
        <div className="plan-editor">
          {config.dataset_id === "MATR" && <label>预测任务<select aria-label="预测任务" value={config.target_kind || 'total_life'} onChange={e=>changeTask(e.target.value)}>{Object.entries(targetLabel).filter(([k])=>k!=="fault_presence").map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>}
          {['remaining_cycles','soh'].includes(config.target_kind||'') && <div className="field-grid">
            <label>采样步长（圈）<input aria-label="采样步长" type="number" min="1" value={config.sampling_step??''} onChange={e=>setConfig({...config,sampling_step:Number(e.target.value)})}/></label>
            {config.target_kind==='soh'&&<label>预测提前间隔（圈）<input aria-label="SOH 提前间隔" type="number" min="1" value={config.soh_horizon??''} onChange={e=>setConfig({...config,soh_horizon:Number(e.target.value)})}/></label>}
          </div>}
          {config.target_kind==='fault_presence'&&<div className="field-grid"><label>数据范围<select aria-label="数据范围" value={config.ev_scope||'brand2+3'} onChange={e=>setConfig({...config,ev_scope:e.target.value})}><option value="brand2+3">brand2 + brand3（默认）</option><option value="brand2">brand2</option><option value="brand3">brand3</option></select></label><label>阈值目标<select aria-label="阈值目标" value={config.threshold_objective||'f1'} onChange={e=>setConfig({...config,threshold_objective:e.target.value})}><option value="f1">F1 · 平衡精确率与召回率</option><option value="f2">F2 · 更重视召回率</option></select></label></div>}
          {config.target_kind==='fault_presence'&&<label>阈值范围<select aria-label="阈值范围" value={config.threshold_scope||'shared'} onChange={e=>setConfig({...config,threshold_scope:e.target.value})}><option value="shared">共享阈值（原协议）</option><option value="per_brand">分品牌独立阈值（训练 OOF）</option></select></label>}
          {config.target_kind==='fault_presence'&&<label>车辆聚合策略<select aria-label="车辆聚合策略" value={config.vehicle_aggregation||'q90'} onChange={e=>setConfig({...config,vehicle_aggregation:e.target.value})}><option value="q90">q90 · 片段评分第 90 百分位</option><option value="mean">mean · 片段评分均值</option></select></label>}
          {!!removed.length&&<small className="plan-note">已移除仅支持早期总寿命的 {removed.map(m=>modelLabel[m]).join("、")}。切回后可重新勾选。</small>}
          {!torchAvailable && <small className="muted">神经网络需安装 CUDA PyTorch，其他模型可用 CPU 运行。</small>}
          <div className="checkbox-grid">
            {(config.target_kind==="fault_presence"?["dummy","logistic_regression","xgboost","lightgbm","torch_mlp"]:[
              "dummy",
              ...(config.dataset_id === "MATR" && (!config.target_kind || config.target_kind === "total_life") ? ["variance_linear"] : []),
              "ridge",
              "xgboost", "elasticnet", "lightgbm", "torch_mlp",
              ...(config.dataset_id==="MATR"&&config.target_kind==="total_life"?["torch_cnn1d"]:[]),
            ]).map((m) => (
              <label key={m}>
                <input
                  type="checkbox"
                  checked={config.models.includes(m)}
                  disabled={m.startsWith("torch_")&&!torchAvailable&&!config.models.includes(m)}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      models: e.target.checked
                        ? [...config.models, m]
                        : config.models.filter((x) => x !== m),
                    })
                  }
                />
                {m}
              </label>
            ))}
          </div>
          <div className="field-grid">
            {config.dataset_id === "MATR" && (!config.target_kind || config.target_kind === "total_life") ? (
              <label>
                观测窗
                <select
                  value={config.window}
                  onChange={(e) =>
                    setConfig({ ...config, window: e.target.value })
                  }
                >
                  <option value="official_11_101">官方兼容 11 / 101</option>
                  <option value="recorded_10_100">记录圈号 10 / 100</option>
                </select>
              </label>
            ) : config.dataset_id === "MATR" || config.window === "provided_features" ? null : (
              <label>
                观测窗 N
                <input
                  type="number"
                  min="3"
                  value={config.observation_n ?? 100}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      observation_n: Number(e.target.value),
                    })
                  }
                />
              </label>
            )}
            <label>
              评估范围
              <select
                value={config.eval_mode}
                onChange={(e) =>
                  setConfig({ ...config, eval_mode: e.target.value })
                }
              >
                <option value="cv5">五折 CV（推荐）</option>
                <option value="cv5_and_test">五折 CV + 留出测试</option>
              </select>
            </label>
            <label>
              目标变换
              <select
                disabled={config.target_kind==="fault_presence"}
                value={config.target_transform}
                onChange={(e) =>
                  setConfig({ ...config, target_transform: e.target.value })
                }
              >
                <option value="auto">auto · 按模型</option>
                <option value="none">none · 原尺度</option>
                <option value="log_zscore">ln(y) + Z-score</option>
              </select>
            </label>
            <label className="toggle">
              <input
                type="checkbox"
                disabled={config.window === "provided_features"}
                checked={config.despike_capacity}
                onChange={(e) =>
                  setConfig({ ...config, despike_capacity: e.target.checked })
                }
              />
              通用物理去尖峰
            </label>
          </div>
        </div>
      )}
      {canAutoReview&&plan.tier!=="quick"&&<label className="toggle"><input type="checkbox" checked={autoReview} onChange={e=>setAutoReview(e.target.checked)}/>完成后自动运行深度专家评审</label>}
      {canAutoReview && plan.tier !== "quick" && <small>仅用交叉验证证据 · 三轮评审有 API 费用 · 建议不自动训练</small>}
      {plan.custom_request && !canAutoReview && <p className="plan-note">定制代码由 DeepSeek 生成，会产生 API 费用。请切换到深度解读后再确认，或改用本地基线。</p>}
      {invalid && <p role="alert" className="plan-warning">{invalid}</p>}
      <div className="plan-actions">
        <button className="primary" disabled={busy || dirty || !!invalid || (!!plan.custom_request && !canAutoReview)} onClick={confirm}>
          <Check size={16} />
          {plan.retry_of?"确认重新运行":"按推荐方案执行"}
        </button>
        <button
          disabled={busy || (dirty && !!invalid)}
          onClick={() => (dirty ? save(config,autoReview) : setOpen(true))}
        >
          {dirty ? "保存方案修改" : "修改方案"}
        </button>
      </div>
      <small className="muted">
        {dirty
          ? "参数已修改，请先保存为新版本。"
          : "点击后自主完成训练、独立重算与绘图；旧版本按钮自动失效。"}
      </small>
    </section>
  );
}

export default function App() {
  const [history, setHistory] = useState<History>([]),
    [datasets, setDatasets] = useState<DataCard[]>([]),
    [dataset, setDataset] = useState("MATR");
  const [eid, setEid] = useState(
      localStorage.getItem("battlab-experiment") || "",
    ),
    [exp, setExp] = useState<Experiment | null>(null);
  const [taskId,setTaskId]=useState(''),[overview,setOverview]=useState(false),[reportLinks,setReportLinks]=useState<any>(null);
  const [showArchived,setShowArchived]=useState(false);
  const [evolution,setEvolution]=useState(false);
  const [rename,setRename]=useState('');
  const [mode, setMode] = useState("local"),
    [input, setInput] = useState(""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const [navOpen,setNavOpen]=useState(false);
  const navButton=useRef<HTMLButtonElement>(null);
  const closeNav=useRef<HTMLButtonElement>(null);
  const [removedId,setRemovedId]=useState(()=>sessionStorage.getItem("battlab-undo-delete")||"");
  const [tab, setTab] = useState<"metrics" | "plots" | "data" | "knowledge">(
      ()=>eid && sessionStorage.getItem("battlab-diagnosis")===eid ? "plots" : "metrics",
    ),
    [crossByExperiment,setCrossByExperiment]=useState<Record<string,boolean>>(
      ()=>JSON.parse(sessionStorage.getItem("battlab-comparisons")||"{}"));
  const cross=!!crossByExperiment[eid];
  useEffect(()=>{
    if(tab==="plots" && eid)sessionStorage.setItem("battlab-diagnosis",eid);
    else sessionStorage.removeItem("battlab-diagnosis");
  },[eid,tab]);
  function setCross(value:boolean){
    const next={...crossByExperiment,[eid]:value};
    setCrossByExperiment(next);
    sessionStorage.setItem("battlab-comparisons",JSON.stringify(next));
  }
  const [analysisByBranch, setAnalysisByBranch] = useState<Record<string, {runId?:string; evaluation:string}>>(
    () => JSON.parse(sessionStorage.getItem("battlab-analysis") || "{}"),
  );
  useEffect(() => {
    sessionStorage.setItem("battlab-analysis", JSON.stringify(analysisByBranch));
  }, [analysisByBranch]);
  const [zoom, setZoom] = useState<string | null>(null),
    [branchName, setBranchName] = useState(""),
    [branchEditor, setBranchEditor] = useState(false);
  const conversation=useRef<HTMLElement>(null), analysis=useRef<HTMLElement>(null);
  const refreshSeq=useRef(0);
  function focusPane(pane:"chat"|"analysis", reset=false){
    setNavOpen(false);
    requestAnimationFrame(()=>{
      const node=(pane==="chat"?conversation:analysis).current;
      if(reset)node?.querySelector(".analysis-content")?.scrollTo({top:0});
      if(window.matchMedia("(max-width: 860px)").matches)node?.scrollIntoView({block:"start"});
      node?.focus({preventScroll:true});
    });
  }
  useEffect(()=>{
    if(!navOpen)return;
    closeNav.current?.focus();
    const compact=window.matchMedia("(max-width:1120px)");
    const resize=()=>{if(!compact.matches)setNavOpen(false)};
    compact.addEventListener("change",resize);
    const close=(e:KeyboardEvent)=>{if(e.key==="Escape"){setNavOpen(false);navButton.current?.focus()}};
    document.addEventListener("keydown",close);
    return ()=>{document.removeEventListener("keydown",close);compact.removeEventListener("change",resize)};
  },[navOpen]);
  const currentId = useRef(eid),
    bottom = useRef<HTMLDivElement>(null);
  currentId.current = eid;
  const [sample,setSample]=useState<{import_id:string;filename:string}|null>(null);
  const [system, setSystem] = useState<any>(null),
    [citation, setCitation] = useState<Citation | null>(null);
  useEffect(() => {
    const update = () =>
      api("/system/status")
        .then(setSystem)
        .catch(() =>
          setSystem({ connectionFailed:true }),
        );
    update();
    const timer = setInterval(update, 4000);
    return () => clearInterval(timer);
  }, []);
  const openChart = (id: string) => {
    setTab("plots");
    setZoom(`/api/artifacts/${id}`);
  };
  async function navigation() {
    const [h, d] = await Promise.all([
      api<History>(`/experiments?include_archived=${showArchived}`),
      api<DataCard[]>("/datasets"),
    ]);
    if (!datasets.length && !currentId.current) {
      const saved=sessionStorage.getItem("battlab-dataset");
      const initial=d.find(item=>item.dataset_id===saved) || d.find(item=>item.available!==false);
      if(initial)setDataset(initial.dataset_id);
    }
    setHistory(h);
    setDatasets(d);
  }
  async function refresh(id = eid) {
    if (!id) return;
    const seq=++refreshSeq.current;
    const value = await api<Experiment>(`/experiments/${id}`);
    if (currentId.current === id && seq===refreshSeq.current) {
      setExp(value);
      setTaskId(value.active_task?.task_id||"");
      const report=value.artifacts.filter(a=>a.kind==='report_manifest').at(-1);
      setReportLinks(report?{html_url:`/api/reports/${report.id}/download?format=html`,markdown_url:`/api/reports/${report.id}/download?format=md`}:null);
      setDataset(value.dataset_id);
    }
  }
  useEffect(() => {
    navigation().catch((e) => setError(String(e)));
  }, [showArchived]);
  useEffect(() => {
    setTaskId('');setReportLinks(null);
    setError("");setBranchEditor(false);setBranchName("");setRename("");
    if (!eid) {
      setExp(null);
      return;
    }
    setMode("local");
    localStorage.setItem("battlab-experiment", eid);
    setExp(null);setTaskId('');setReportLinks(null);
    refresh(eid).catch((e) => setError(String(e)));
    const onFocus=()=>{if(!document.hidden && currentId.current===eid)refresh(eid).catch(e=>setError(String(e)))};
    window.addEventListener("focus",onFocus);
    document.addEventListener("visibilitychange",onFocus);
    return ()=>{
      window.removeEventListener("focus",onFocus);
      document.removeEventListener("visibilitychange",onFocus);
    };
  }, [eid]);
  useEffect(() => {
    const stream=bottom.current?.parentElement;
    if(stream)stream.scrollTop=stream.scrollHeight;
  }, [exp?.messages.length,exp?.active_branch_id,exp?.pending_plan?.version,taskId,busy]);
  async function perform(fn: () => Promise<unknown>) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await fn();
      await refresh(currentId.current);
      await navigation();
    } catch (e) {
      setError(String(e));
      await refresh(currentId.current).catch(() => {});
    } finally {
      setBusy(false);
    }
  }
  const isImport = (id: string) => !["MATR", "ev_zhang2023"].includes(id);
  const consentDialog = useRef<HTMLDialogElement>(null);
  function changeEngine(value: string, confirmed = false) {
    const consent = value === "deepseek" && isImport(dataset);
    if (consent && !confirmed) {
      consentDialog.current?.showModal();
      return;
    }
    if (!exp) {
      setMode(value);
      return;
    }
    perform(() => api(`/experiments/${exp.id}/mode`, {
      method: "PATCH", body: JSON.stringify({mode: value, cloud_consent: consent}),
    }));
  }
  async function create(sid = dataset, allowQuestion = false) {
    const d = datasets.find((x) => x.dataset_id === sid);
    if (!allowQuestion && d?.available === false) {
      setTab("data");
      throw new Error(d.unavailable_reason);
    }
    // Consent to use an imported snapshot is scoped to this experiment.
    const engine = exp ? (isImport(sid) ? "local" : exp.mode) : mode;
    const value = await post<Experiment>("/experiments", {
      title: `${d?.name || "MATR"} · 实验 ${history.length + 1}`,
      dataset_id: sid,
      mode: engine,
      cloud_consent: engine === "deepseek" && isImport(sid),
    });
    setMode("local");
    currentId.current = value.id;
    setEid(value.id);
    focusPane("chat");
    setExp(value);
    return value;
  }
  function openImport(){
    setTab("data");
    focusPane("analysis");
    requestAnimationFrame(()=>document.querySelector(".dropzone")?.scrollIntoView({block:"nearest"}));
  }
  function trySample(){
    perform(async()=>{
      if(sessionStorage.getItem("battlab-import")){
        openImport();
        throw new Error("有一份表格正在预览。请先确认或取消当前导入，再打开样例。");
      }
      setSample(await post<{import_id:string;filename:string}>("/imports/sample",{}));
      openImport();
    });
  }
  function recommend(){
    perform(async()=>{
      const target=exp || await create();
      await post("/experiments/"+target.id+"/recommendation",{branch_id:target.active_branch_id});
      setTab("metrics");
    });
  }
  async function send(text = input, run?: Run) {
    if (!text.trim()) return;
    await perform(async () => {
      const id = eid || (await create(dataset, /什么是|是什么|什么意思|解释|原理|文献|术语|机理|what is|define/i.test(text))).id;
      setInput("");
      await post(`/experiments/${id}/chat`, {
        message: text,
        branch_id: exp?.id === id ? exp.active_branch_id : undefined,
        ...(run && {analysis_run_id: run.id, analysis_evaluation: evaluation}),
      });
    });
  }
  const branch = exp?.active_branch_id;
  const child=exp?.branches.find(b=>b.id===branch)?.parent_branch_id;
  const retry=exp?.retry_task;
  const messages =
    exp?.messages.filter(
      (m) => m.branch_id === branch && ["user", "assistant"].includes(m.role),
    ) || [];
  const events =
    exp?.messages.filter((m) => m.branch_id === branch && m.role === "event") ||
    [];
  const lastEvent = events.at(-1)?.payload;
  const active =
    busy || !!taskId || ["running", "planning", "analyzing"].includes(exp?.state || "");
  const runs =
    exp?.runs.filter(
      (r) => r.status === "completed" && (cross || r.branch_id === branch),
    ) || [];
  const branchRuns =
    exp?.runs.filter(
      (r) => r.status === "completed" && r.branch_id === branch,
    ) || [];
  const choice = branch ? analysisByBranch[branch] : undefined;
  const evaluation = choice?.evaluation ?? "cv5_oof";
  const latest = branchRuns.at(-1)?.config;
  const selected = branchRuns.find(r => r.id === choice?.runId) ?? branchRuns.at(-1);
  // Don't silently change the model when the user switches to a missing evaluation.
  const analysisRun = selected?.result?.metrics[evaluation] ? selected : undefined;
  const branchNameForRun = exp?.branches.find(b => b.id === branch)?.description;
  const isEV=exp?.dataset_id==="ev_zhang2023";
  const assessment = evaluation === "test" ? "留出测试" : isEV ? "车辆交叉验证" : "五折交叉验证";
  const subject = selected && `${runLabel(selected, branchRuns)} · ${targetLabel[selected.config.target_kind || "total_life"]} · ${assessment}`;
  const selection = { selectedId: analysisRun?.id, busy: active, onSelect: selectMetric };
  function chooseAnalysis(bid: string, runId: string | undefined, split: string) {
    setAnalysisByBranch(old => ({...old, [bid]: {runId, evaluation: split}}));
  }
  function openRun(runId:string,split?:string){
    if(active){setError("请在当前任务结束后打开历史运行。");return}
    perform(async()=>{
      const run=await api<Run & {experiment_id:string}>("/runs/"+runId);
      const evaluation=split||Object.keys(run.result?.metrics||{})[0];
      if(!evaluation||!run.result?.metrics[evaluation])throw new Error("该运行没有对应评估集，无法定位。");
      const target=await api<Experiment>("/experiments/"+run.experiment_id);
      if(target.active_branch_id!==run.branch_id)
        await post("/experiments/"+run.experiment_id+"/branches/"+run.branch_id+"/select",{});
      chooseAnalysis(run.branch_id,run.id,evaluation);
      setEid(run.experiment_id);
      setTab("plots");
      focusPane("analysis",true);
    });
  }
  function selectMetric(run: Run) {
    if (!exp || active) return;
    const show = () => {
      chooseAnalysis(run.branch_id, run.id, evaluation);
      focusPane("analysis",true);
      setTab("plots");
    };
    if (run.branch_id === branch) return show();
    perform(async () => {
      // Tools register their artifacts in the active branch, so switch first.
      await post(`/experiments/${exp.id}/branches/${run.branch_id}/select`, {});
      show();
    });
  }
  const errorMessage = exp?.messages
    .filter(
      (m) =>
        m.branch_id === branch &&
        m.role === "tool" &&
        m.payload.name === "inspect_errors" &&
        !!analysisRun &&
        m.payload.result?.run_id === analysisRun.id &&
        m.payload.result?.evaluation === evaluation,
    )
    .at(-1);
  const errors = errorMessage?.payload.result as ErrorResult | undefined;
  const charts =
    exp?.artifacts.filter(
      (a) => a.branch_id === branch && a.path.endsWith(".png"),
    ) || [];
  const card = exp?.data_card || datasets.find((d) => d.dataset_id === dataset);
  const needsData = card?.available === false;
  const shapAvailable=!!system?.capabilities?.shap;
  const torchAvailable=!!system?.capabilities?.torch;
  const literatureAvailable=!!system?.documents && system.qdrant_online && system.capabilities?.retrieval;
  const imported=card && isImport(card.dataset_id);
  const showExplanation=analysisRun && canExplain(analysisRun,shapAvailable);
  const options=analysisRun && canAssess(analysisRun,torchAvailable) && assessmentOptions(analysisRun,card,evaluation);
  const showAssessment=options && (options.hasNoiseInput || options.intervalReady);
  const hasCurves = card?.table_type !== "feature_table" && card?.table_type !== "ev_segments";
  const offerF2 = isEV && latest && latest.threshold_objective!=="f2";
  const offerDespike = !isEV && latest && hasCurves && !latest.despike_capacity &&
    (card?.dataset_id==="MATR" || !!card?.config.nominal_capacity_ah);

  const labels: Record<string, string> = {
    cv5_oof: isEV ? "车辆交叉验证（最多五折）· 折外预测" : "五折 CV · 折外预测",
    test: "留出测试集",
  };
  const evaluationPicker = (
    <div className="segmented" aria-label="评估集">
      {(["cv5_oof", "test"] as const).map(split => (
        <button key={split} className={evaluation===split ? "active" : ""}
          aria-pressed={evaluation===split}
          disabled={busy || !branch}
          onClick={() => branch && chooseAnalysis(branch, selected?.id, split)}>
          {split==="test" ? "留出测试" : isEV ? "车辆交叉验证" : "五折交叉验证"}
        </button>
      ))}
    </div>
  );
  async function tool(name: string, args: unknown) {
    if (!exp) return;
    await perform(async () => {
      await post(`/experiments/${exp.id}/tools/${name}`, args);
    });
  }
  function inspect() {
    if (!analysisRun) return;
    setTab("plots");
    focusPane("analysis",true);
    tool("inspect_errors", { run_id: analysisRun.id, evaluation, top_k: 5 });
  }
  function plot(cell: ErrorResult["cells"][number]) {
    if (!analysisRun) return;
    const config = analysisRun.config;
    const observation = cell.sample_id?.match(/@(\d+)$/)?.[1];
    setTab("plots");
    tool("plot_artifacts", {
      kind: "cell_capacity_curve",
      run_ids: [analysisRun.id], evaluation, window: config.window,
      cell_id: cell.cell_id,
      first_n: observation ? Number(observation) : config.observation_n || card?.config.observation_n ||
        (config.window === "recorded_10_100" ? 100 : 101),
    });
  }
  function depth(id: string, seen = new Set<string>()): number {
    if (seen.has(id)) return 0;
    seen.add(id);
    const b = exp?.branches.find((b) => b.id === id);
    return b?.parent_branch_id ? 1 + depth(b.parent_branch_id, seen) : 0;
  }
  return (
    <div className="workbench">
      <div className="mobile-switch">
        <button ref={navButton} aria-expanded={navOpen} aria-controls="navigation" onClick={()=>setNavOpen(true)}><Menu size={16}/>实验与分支</button>
        <button onClick={()=>focusPane("chat")}><MessageSquare size={15}/>回到对话</button>
        <button onClick={()=>focusPane("analysis")}><BarChart3 size={15}/>查看分析</button>
      </div>
      {navOpen && <div className="nav-backdrop" onClick={()=>setNavOpen(false)}/>}
      <aside id="navigation" className={"sidebar"+(navOpen?" is-open":"")} aria-label="实验与分支导航">
        <button ref={closeNav} className="nav-dismiss" aria-label="关闭导航" onClick={()=>{setNavOpen(false);navButton.current?.focus()}}><X size={18}/></button>
        <div className="brand">
          <span className="brand-icon">
            <Activity size={23} />
          </span>
          <div>
            BattLab<small>BATTERY RESEARCH STUDIO</small>
          </div>
        </div>
        <button
          className="primary new-experiment"
          disabled={active || needsData}
          onClick={() => perform(() => create())}
        >
          <Plus size={17} />
          新建实验
        </button>
        <div className="nav-heading">
          实验记录 <span>{history.length}</span>
        </div>
        <label className="archive-toggle"><input type="checkbox" checked={showArchived} onChange={e=>setShowArchived(e.target.checked)}/>显示已归档</label>
        {removedId && <button disabled={active} onClick={()=>perform(async()=>{
          await post("/experiments/"+removedId+"/restore",{});
          setEid(removedId);setRemovedId("");sessionStorage.removeItem("battlab-undo-delete");
        })}>撤销上一次删除</button>}
        {exp&&<details className="experiment-manage" key={exp.id}>
          <summary>管理当前实验</summary>
          <input aria-label="实验新名称" value={rename} onChange={e=>setRename(e.target.value)} placeholder={exp.title}/>
          <button disabled={active||!rename.trim()} onClick={()=>perform(async()=>{
            await api("/experiments/"+eid,{method:"PATCH",body:JSON.stringify({title:rename})});setRename("");
          })}>重命名</button>
          <button disabled={active} onClick={()=>perform(()=>api("/experiments/"+eid,{method:"PATCH",body:JSON.stringify({archived:!exp.archived})}))}>{exp.archived?"取消归档":"归档隐藏"}</button>
          <details><summary>删除选项</summary>
            <p>仅从列表移除，文件保留。需要日后查看时建议归档。</p>
            <button disabled={active} onClick={()=>perform(async()=>{
              await api("/experiments/"+eid,{method:"DELETE"});
              sessionStorage.setItem("battlab-undo-delete",eid);
              setRemovedId(eid);setEid("");currentId.current="";localStorage.removeItem("battlab-experiment");
            })}>删除记录（保留产物）</button>
          </details>
        </details>}
        <nav className="experiments">
          {history.map((h) => (
            <button
              key={h.id}
              disabled={active}
              className={h.id === eid ? "selected" : ""}
              onClick={() => {setEid(h.id);setTab("metrics");focusPane("chat")}}
            >
              <MessageSquare size={15} />
              <span>
                {h.archived?"[已归档] ":""}{h.title}
                <small>{stateLabel[h.state] || h.state}</small>
              </span>
            </button>
          ))}
          {!history.length && (
            <p className="empty-small">你的第一个发现，从这里开始。</p>
          )}
        </nav>
        <div className="nav-heading">
          数据集 <Database size={14} />
        </div>
        <select
          aria-label="数据集"
          value={dataset}
          disabled={active}
          onChange={(e) => {
            sessionStorage.setItem("battlab-dataset", e.target.value);
            setDataset(e.target.value);
            focusPane("chat");
            setMode("local");
            setEid("");
            setExp(null);
            localStorage.removeItem("battlab-experiment");
            setTab("data");
          }}
        >
          {datasets.map((d) => (
            <option key={d.dataset_id} value={d.dataset_id}>
              {d.name}{d.available === false ? " · 待准备" : ""}
            </option>
          ))}
        </select>
        <button className="import-button" onClick={openImport}>
          <Upload size={15} />
          导入 CSV / Excel
          <ArrowUpRight size={14} />
        </button>
        <div className="nav-heading">
          实验分支{" "}
          <button
            className="icon-button"
            aria-label="新建分支"
            disabled={!exp || active || !!exp.pending_plan}
            onClick={() => setBranchEditor(!branchEditor)}
          >
            <Plus size={15} />
          </button>
        </div>
        {branchEditor && (
          <form
            className="branch-form"
            onSubmit={(e) => {
              e.preventDefault();
              if (branchName.trim() && exp)
                perform(async () => {
                  await post(`/experiments/${exp.id}/branches`, {
                    description: branchName,
                  });
                  setBranchEditor(false);focusPane("chat");
                  setBranchName("");
                });
            }}
          >
            <input
              aria-label="分支修改说明"
              placeholder="这次想探索什么？"
              value={branchName}
              onChange={(e) => setBranchName(e.target.value)}
            />
            <button disabled={active || !branchName.trim()}>创建</button>
          </form>
        )}
        <div className="branches">
          {exp?.branches.map((b) => (
            <button
              className={b.id === branch ? "selected" : ""}
              disabled={active}
              style={{ paddingLeft: 12 + depth(b.id) * 14 }}
              key={b.id}
              title={b.description}
              onClick={() => perform(async()=>{
                await post("/experiments/"+exp.id+"/branches/"+b.id+"/select",{});
                focusPane("chat");
              })}
            >
              <GitBranch size={14} />
              <span>
                {b.description}
                <small>
                  {b.parent_branch_id ? "子分支 · " + b.id.slice(-5) : "主分支"}
                </small>
              </span>
              {b.id === branch && <span className="status-dot" />}
            </button>
          ))}
        </div>
        <div className="sidebar-footer">
          <span className="status-dot" />
          本机实验室
          <small>实验、分支与知识，保存在本机。</small>
        </div>
      </aside>
      <main className="conversation" tabIndex={-1} ref={conversation} aria-label="实验对话" inert={navOpen}>
        <header className="conversation-header">
          <div>
            <div className="eyebrow">EXPERIMENT WORKSPACE</div>
            <h1 title={exp?.title}>{exp?.title || "把问题变成一次实验"}</h1>
            {branchNameForRun && <small className="branch-caption" title={branchNameForRun}><GitBranch size={12}/>{branchNameForRun}</small>}
          </div>
          <span className={"state-pill " + (active ? "working" : "")}>
            {active ? (
              <LoaderCircle size={12} className="spin" />
            ) : (
              <span className="status-dot" />
            )}
            {active ? "实验进行中" : stateLabel[exp?.state || "new"]}
          </span>
        </header>
        <div className="workspace-toolbar">
          <label>
            对话引擎
            <select
              aria-label="对话引擎"
              value={exp?.mode || mode}
              disabled={active}
              onChange={e => changeEngine(e.target.value)}
            >
              <option value="local">本地离线模式（零费用）</option>
              <option value="deepseek">DeepSeek 深度解读</option>
            </select>
          </label>
          <button className="overview-entry" onClick={()=>setEvolution(true)}>经验与演进</button>
          <div className="system-status" onClick={()=>setOverview(true)} title="点击查看费用与系统概览">
            <button className="overview-entry" onClick={(e)=>{e.stopPropagation();setOverview(true)}}>费用与状态 ▾</button>
            {!system ? <span>正在查询服务状态…</span> : system.connectionFailed ? <span className="offline">暂时连不上服务</span> : <>
              <span className={system.router_status==='ready'?'online':''}>{routerLabel(system)}</span>
              <span className={system.qdrant_online?'online':'offline'}>
                {system.qdrant_online?'Qdrant 在线':'Qdrant 离线'}{!system.qdrant_online && system.terms>0?' · 术语可查':''}
              </span>
            <button
              onClick={(e) => {
                e.stopPropagation();setSystem((s: any) => ({ ...s, models_state: "loading" }));
                post("/system/warmup", {}).catch((e) => setError(String(e)));
              }}
              disabled={
                !system.capabilities?.retrieval ||
                system?.models_state === "loading" ||
                system?.models_state === "ready"
              }
            >
              {!system.capabilities?.retrieval ? "GPU 检索未安装" : system.models_state === "ready"
                ? "GPU 检索就绪"
                : system?.models_state === "loading"
                  ? "GPU 模型加载中…"
                  : system?.models_state === "unavailable"
                    ? "GPU 暂不可用 · 重试"
                    : "GPU 未加载 · 预热"}
            </button></>}
          </div>
          <small>
            {(exp?.mode || mode) === "deepseek"
              ? "DeepSeek 会接收任务摘要、实验结果与必要文献片段。"
              : "本地模式直接展示可核查结果与文献，零 API 费用。"}
          </small>
        </div>
        <div className="chat-scroll">
          {!messages.length && branchRuns.length>0 && <section className="plan-card"><span className="eyebrow">当前分支 · 运行概览</span><h3>已有 {branchRuns.length} 个已核验运行</h3><p>{branchRuns.map(r=>modelLabel[r.model]||r.model).join(' · ')}</p><p>结果与图表已保留，可以直接追问、对比或建立新分支。</p><button onClick={()=>{setTab("metrics");focusPane("analysis")}}>查看指标对比</button></section>}
          {!messages.length && !branchRuns.length && !exp?.pending_plan && !retry && (
            <div className="welcome">
              <div className="welcome-icon">
                <Beaker size={30} />
              </div>
              <div className="eyebrow">ASK. EXPERIMENT. UNDERSTAND.</div>
              <h2>{child?"从已有配置继续":needsData?"从第一份数据开始":imported?"数据已就绪，选择实验起点":"从一个好问题开始。"}</h2>
              <p>{needsData?"使用合成样例体验完整流程，无需配置大模型或下载电池数据。":
                imported ? <>{card.name}<br/>{card.entities} 个实体 · 训练 {card.train_cells} / 留出 {card.test_cells}</> :
                "描述你的问题，或从推荐方案开始。确认后才会训练。"}</p>
              <div className="starter-cards">
                {needsData ? system?.capabilities?.sample && <button disabled={active} onClick={trySample}>
                  <span className="recommended">离线体验</span>
                  <strong>用样例跑一次</strong>
                  <span>合成特征表 · 先确认映射，再比较三个模型 <ArrowUpRight size={16}/></span>
                </button> : <button disabled={active || !card} onClick={recommend}>
                  <span className="recommended">推荐起点</span>
                  <strong>{child?"沿用父分支配置":dataset==="ev_zhang2023"?"建立车辆级故障检测基线":"建立一组可信的寿命基线"}</strong>
                  <span>{child?"查看继承的参数，可在确认前调整":dataset==="ev_zhang2023"?"四模型 · 车辆分层验证与留出测试":"三个模型 · 五折交叉验证"} · 确认后运行 <ArrowUpRight size={16}/></span>
                </button>}
                <button disabled={active} onClick={openImport}>
                  <strong>导入我的表格</strong>
                  <span>CSV / Excel · 预览和确认字段 <ArrowUpRight size={16}/></span>
                </button>
                {needsData && <details className="setup-note"><summary>如何启用 {card.name}？</summary>
                  {dataset==="MATR" ? <p>将两批官方 .mat 放至 data/raw/matr/，在项目根目录运行 <code>.venv/Scripts/python.exe scripts/run_m1_baselines.py --prepare-only</code> 后刷新。</p>
                    : <p>将 brand2、brand3 官方归档放至 data/raw/ev_zhang2023/，按 docs/environment/PUBLIC_SETUP.md 生成 Parquet 后刷新。</p>}
                </details>}
              </div>
            </div>
          )}
          {messages.filter(m=>!retry || m.role!=="assistant" || m.payload.task_id!==retry.task_id ||
            m.payload.content!==retry.error).map((m) => (
            <article className={"chat-message " + m.role} key={m.id}>
              <div className="message-author">
                {m.role === "user" ? (
                  "你"
                ) : (
                  <>
                    <span className="mini-logo">
                      <Activity size={13} />
                    </span>
                    BattLab{" "}
                    <small>{exp?.mode === "local" ? "LOCAL" : "AGENT"}</small>
                  </>
                )}
              </div>
              <ChatContent
                isUser={m.role==="user"} openRun={openRun}
                payload={m.payload}
                openCitation={setCitation}
                openChart={openChart}
              />
            </article>
          ))}
          {!!messages.length && !branchRuns.length && !exp?.pending_plan && !active && !retry && (
            <div className="followups">
              {needsData ? system?.capabilities?.sample && <button onClick={trySample}>用样例跑一次</button>
                : <button onClick={recommend}>生成推荐基线方案</button>}
              <button onClick={openImport}>导入我的表格</button>
            </div>
          )}
          {retry && exp && !active && !exp.pending_plan && (
            <section className="retry-card" role="status">
              <strong>{stateLabel[retry.status]} · 方案 v{retry.plan_version}</strong>
              <p>{retry.error||"本次尝试未完成。"}</p>
              <small>已完成的结果保留。重新打开方案不会启动训练。</small>
              <button onClick={()=>perform(()=>post("/experiments/"+exp.id+"/tasks/"+retry.task_id+"/retry",{branch_id:retry.branch_id}))}>
                修改后重试
              </button>
            </section>
          )}
          {exp?.pending_plan && !taskId && (
            <PlanCard
              key={exp.id+":"+branch+":"+exp.pending_plan.version}
              plan={exp.pending_plan}
              busy={active}
              torchAvailable={torchAvailable}
              canAutoReview={exp.mode==="deepseek"}
              save={(config,autoReview) =>
                perform(() =>
                  api(`/experiments/${exp.id}/plan`, {
                    method: "PATCH",
                    body: JSON.stringify({
                      branch_id: branch,
                      plan_version: exp.pending_plan!.version,
                      config, auto_review:autoReview,
                    }),
                  }),
                )
              }
              confirm={() =>
                perform(() =>
                  post<any>(`/experiments/${exp.id}/confirm?background=true`, {
                    branch_id: branch,
                    plan_version: exp.pending_plan!.version,
                  }).then(value=>setTaskId(value.task_id)),
                )
              }
            />
          )}
          {taskId && <TaskProgress key={taskId} id={taskId} done={()=>{
            setTaskId("");
            Promise.all([refresh(),navigation()]).catch(e=>setError(String(e)));
          }}/>}
          {active && !taskId && (
            <div className="live-status" role="status">
              <LoaderCircle className="spin" size={16} />
              {lastEvent?.status === "started"
                ? lastEvent.label || `正在运行 ${lastEvent.tool}…`
                : "正在准备方案或分析结果…"}
            </div>
          )}
          {branchRuns.length > 0 && !active && !exp?.pending_plan && (
            <div className="followups">
              <div className="eyebrow">继续探索 · {subject}{!analysisRun && "（未评估）"}</div>
              <button disabled={!analysisRun} onClick={inspect}>
                {exp?.dataset_id==="ev_zhang2023"?"分析漏检与误报车辆":"分析误差最大的电芯"}
                <ArrowUpRight size={14} />
              </button>
              {literatureAvailable && !showExplanation && <button
                disabled={!analysisRun}
                onClick={() => analysisRun && send(
                  exp?.dataset_id==="ev_zhang2023" && canExplain(analysisRun,shapAvailable)
                    ? `用 SHAP 和 Zhang 文献解释当前分支 ${analysisRun.model} 的${assessment}结果及高风险或漏检车辆原因`
                    : `请结合文献解释当前分支 ${analysisRun.model} 的${assessment}结果与适用边界`,
                  analysisRun)}
              >
                结合文献理解结果
                <ArrowUpRight size={14} />
              </button>}
              {exp && new Set(exp.runs.filter(r=>r.status==="completed").map(r=>r.branch_id)).size>1 && <button
                onClick={() => {
                  setCross(true);
                  setTab("metrics");
                  focusPane("analysis",true);
                }}
              >
                跨分支对比结果
                <ArrowUpRight size={14} />
              </button>}
              {analysisRun && showExplanation && <button onClick={()=>send("请用 SHAP 解释当前分支 "+analysisRun.model+" 的"+assessment+"结果"+(literatureAvailable?"，结合文献简明说明":""), analysisRun)}>解释该模型（SHAP）<Sparkles size={14}/></button>}
              {analysisRun && showAssessment && <button onClick={()=>{
                setTab("plots");focusPane("analysis");
                requestAnimationFrame(()=>document.getElementById("model-analysis")?.scrollIntoView({block:"nearest"}));
              }}>{!options.hasNoiseInput?"评估预测区间":card?.table_type==="feature_table"?"选择特征评估噪声":"评估噪声与预测区间"}<ArrowUpRight size={14}/></button>}
              {imported && !showAssessment && !showExplanation && charts.length>0 &&
                <button onClick={()=>{setTab("plots");focusPane("analysis")}}>查看已有图表<ArrowUpRight size={14}/></button>}
              {(offerF2||offerDespike) && <div className="eyebrow">
                新建分支 · 沿用本分支最近完成的方案 · {targetLabel[latest?.target_kind || "total_life"]}
              </div>}
              {offerF2&&<button onClick={()=>send("新建 F2 安全阈值分支")}>新建 F2 安全阈值分支<GitBranch size={14}/></button>}
              {offerDespike && (
                  <button
                    onClick={() =>
                      send("新建去尖峰分支")
                    }
                  >
                    新建去尖峰分支重跑
                    <GitBranch size={14} />
                  </button>
                )}
            </div>
          )}
          <div ref={bottom} />
        </div>
        <div className="composer-wrap">
          {error && (
            <div className="error-banner" role="alert">
              {error}
              <button
                className="icon-button"
                aria-label="关闭错误提示"
                onClick={() => setError("")}
              >
                <X size={14} />
              </button>
            </div>
          )}
          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              send();
            }}
          >
            <textarea
              aria-label="实验需求或追问"
              placeholder="描述实验目标，或追问一个结果… / Ask anything about your experiment"
              rows={2}
              value={input}
              disabled={busy}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <div>
              <span>自然语言交互 · Enter 发送 / Shift + Enter 换行</span>
              <button
                className="send-button"
                aria-label="发送"
                disabled={busy || !input.trim()}
              >
                <ArrowUp size={18} />
              </button>
            </div>
          </form>
          <p className="composer-note">
            方案由你确认，结果由数据回答。原始实验与分支记录始终保留。
          </p>
        </div>
      </main>
      {evolution&&<EvolutionPanel close={()=>setEvolution(false)}/>}
      <dialog className="cloud-consent" ref={consentDialog} aria-labelledby="consent-title">
        <h3 id="consent-title">允许本次实验使用 DeepSeek 吗？</h3>
        <p>当前使用导入数据。深度解读会产生 API 费用，可能发送任务描述、字段名、统计摘要、样本标识、分析结果及必要的代码与文献片段。</p>
        <form method="dialog" className="plan-actions">
          <button>保持本地模式</button>
          <button className="primary" onClick={() => changeEngine("deepseek", true)}>允许并启用</button>
        </form>
      </dialog>
      {overview&&<SystemOverview system={system} close={()=>setOverview(false)}/>}
      <aside className="analysis-panel" tabIndex={-1} ref={analysis} aria-label="实验分析画布" inert={navOpen}>
        <header className="analysis-header">
          <div className="eyebrow">LIVE ANALYSIS</div>
          <h2 data-testid="analysis-title">
            实验分析画布<span className="tag">{cross&&tab==="metrics"?"当前 "+branchRuns.length+" 次 · 跨分支 "+runs.length+" 次":branchRuns.length+" 次运行"}</span>
          </h2>
          <div className="report-actions" data-testid="report-actions">
            <button disabled={!exp?.runs.some(r=>r.status==="completed")||busy||!!taskId} onClick={()=>perform(async()=>{setReportLinks(await post(`/experiments/${exp!.id}/report`,{}))})}>生成实验报告</button>
            {reportLinks&&<div className="report-links"><a target="_blank" rel="noreferrer" href={reportLinks.html_url+'&inline=true'}>预览 HTML</a><a href={reportLinks.html_url}>下载 HTML</a><a href={reportLinks.markdown_url}>下载 Markdown</a></div>}
          </div>
          {!!exp?.runs.length && <small className="export-note">报告覆盖全部分支，可能包含源码、调试日志和本机路径。分享前请检查。</small>}
        </header>
        <div className="tabs" role="tablist">
          {(
            [
              ["metrics", "指标对比", BarChart3],
              ["plots", "图表与诊断", Image],
              ["data", "数据与导入", Database],
              ["knowledge", "知识与机理", Sparkles],
            ] as const
          ).map(([key, label, Icon]) => (
            <button
              role="tab"
              aria-selected={tab === key}
              key={key}
              className={tab === key ? "active" : ""}
              onClick={() => setTab(key)}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </div>
        <div className="analysis-content" key={tab==="plots"||tab==="metrics"?tab+":"+branch:tab}>
          {tab === "metrics" && (
            <>
              <div className="section-heading">
                <h3>模型表现</h3>
                <label className="inline-check">
                  <input
                    type="checkbox"
                    checked={cross}
                    onChange={(e) => setCross(e.target.checked)}
                  />
                  跨分支
                </label>
              </div>
              {evaluationPicker}
              <p className="muted">
                {exp?.dataset_id==="ev_zhang2023"?`${labels[evaluation]} · 车辆正常/异常分类`:`${labels[evaluation]} · RMSE / MAE：寿命任务为圈，SOH 为比例；多时刻另列等电芯权重指标。`}
              </p>
              {runs.length>0 && <p className="muted">点击指标行查看对应运行的诊断。{cross && "选择其他分支的运行会切换到该分支。"}</p>}
              {!runs.length ? (
                <div className="empty-canvas">
                  <BarChart3 size={34} />
                  <h3>让数据开口说话</h3>
                  <p>
                    确认左侧方案后，模型指标会出现在这里。
                    <br />
                    每个数字都来自落盘预测的独立重算。
                  </p>
                  <div className="placeholder-bars">
                    <i />
                    <i />
                    <i />
                  </div>
                </div>
              ) : (
                <RunComparison runs={runs} evaluation={evaluation} branches={exp?.branches||[]} selection={selection}/>
              )}
              <div className="science-note">
                <Check size={16} />
                <p>
                  按实体划分，预处理仅在训练折拟合。
                  <br />
                  比较不同窗口或数据集时，请同时考虑实验条件。
                </p>
              </div>
            </>
          )}
          {tab === "plots" && (
            <>
              <section className="run-diagnosis">
                {evaluationPicker}
                <label>分析对象
                  <select aria-label="分析模型" disabled={active || !branchRuns.length}
                    value={selected?.id || ""}
                    onChange={e=>branch && chooseAnalysis(branch, e.target.value, evaluation)}>
                    {!branchRuns.length && <option value="">当前分支暂无已完成运行</option>}
                    {branchRuns.map(r=><option key={r.id} value={r.id}>
                      {runLabel(r,branchRuns)} · {r.config.target_kind==="fault_presence"
                        ? [r.config.vehicle_aggregation,r.config.threshold_objective, r.config.threshold_scope==="per_brand"?"分品牌阈值":"共享阈值"].join(" / ")
                        : r.config.target_kind==="soh" ? `SOH · 提前 ${r.config.soh_horizon} 圈`
                        : r.config.target_kind==="remaining_cycles" ? `动态 RUL · 步长 ${r.config.sampling_step} 圈`
                        : r.config.window==="provided_features"?"已有特征表":r.config.despike_capacity?"去尖峰":"原始容量"}
                      {!r.result?.metrics[evaluation] && "（未评估）"}
                    </option>)}
                  </select>
                </label>
                {selected && <p className="analysis-subject" title={selected.id}>
                  {branchNameForRun} · {subject}
                </p>}
              <div className="section-heading">
                <h3>误差诊断</h3>
                <button disabled={active || !analysisRun} onClick={inspect}>
                  <Activity size={14} />
                  分析当前模型
                </button>
              </div>
              {errors ? (
                <>
                  <p className="muted">
                    {labels[errors.evaluation]} · {exp?.dataset_id==="ev_zhang2023"?"优先查看漏检/误报车辆":"误差最大的电芯"}
                  </p>
                  <div className="metrics-table">
                    <table>
                      <thead>
                        <tr>
                          <th>实体</th>
                          <th>参考</th>
                          <th>预测</th>
                          <th>绝对误差</th>
                          <th>操作</th>
                        </tr>
                      </thead>
                      <tbody>
                        {errors.cells.map((c) => (
                          <tr key={c.sample_id || c.cell_id}>
                            <td>
                              {c.vehicle_id||c.sample_id || c.cell_id}{c.error_type&&<small>{c.error_type} · 风险 {c.y_score?.toFixed(3)} / 阈值 {c.threshold?.toFixed(3)}</small>}
                              {c.capacity_anomalies.length > 0 && (
                                <span
                                  className="anomaly-dot"
                                  title="检测到容量异常"
                                />
                              )}
                            </td>
                            <td>{fmt(c.y_true)}</td>
                            <td>{fmt(c.y_pred)}</td>
                            <td>{fmt(c.absolute_error)}</td>
                            <td>
                              <button
                                disabled={active || !analysisRun || (c.vehicle_id ? !canExplain(analysisRun,shapAvailable) : !hasCurves)}
                                onClick={() => c.vehicle_id?tool("explain_run",{run_id:errors.run_id,evaluation:errors.evaluation,vehicle_id:c.vehicle_id}):plot(c)}
                                title={
                                  c.vehicle_id
                                    ? analysisRun && canExplain(analysisRun,shapAvailable) ? "解释该车辆的代表片段" : "该模型暂不支持 SHAP"
                                    : hasCurves
                                    ? "画容量曲线"
                                    : "特征表不含原始曲线"
                                }
                              >
                                {c.vehicle_id?"解释车辆（SHAP）":"容量曲线"}
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="muted">
                  {selected && !analysisRun
                    ? "此运行没有所选评估集的结果，请切换评估集或选择另一运行。"
                    : "选择一次诊断，查看误差最大的样本或漏检、误报车辆。"}
                </p>
              )}
              </section>
              <ModelAnalysis card={card} shapAvailable={shapAvailable} torchAvailable={torchAvailable} artifacts={exp?.artifacts.filter(a=>a.branch_id===branch)||[]} run={analysisRun} busy={active} evaluation={evaluation} tool={tool} cite={setCitation}/>
              {exp&&branch&&<ReviewPanel experiment={exp.id} branch={branch} cloudEnabled={exp.mode==="deepseek"} version={exp.artifacts.length} busy={active} startTask={setTaskId} proposal={id=>{setEid(id);navigation()}}/>}
              {exp&&branch&&<CodeHistory experiment={exp.id} branch={branch}/>}
              <div className="section-heading">
                <h3>当前分支全部图表</h3>
                <span className="muted">点击放大 · {charts.length} 张</span>
              </div>
              <div className="chart-grid">
                {charts.map((a) => (
                  <button
                    className="chart-card"
                    key={a.id}
                    onClick={() => setZoom(`/api/artifacts/${a.id}`)}
                  >
                    <img
                      loading="lazy"
                      src={`/api/artifacts/${a.id}`}
                      alt={chartTitle(a.kind)}
                    />
                    <span>
                      {chartTitle(a.kind)}
                      <ArrowUpRight size={14} />
                    </span>
                  </button>
                ))}
              </div>
              {!charts.length && (
                <p className="empty-small">
                  运行完成或请求画图后，这里会保留当前分支的图表。
                </p>
              )}
            </>
          )}
          {tab === "data" && (
            <ImportPanel
              card={card}
              sample={sample}
              onSampleOpened={()=>setSample(null)}
              notify={setError}
              onImported={(c) => {
                setDatasets((ds) => [...ds, c]);
                sessionStorage.setItem("battlab-dataset",c.dataset_id);
                setDataset(c.dataset_id);
                setTab("metrics");
                focusPane("chat");
                setMode("local");
                setEid("");
                setExp(null);
                localStorage.removeItem("battlab-experiment");
                setError("");
                navigation();
              }}
            />
          )}
          {tab === "knowledge" && (
            <KnowledgePanel openCitation={setCitation} notify={setError} />
          )}
        </div>
        <footer className="analysis-footer">
          <span className="status-dot" />
          可追溯预测 · 不可变数据快照 · 独立指标核验
        </footer>
      </aside>
      {citation && (
        <CitationDrawer citation={citation} close={() => setCitation(null)} />
      )}
      {zoom && (
        <div
          className="modal"
          role="dialog"
          aria-label="图表放大预览"
          onClick={() => {setZoom(null);focusPane("analysis")}}
        >
          <button aria-label="关闭图表">
            <X />
          </button>
          <img
            src={zoom}
            alt="实验图表放大预览"
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
}
