import {useEffect,useState} from 'react';
import {post} from './api';
import {modelLabel} from './ChatContent';

const labels:Record<string,string>={expert_review:'深度专家评审',queued:'等待后台执行',loading_features:'读取特征',model_started:'开始拟合模型',cv_fold:'交叉验证',test_fit:'拟合训练集并预测留出集',custom_code_attempt:'生成或修复自定义代码',sandbox_started:'隔离代码运行中',evaluating_metrics:'独立重算指标',plotting:'生成图表',tool_started:'执行实验工具',cancelling:'正在停止运行',completed:'实验完成',failed:'运行失败',cancelled:'已停止运行'};
export default function TaskProgress({id,done}:{id:string;done:()=>void}){
  const [events,setEvents]=useState<any[]>([]),[seconds,setSeconds]=useState(0),[stopping,setStopping]=useState(false),[error,setError]=useState('');
  useEffect(()=>{
    setEvents([]);setStopping(false);
    const source=new EventSource(`/api/tasks/${id}/events`);
    const receive=(event:MessageEvent)=>{
      const data=JSON.parse(event.data);
      setEvents(old=>old.some(e=>e.seq===data.seq)?old:[...old,data]);
      if(['completed','cancelled','failed','interrupted'].includes(data.stage)){source.close();done();}
    };
    source.addEventListener('progress',receive as EventListener);
    return ()=>source.close();
  },[id]);
  useEffect(()=>{if(!events.length)return;const tick=()=>setSeconds(Math.max(0,Math.floor((Date.now()-Date.parse(events[0].at))/1000)));tick();const t=setInterval(tick,1000);return()=>clearInterval(t)},[events[0]?.at]);
  const last=events.at(-1);
  const model=last?.model || (['cv_fold','test_fit','evaluating_metrics'].includes(last?.stage)
    && [...events].reverse().find(event=>event.model)?.model);
  const step=last?.stage==='sandbox_started'?[...events].reverse().find(e=>['cv_fold','test_fit'].includes(e.stage)):last;
  return <section className="task-progress" aria-label="后台任务进度"><div><strong>{model && (modelLabel[model]||model)+' · '}{labels[last?.stage]||'连接进度流…'}{last?.role&&' · '+last.role}</strong>{step?.current!=null&&step?.total&&<span> · 第 {step.current}/{step.total} {step.stage==='cv_fold'?'折':'次'}</span>}<span> · 已耗时 {seconds} 秒</span></div>
    <button disabled={stopping} onClick={async()=>{setStopping(true);try{await post(`/tasks/${id}/cancel`,{})}catch(e){setError(String(e));setStopping(false)}}}>{stopping?'正在停止…':'停止运行'}</button>
    <small>后台执行期间可继续查术语、文献和历史结果。</small>{error&&<p>{error}</p>}
    <details><summary>真实步骤记录</summary>{events.map(e=><div key={e.seq}>{e.seq}. {labels[e.stage]||e.stage} {e.model||e.tool||''} {e.current!=null&&e.total?`${e.current}/${e.total}`:''}</div>)}</details></section>
}
