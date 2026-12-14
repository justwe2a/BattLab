import {useEffect,useState} from 'react';
import {api} from './api';
export default function CodeHistory({experiment,branch}:{experiment:string;branch:string}){
 const [nodes,setNodes]=useState<any[]>([]);
 useEffect(()=>{let alive=true;const update=()=>api<any[]>(`/experiments/${experiment}/code_nodes?branch_id=${branch}`).then(x=>{if(alive)setNodes(x)}).catch(()=>{});update();const t=setInterval(update,3000);return()=>{alive=false;clearInterval(t)}},[experiment,branch]);
 if(!nodes.length)return null;
 return <details className="code-history"><summary>代码与调试记录 · {nodes.length} 次尝试</summary><p>代码在 Windows AppContainer 内执行；指标由外部可信评估器重算。</p>{nodes.map((n,i)=><details key={n.id}><summary>第 {i+1} 次 · {n.status==='completed'?'成功':n.status==='running'?'执行中':n.status} {n.parent_id?'· 修复分支':''}</summary><details open><summary>custom_module.py</summary><pre>{n.source}</pre></details><details><summary>修改 diff</summary><pre>{n.diff||'首次起草'}</pre></details><details><summary>运行日志</summary><pre>{n.log||'等待进程输出…'}</pre></details></details>)}</details>
}
