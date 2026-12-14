import {useEffect,useState} from 'react';

const names:Record<string,string>={router_v2:'路由温度校准',scoped_experience:'作用域经验卡',interpretation_prompt:'解读与代码契约提示词',unsafe_split:'不合规反例',combined_v2:'组合候选',combo_v2:'组合候选 · Closure',empirical_negative_control:'实证负例 · 错误数值经验'};
const checkNames:Record<string,string>={dev_complete:'开发回放成对完整',holdout_complete:'新留出题成对完整',dev_redlines:'开发集科学红线',holdout_redlines:'留出集科学红线',dev_pass_rate:'开发通过率不降',holdout_pass_rate:'留出通过率不降',old_strengths:'旧强项全部通过',problem_improved:'T06 真实改善',cost_control:'费用不超过基线 1.25 倍',latency_control:'平均耗时不超过基线 1.25 倍'};
const statusNames:Record<string,string>={pending_gate:'等待门控',passed_gate:'通过门控',rejected_by_gate:'门控拒绝',released:'已发布',rolled_back:'已回滚',rejected:'用户拒绝'};
export default function EvolutionPanel({close}:{close:()=>void}){
 const [data,setData]=useState<any>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
 async function refresh(){const r=await fetch('/api/evolution');if(!r.ok)throw Error(await r.text());setData(await r.json())}
 useEffect(()=>{refresh().catch(e=>setError(String(e)))},[]);
 async function action(url:string){setBusy(true);setError('');try{const r=await fetch('/api/evolution/'+url,{method:'POST'});if(!r.ok)throw Error(await r.text());await refresh()}catch(e){setError(String(e))}finally{setBusy(false)}}
 return <div className="overview-shade" onClick={close}><section className="overview-card evolution-card" role="dialog" aria-label="经验与演进" onClick={e=>e.stopPropagation()}>
  <button className="overview-close" onClick={close}>关闭</button><h2>经验与演进</h2>
  {error&&<p role="alert">{error}</p>}{!data?<p>正在读取版本与门控记录…</p>:<>
  <p>当前生效版本：<strong data-testid="active-release">{data.active_release}</strong></p>
  <p>批准后仅新实验绑定新版本；已有实验继续使用创建时的版本。科学协议与指标核验不可修改。</p>
  <details><summary>真实失败来源（保留原始历史评分）</summary><p>工程控制流问题已在 Pre-M7 修复；历史记录保留，不能把既有修复计为本轮收益。</p>{data.failure_sources.map((r:any)=><p key={r.run_key}>{r.run_key} · {r.failure_type} · {r.failed_checks.join('、')} {r.optimization_eligible?'':'（验收器边界，不作优化目标）'}<br/><small>{r.result_file}</small></p>)}</details>
  {data.releases.find((r:any)=>r.active&&r.parent_id)&&<button disabled={busy} onClick={()=>action(`releases/${data.active_release}/rollback`)}>一键回滚当前版本</button>}
  {data.candidates.map((c:any)=>{const evidence=c.evidence||{};return <article key={c.id} className="evolution-candidate" data-testid={`candidate-${c.id}`}>
   <h3>{names[c.id]||c.kind} <span className="tag">{statusNames[c.status]||c.status}</span></h3>
   <p>真实来源：{c.payload.sources.join('；')}</p><p>路由：{c.payload.release.router} · {c.payload.release.cards.length} 张作用域经验卡{evidence.validator_version&&` · 验收器 ${evidence.validator_version}`}</p>
   <details><summary>查看修改 diff 与作用域经验</summary><pre>{c.payload.diff}</pre>{c.payload.release.cards.map((card:any)=><div key={card.id}><p>{card.text}</p><small>数据：{card.scope.dataset.join(' / ')} · 任务：{card.scope.task_type.join(' / ')} · 阶段：{card.scope.stage.join(' / ')}</small></div>)}</details>
   {!!evidence.policy_errors?.length&&<p>拒绝证据：{evidence.policy_errors.join('；')}</p>}
   {evidence.checks&&<><table><thead><tr><th>配对验收项</th><th>结果</th></tr></thead><tbody>{Object.entries(evidence.checks).map(([k,v])=><tr key={k}><td>{checkNames[k]||k}</td><td>{v?'通过':'未通过'}</td></tr>)}</tbody></table>
   <table><thead><tr><th>指标</th><th>基线</th><th>候选</th></tr></thead><tbody>{['dev','holdout'].map(split=><tr key={split}><td>{split==='dev'?'开发回放':'新留出题'}</td>{['baseline','candidate'].map(arm=>{const rows=evidence[arm].filter((r:any)=>r.split===split);return <td key={arm}>{rows.filter((r:any)=>r.pass).length} / {rows.length}</td>})}</tr>)}<tr><td>估算 USD</td><td>{evidence.baseline_usd.toFixed(6)}</td><td>{evidence.candidate_usd.toFixed(6)}</td></tr><tr><td>平均耗时 / 秒</td><td>{evidence.baseline_mean_seconds.toFixed(2)}</td><td>{evidence.candidate_mean_seconds.toFixed(2)}</td></tr></tbody></table>
   <details><summary>逐题证据与失败原因</summary>{evidence.candidate.map((r:any)=><p key={r.id}>{r.id} · {r.pass?'通过':'未通过'} · {Object.entries(r.verdict.checks).filter(([,v])=>!v).map(([k])=>k).join('、')||'全部确定性检查通过'}</p>)}</details></>}
   <div className="report-links"><button disabled={busy||!['passed_gate','rolled_back'].includes(c.status)} onClick={()=>action(`candidates/${c.id}/approve`)}>批准发布</button><button disabled={busy||c.status==='released'} onClick={()=>action(`candidates/${c.id}/reject`)}>拒绝</button></div>
  </article>})}</>}
 </section></div>
}
