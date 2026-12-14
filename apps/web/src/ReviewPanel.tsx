import {useEffect,useState} from 'react';
import {api,post} from './api';
export default function ReviewPanel({experiment,branch,version,busy,cloudEnabled,startTask,proposal}:{experiment:string;branch:string;version:number;busy:boolean;cloudEnabled:boolean;startTask:(id:string)=>void;proposal:(id:string)=>void}){
 const [reviews,setReviews]=useState<any[]>([]),[error,setError]=useState(''),[working,setWorking]=useState(false);
 useEffect(()=>{api<any[]>(`/experiments/${experiment}/reviews?branch_id=${branch}`).then(setReviews).catch(e=>setError(String(e)))},[experiment,branch,version]);
 const review=reviews[0];
 async function run(){setWorking(true);setError('');try{const r=await post<any>(`/experiments/${experiment}/review`,{branch_id:branch});startTask(r.task_id)}catch(e){setError(String(e))}finally{setWorking(false)}}
 async function suggest(index:number){setWorking(true);try{const r=await post<any>(`/experiments/${experiment}/reviews/${review.review_id}/suggestions/${index}`,{});proposal(r.experiment_id)}catch(e){setError(String(e))}finally{setWorking(false)}}
 return <section className="expert-panel" data-testid="expert-panel"><div className="section-heading"><h3>开发期专家评审</h3><button disabled={!cloudEnabled||busy||working} onClick={run}>深度专家评审</button></div>
 <p className="muted">{cloudEnabled ? "仅用交叉验证证据 · 三轮 DeepSeek（有费用） · 不读取最终测试结果" : "本地模式可查看已有评审。发起付费评审需先切换到 DeepSeek 深度解读。"}</p>{error&&<p role="alert">{error}</p>}
 {review&&<><p>{review.summary}</p><small>A：已核验 CV 数值 · B：已审核出处 · C：风险解释与建议，仍需实验验证</small><span className="tag">{review.status==='completed'?'数值与参数核对完成':review.status==='failed'?'评审未完成':'需复核'}</span>
 {review.risks.map((r:any,i:number)=><div className="expert-risk" key={i}><strong>{({high:'高',medium:'中',low:'低'} as Record<string,string>)[r.level]}风险</strong><p>{r.description}</p><details><summary>证据定位</summary>{r.evidence_ids.join('；')}</details></div>)}
 <details><summary>三角色原文与分歧</summary>{review.roles.map((r:any)=><article key={r.role}><h4>{r.role}</h4><p>{r.verdict.summary}</p><ul>{r.verdict.risks.map((x:any,i:number)=><li key={i}>{x.description}</li>)}</ul><p>{r.verdict.disagreements.join('；')}</p></article>)}<p>{review.disagreements.join('；')||'未登记额外分歧'}</p></details>
 {review.next_experiments.map((s:any,i:number)=><article className="expert-suggestion" key={i}><strong>{s.title}</strong><p>{s.rationale}</p><details><summary>参数改动</summary><pre>{JSON.stringify(s.suggested_patch,null,2)}</pre></details><button disabled={busy||working||review.status!=='completed'} onClick={()=>suggest(i)}>据此生成方案</button></article>)}
 <small>建议创建关联原实验的待确认分支，确认前不训练；历史实验不改写。</small></>}
 </section>
}
