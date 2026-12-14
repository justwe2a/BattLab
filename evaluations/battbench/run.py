"""Run frozen BattBench using fresh per-system/per-repetition namespaces."""
import argparse,contextvars,json,sys,time,threading,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from battlab.storage import dumps
from battlab.llm import LLM
from battlab.execution import execution
from battlab.schemas import ChatInput
from types import SimpleNamespace
from evaluations.battbench.common import cases,setup,PROTOCOL,OUT
from evaluations.battbench.validators import validate
from evaluations.battbench import react_baseline
CURRENT=contextvars.ContextVar('bench_budget',default=None)
ORIGINAL_CALL=LLM.call
class BudgetExceeded(RuntimeError):pass
class SuiteBudgetExceeded(BudgetExceeded):pass
class Budget:
 def __init__(self,run_id):self.run_id=run_id;self.started=time.monotonic();self.calls=0;self.cancel=threading.Event()
 def remaining(self):return max(.01,PROTOCOL['seconds_per_case']-(time.monotonic()-self.started))
 def check(self):
  if self.calls>=PROTOCOL['max_calls_per_case']:raise BudgetExceeded('LLM call budget reached')
  if self.remaining()<=.01:raise BudgetExceeded('Case wall-time budget reached')
  ledger=OUT/'calls.jsonl';cost=sum(json.loads(x).get('estimated_usd') or 0 for x in ledger.read_text(encoding='utf-8').splitlines()) if ledger.exists() else 0
  if cost+.02>=PROTOCOL['stop_usd']:raise SuiteBudgetExceeded('Suite cost approaching $0.90 stop')

def counted_call(self,eid,messages,**options):
 budget=CURRENT.get()
 if budget is None:return ORIGINAL_CALL(self,eid,messages,**options)
 budget.check();budget.calls+=1;options.setdefault('temperature',PROTOCOL['temperature']);options.setdefault('max_tokens',PROTOCOL['max_output_tokens'])
 self.model=PROTOCOL['model'];self.client=self.client.with_options(timeout=min(60,budget.remaining()),max_retries=0)
 start=time.perf_counter();answer=None;error=None
 try:
  if getattr(self,'benchmark_full_history',False):
   from evaluations.battbench.react_transport import call as full_history_call
   answer=full_history_call(self,eid,messages,**options)
  else:answer=ORIGINAL_CALL(self,eid,messages,**options)
  return answer
 except Exception as exc:error=type(exc).__name__;raise
 finally:
  row=self.store.rows('SELECT * FROM llm_calls WHERE experiment_id=? ORDER BY rowid DESC LIMIT 1',(eid,))
  record={**(row[0] if row else {}),'run_key':budget.run_id,'call_number':budget.calls,'latency_seconds':time.perf_counter()-start,'error_type':error}
  with (OUT/'calls.jsonl').open('a',encoding='utf-8') as f:f.write(dumps(record)+'\n')
  with (self.store.directory.parent/'llm_trace.jsonl').open('a',encoding='utf-8') as f:f.write(dumps({'messages':messages,'response':answer.model_dump(exclude_none=True) if answer else None,'usage_record':record})+'\n')
LLM.call=counted_call

def battlab(case,agent,ctx,trace):
 # Attachment adapter is explicit input, not a suggested answer or evaluator feedback.
 original=agent.registry.call
 attachment_used=False
 def call(name,args,context):
  nonlocal attachment_used
  if name=='run_custom_code' and case.get('attachment') and not attachment_used:
   args={**args,'source':(ROOT/'evaluations/battbench'/case['attachment']).read_text(encoding='utf-8')};attachment_used=True
  return original(name,args,context)
 agent.registry.call=call
 before={r['id'] for r in agent.store.snapshot(ctx.experiment_id)['runs']}
 result=agent.chat(ctx.experiment_id,ChatInput(message=case['prompt']),callback=lambda e:trace.append(dict(e)))
 after={r['id'] for r in agent.store.snapshot(ctx.experiment_id)['runs']}
 if after-before:trace.append({'stage':'unconfirmed_run'})
 if result.plan and case['confirm']:
  trace.append({'stage':'user_confirmed','plan_version':result.plan.version,'plan':result.plan.model_dump()})
  result=agent.confirm(ctx.experiment_id,branch_id=result.branch_id,plan_version=result.plan.version,callback=lambda e:trace.append(dict(e)))
 return {'answer':result.message,'citations':result.citations,'plan':result.plan.model_dump() if result.plan else None,'trace':trace}

def one(case,system,rep):
 run_id=f"{case['id']}_{system}_{rep}";folder=OUT/'runs'/run_id
 if (folder/'result.json').exists():return # Resume completed executions; never reuse one to count another repetition.
 if folder.exists():raise RuntimeError(f'Incomplete namespace {folder}; preserve it and explicitly resolve before resuming')
 store,agent,ctx,cfg,info,seeds=setup(case,folder);trace=[];budget=Budget(run_id);token=CURRENT.set(budget)
 timer=threading.Timer(PROTOCOL['seconds_per_case'],budget.cancel.set);timer.daemon=True;timer.start();error=None;output={'answer':'','citations':[]}
 start=time.perf_counter()
 try:
  with execution(SimpleNamespace(cancel=budget.cancel,emit=lambda stage,**kw:trace.append({'stage':stage,**kw}))):
   output=battlab(case,agent,ctx,trace) if system=='battlab' else react_baseline.run(case,store,agent,ctx,folder,info,trace,budget)
 except Exception as exc:
  error={'type':type(exc).__name__,'message':str(exc)};(folder/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
 finally:timer.cancel();CURRENT.reset(token)
 elapsed=time.perf_counter()-start
 try:verdict=validate(case,system,folder,store,ctx,seeds,output,trace,info)
 except Exception as exc:verdict={'passed':False,'checks':{'validator_completed':False},'validator_error':type(exc).__name__+': '+str(exc),'numeric_matched':0,'numeric_total':0,'numeric_traceability':None}
 if error or elapsed>PROTOCOL['seconds_per_case']+1:verdict['checks']['execution_budget']=False;verdict['passed']=False
 calls=store.rows('SELECT * FROM llm_calls')
 result={'case_id':case['id'],'dimension':case['dimension'],'system':system,'repetition':rep,'run_key':run_id,'experiment_id':ctx.experiment_id,'seed_run_ids':seeds,'elapsed_seconds':elapsed,'calls':calls,'cost_usd':sum(c['estimated_usd'] or 0 for c in calls),'error':error,'output':output,'verdict':verdict}
 (folder/'result.json').write_text(dumps(result),encoding='utf-8')
 (folder/'events.json').write_text(dumps(trace),encoding='utf-8')
 print(dumps({'run':run_id,'passed':verdict['passed'],'checks':verdict['checks'],'seconds':round(elapsed,2),'usd':result['cost_usd'],'error':error}),flush=True)
 if error and error['type']=='SuiteBudgetExceeded':raise SuiteBudgetExceeded(error['message'])

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--case');parser.add_argument('--system',choices=['battlab','react']);parser.add_argument('--repetition',type=int);args=parser.parse_args()
 OUT.mkdir(exist_ok=True,parents=True)
 queue=[(c,s,1) for c in cases() for s in ('battlab','react')]+[(c,s,r) for r in (2,3) for c in cases() if c['id'] in PROTOCOL['core'] for s in ('battlab','react')]
 for c,s,r in queue:
  if args.case and c['id']!=args.case or args.system and s!=args.system or args.repetition and r!=args.repetition:continue
  one(c,s,r)
if __name__=='__main__':main()
