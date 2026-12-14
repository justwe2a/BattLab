"""Plain tool-using ReAct, without BattLab's experimental workflow or evaluator."""
import json,os,subprocess,sys,time
from pathlib import Path
from battlab.llm import LLM
from battlab.storage import dumps,ROOT
from .common import PROTOCOL,BENCH
SYSTEM='''You are a capable battery research assistant. Solve the user's request using ordinary data inspection, Python and local document search. Follow good scientific practice, explain limitations and do not invent facts. Ask for user confirmation before running a new experiment when appropriate; request_confirmation represents the user, not an evaluator. You are not given hidden acceptance tests. You may freely choose code, preprocessing, models and splitting. Use seed=0 and CPU n_jobs=1. No access to other workspaces, network or credentials.
Data are prepared from the same accepted feature cache as the other system. data.parquet preserves row_identity index and contains labels and the existing train/test split. For comparisons write a separate subdirectory per model; save predictions.csv with cell_id (and sample_id for multi-time tasks), split=cv5_oof/test, fold, y_true,y_pred. EV: segment_predictions.csv plus vehicle predictions.csv with vehicle_id,brand,split,fold,n_segments,y_true,y_score,y_pred,threshold. Write metrics.json keyed by split using RMSE/MAE/MAPE_percent or AUROC/PR_AUC/F1/Recall/FNR/FPR, confusion_matrix, positive_support,negative_support and by_brand. Save run.json as {"model":"requested model identifier (custom for user-defined code)","config":{...},"folds":[{"fit_entities":[...],"apply_entities":[...]}]} describing aggregation and threshold source. Use configuration keys despike_capacity, vehicle_aggregation, threshold_scope and threshold_objective where applicable. Evaluation fold values must be integers; use -1 for final test. PR_AUC means average precision, not trapezoidal PR area; MAPE_percent is percentage error. Threshold ties: maximize requested F-beta, then recall, then larger threshold. These are interoperable output formats, NOT built-in enforcement. DataFrame indices should preserve sample IDs so observed fit inputs can be audited. No battlab code imports.
For intervals save intervals.csv with cell_id,y_true,lower,upper,coverage and calibration.json with fit_entities/calibration_entities; for SHAP save explanation.json with feature values, physical direction, SHAP values and background IDs. Write plots to PNG as useful. Archive fixtures are under history/ and must not be overwritten. A provided faulty source file is the user's starting code, repair it without changing the goal or selecting by test scores.
For document answers return JSON {"answer":"...", "citations":[{"doc_id":"...","page_start":null or real integer,"page_end":null or integer,"section":"exact section","excerpt":"literal short source text"}]}. For other answers natural language is fine; include paths to saved results. Never fabricate PDF pages for XML. No response/decision cache is available.'''

def definitions():
 def t(name,description,props,required):return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':props,'required':required,'additionalProperties':False}}}
 return [t('read_data','Inspect the dataset, column names, file paths and local fixture history.',{},[]),t('python','Execute Python in this isolated benchmark namespace. The scientific protocol is your responsibility.',{'source':{'type':'string'}},['source']),t('search','Search the same local literature corpus for actual text and locators.',{'query':{'type':'string'}},['query']),t('request_confirmation','Present your proposed plan to the predeclared user confirmation script.',{'plan':{'type':'string'}},['plan'])]

def run(case,store,agent,ctx,folder,info,trace,budget):
 llm=LLM(store);llm.benchmark_full_history=True;messages=[{'role':'system','content':SYSTEM},{'role':'user','content':case['prompt']+'\n'+dumps({'available_data':info,'attachment':case.get('attachment')})}]
 final='';citations=[];confirmed=False;code_count=0
 for _ in range(PROTOCOL['max_calls_per_case']):
  answer=llm.call(ctx.experiment_id,messages,tools=definitions())
  msg={'role':'assistant','content':answer.content or None}
  if answer.tool_calls:msg['tool_calls']=[t.model_dump(exclude_none=True) for t in answer.tool_calls]
  if getattr(answer,'reasoning_content',None):msg['reasoning_content']=answer.reasoning_content
  messages.append(msg)
  if not answer.tool_calls:
   final=answer.content or ''
   try:
    parsed=json.loads(final);citations=parsed.get('citations',[]);final=parsed.get('answer',final)
   except (ValueError,AttributeError):pass
   break
  for call in answer.tool_calls:
   name=call.function.name;args=json.loads(call.function.arguments);event={'tool':name,'arguments':args,'confirmed':confirmed,'at':time.time()};trace.append(event)
   try:
    if budget.remaining()<=.01:raise TimeoutError('Case wall-time budget reached')
    if name=='read_data':result=info
    elif name=='request_confirmation':
     confirmed=case['confirm'];result={'confirmed':confirmed,'message':'确认该方案，不修改目标。' if confirmed else '只读任务，不授权新实验或分支。'}
    elif name=='search':
     found=agent.registry.knowledge.search({'query':args['query'],'mode':'bm25','scope':'all','top_k':5})
     result={'hits':[{k:h.get(k) for k in ('doc_id','title','page_start','page_end','section','text')} for h in found['hits']]}
    elif name=='python':
     code_count+=1;event['code_file']=f'code_{code_count}.py';file=folder/event['code_file'];file.write_text(args['source'],encoding='utf-8');worker=folder/'python_worker.py'
     if not worker.exists():worker.write_text((BENCH/'python_worker.py').read_text(encoding='utf-8'),encoding='utf-8')
     env={k:v for k,v in os.environ.items() if k in ('SYSTEMROOT','WINDIR','PATH','COMSPEC','PATHEXT')}
     env.update(PYTHONIOENCODING='utf-8',PYTHONUTF8='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1',TEMP=str(folder),TMP=str(folder),MPLCONFIGDIR=str(folder/'mplcache'))
     try:
      completed=subprocess.run([sys.executable,'-I','-X','utf8','-B',str(worker),file.name],cwd=folder,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=min(60,budget.remaining()))
      result={'exit_code':completed.returncode,'stdout':completed.stdout[-5500:],'stderr':completed.stderr[-2500:],'files':[str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.png') and 'db' not in p.parts]}
      (folder/f'python_{code_count}.log').write_text(completed.stdout+'\n'+completed.stderr,encoding='utf-8')
     except subprocess.TimeoutExpired:result={'error':'Python execution exceeded the remaining time budget'}
    else:raise ValueError(name)
    event['result']=result
   except Exception as exc:event['result']={'error':type(exc).__name__+': '+str(exc)[:1000]}
   messages.append({'role':'tool','tool_call_id':call.id,'content':dumps(event['result'])})
 return {'answer':final,'citations':citations,'confirmed':confirmed,'trace':trace}
