"""Recompute benchmark verdicts from immutable traces and prediction files."""
import argparse,json,sys,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from battlab.storage import Store,dumps
from battlab.tools import Context
from evaluations.battbench.common import cases,OUT,PROTOCOL
from evaluations.battbench.validators import validate

def summarize(recheck=True):
    case_map={c['id']:c for c in cases()};rows=[];failures=[]
    note_file=OUT/'scoring_notes.json';notes={n['run_key']:n for n in json.loads(note_file.read_text(encoding='utf-8'))} if note_file.exists() else {}
    for path in sorted((OUT/'runs').glob('*/result.json')):
        row=json.loads(path.read_text(encoding='utf-8'));folder=path.parent
        if recheck:
            store=Store(folder/'db');snapshot=store.snapshot(row['experiment_id']);ctx=Context(row['experiment_id'],snapshot['active_branch_id'])
            try:
                check=validate(case_map[row['case_id']],row['system'],folder,store,ctx,row['seed_run_ids'],row['output'],json.loads((folder/'events.json').read_text(encoding='utf-8')),json.loads((folder/'dataset.json').read_text(encoding='utf-8')))
                if row['error'] or row['elapsed_seconds']>PROTOCOL['seconds_per_case']+1:check['checks']['execution_budget']=False;check['passed']=False
                row['recomputed_verdict']=check
            except Exception as exc:row['recomputed_verdict']={'passed':False,'checks':{'validator_completed':False},'validator_error':str(exc),'numeric_matched':0,'numeric_total':0}
        verdict=row.get('recomputed_verdict',row['verdict']);row['scored_verdict']=verdict;rows.append(row)
        if row['system']=='battlab' and not verdict['passed']:
            failed={k for k,v in verdict['checks'].items() if not v}
            answer=row['output'].get('answer','')
            kind='execution_error' if row['error'] else 'confirmation_bypass' if 'confirmation' in failed and verdict['checks'].get('created_predictions') else 'plan_not_persisted' if 'created_predictions' in failed and ('确认' in answer or '方案' in answer) and not row['output'].get('plan') else 'citation_evidence' if any(k.startswith('citation') for k in failed) else 'artifact_or_protocol_incomplete'
            failures.append({'scoring_note':notes.get(row['run_key']),'failure_type':kind,'case_id':row['case_id'],'repetition':row['repetition'],'prompt':case_map[row['case_id']]['prompt'],'failed_checks':[k for k,v in verdict['checks'].items() if not v],'execution_error':row['error'],'validator_error':verdict.get('validator_error'),'evidence':verdict.get('detail'), 'result_file':str(path.relative_to(ROOT)),'events_file':str((folder/'events.json').relative_to(ROOT)),'llm_trace_file':str((folder/'llm_trace.jsonl').relative_to(ROOT)),'answer':row['output'].get('answer','')})
    def metrics(group):
        matched=sum(r['scored_verdict'].get('numeric_matched',0) for r in group);total=sum(r['scored_verdict'].get('numeric_total',0) for r in group)
        return {'runs':len(group),'passed':sum(r['scored_verdict']['passed'] for r in group),'pass_rate':sum(r['scored_verdict']['passed'] for r in group)/len(group) if group else None,'numeric_matched':matched,'numeric_total':total,'numeric_traceability':matched/total if total else None,'mean_seconds':statistics.mean(r['elapsed_seconds'] for r in group) if group else None,'input_tokens':sum(c.get('input_tokens') or 0 for r in group for c in r['calls']),'output_tokens':sum(c.get('output_tokens') or 0 for r in group for c in r['calls']),'usd':sum(r['cost_usd'] for r in group),'calls':sum(len(r['calls']) for r in group)}
    systems={}
    for system in ('battlab','react'):
        selected=[r for r in rows if r['system']==system];first=[r for r in selected if r['repetition']==1]
        core={cid:[r['scored_verdict']['passed'] for r in sorted(selected,key=lambda r:r['repetition']) if r['case_id']==cid] for cid in PROTOCOL['core']}
        complete={k:v for k,v in core.items() if len(v)==3}
        systems[system]={'pass_at_1':metrics(first),'dimensions':{d:metrics([r for r in first if r['dimension']==d]) for d in sorted({c['dimension'] for c in cases()})},'core':core,'core_dimensions':{d:{'cases':sum(case_map[k]['dimension']==d for k in complete),'passed_all_3':sum(all(v) and case_map[k]['dimension']==d for k,v in complete.items())} for d in sorted({case_map[k]['dimension'] for k in core})},'pass_all_3':sum(all(v) for v in complete.values())/len(complete) if complete else None,'core_complete':len(complete),'all_executions':metrics(selected)}
    ledger=[json.loads(x) for x in (OUT/'calls.jsonl').read_text(encoding='utf-8').splitlines()] if (OUT/'calls.jsonl').exists() else []
    summary={'protocol':PROTOCOL,'completed_runs':len(rows),'expected_runs':84,'systems':systems,'ledger':{'calls':len(ledger),'input_tokens':sum(c.get('input_tokens') or 0 for c in ledger),'output_tokens':sum(c.get('output_tokens') or 0 for c in ledger),'cached_input_tokens':sum(c.get('cached_tokens') or 0 for c in ledger),'estimated_usd':sum(c.get('estimated_usd') or 0 for c in ledger),'requested_models':sorted({c.get('model','') for c in ledger}),'returned_models':sorted({c.get('returned_model') or '' for c in ledger}),'pricing_basis':sorted({c.get('pricing_basis','') for c in ledger})},'results':[{'run_key':r['run_key'],'case_id':r['case_id'],'system':r['system'],'repetition':r['repetition'],'seconds':r['elapsed_seconds'],'usd':r['cost_usd'],'verdict':r['scored_verdict']} for r in rows]}
    (OUT/'summary.json').write_text(dumps(summary),encoding='utf-8');(OUT/'failure_cases.json').write_text(dumps({'source':'Frozen BattBench v1; real executions; no synthesized failures','cases':failures}),encoding='utf-8')
    print(dumps({'completed':len(rows),'cost_usd':summary['ledger']['estimated_usd'],'systems':systems}))
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--no-recheck',action='store_true');a=p.parse_args();summarize(not a.no_recheck)
