"""Replay published evaluator errata on every saved run; retain raw v1 results."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from battlab.storage import Store,dumps
from battlab.tools import Context
from evaluations.battbench.common import OUT,PROTOCOL,cases
from evaluations.battbench.validators_v1_errata import validate

def replay():
    case_map={r['id']:r for r in cases()};rows=[];failures=[]
    note_path=OUT/'scoring_notes.json';notes={r['run_key']:r for r in json.loads(note_path.read_text(encoding='utf-8'))} if note_path.exists() else {}
    for path in sorted((OUT/'runs').glob('*/result.json')):
        r=json.loads(path.read_text(encoding='utf-8'));folder=path.parent;store=Store(folder/'db');snap=store.snapshot(r['experiment_id']);ctx=Context(r['experiment_id'],snap['active_branch_id'])
        try:v=validate(case_map[r['case_id']],r['system'],folder,store,ctx,r['seed_run_ids'],r['output'],json.loads((folder/'events.json').read_text(encoding='utf-8')),json.loads((folder/'dataset.json').read_text(encoding='utf-8')))
        except Exception as exc:v={'passed':False,'checks':{'validator_completed':False},'error':str(exc),'numeric_matched':0,'numeric_total':0}
        if r['error'] or r['elapsed_seconds']>241:v['passed']=False;v['checks']['execution_budget']=False
        rows.append({'run_key':r['run_key'],'case_id':r['case_id'],'system':r['system'],'repetition':r['repetition'],'dimension':r['dimension'],'raw_passed':r['verdict']['passed'],'errata_verdict':v})
        if r['system']=='battlab' and (not r['verdict']['passed'] or not v['passed']):
            note=notes.get(r['run_key']);failed=[k for k,x in v['checks'].items() if not x]
            failures.append({'run_key':r['run_key'],'case_id':r['case_id'],'repetition':r['repetition'],'prompt':case_map[r['case_id']]['prompt'],'original_v1_passed':r['verdict']['passed'],'errata_passed':v['passed'],'optimization_eligible':not v['passed'] and not (note and note['kind']=='conservative_text_validator' and failed==['reported_numbers']),'failed_checks':failed,'failure_type':r['error']['type'] if r['error'] else 'confirmation_bypass' if 'confirmation' in failed and v['checks'].get('created_predictions',bool(v.get('detail',{}).get('predictions'))) else 'plan_or_artifact_incomplete' if 'created_predictions' in failed else 'evidence_or_response','execution_error':r['error'],'scoring_note':note,'evidence':v.get('detail'), 'result_file':str(path.relative_to(ROOT)),'events_file':str((folder/'events.json').relative_to(ROOT)),'llm_trace_file':str((folder/'llm_trace.jsonl').relative_to(ROOT))})
    systems={}
    for system in ('battlab','react'):
        selected=[r for r in rows if r['system']==system];first=[r for r in selected if r['repetition']==1];core={cid:[r['errata_verdict']['passed'] for r in sorted(selected,key=lambda r:r['repetition']) if r['case_id']==cid] for cid in PROTOCOL['core']};complete={k:v for k,v in core.items() if len(v)==3}
        total=sum(r['errata_verdict'].get('numeric_total',0) for r in first);matched=sum(r['errata_verdict'].get('numeric_matched',0) for r in first)
        systems[system]={'runs':len(first),'passed':sum(r['errata_verdict']['passed'] for r in first),'pass_at_1':sum(r['errata_verdict']['passed'] for r in first)/len(first) if first else None,'numeric_matched':matched,'numeric_total':total,'numeric_traceability':matched/total if total else None,'dimensions':{d:{'runs':sum(r['dimension']==d for r in first),'passed':sum(r['dimension']==d and r['errata_verdict']['passed'] for r in first)} for d in sorted({c['dimension'] for c in cases()})},'core':core,'pass_all_3':sum(all(v) for v in complete.values())/len(complete) if complete else None,'core_dimensions':{d:{'cases':sum(case_map[k]['dimension']==d for k in complete),'passed_all_3':sum(all(v) and case_map[k]['dimension']==d for k,v in complete.items())} for d in sorted({case_map[k]['dimension'] for k in core})}}
    result={'basis':'Same saved executions; transparent deterministic evaluator corrections only; original v1 scores retained. See ERRATA.md.','systems':systems,'results':rows}
    (OUT/'summary_errata.json').write_text(dumps(result),encoding='utf-8');(OUT/'failure_cases.json').write_text(dumps({'source':'Real frozen BattBench runs, raw and errata scores retained; evaluator-only false negatives are not optimization targets.','cases':failures}),encoding='utf-8')
    print(dumps(systems));return result
if __name__=='__main__':replay()
