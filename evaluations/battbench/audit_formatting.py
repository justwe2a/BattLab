"""Sensitivity audit only: decode fenced JSON without changing frozen scores or traces."""
import json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from battlab.storage import Store,dumps
from battlab.tools import Context
from evaluations.battbench.common import OUT,cases
from evaluations.battbench.validators import validate

def audit():
    case_map={c['id']:c for c in cases()};rows=[]
    for path in (OUT/'runs').glob('*/result.json'):
        r=json.loads(path.read_text(encoding='utf-8'));output=r['output'];match=re.fullmatch(r'\s*```(?:json)?\s*([\s\S]*?)\s*```\s*',output.get('answer',''))
        if not match:continue
        try:parsed=json.loads(match[1])
        except ValueError:continue
        if not isinstance(parsed,dict) or not isinstance(parsed.get('citations'),list):continue
        normalized={**output,'answer':parsed.get('answer',''),'citations':parsed['citations']};folder=path.parent;store=Store(folder/'db');snap=store.snapshot(r['experiment_id']);ctx=Context(r['experiment_id'],snap['active_branch_id'])
        verdict=validate(case_map[r['case_id']],r['system'],folder,store,ctx,r['seed_run_ids'],normalized,json.loads((folder/'events.json').read_text(encoding='utf-8')),json.loads((folder/'dataset.json').read_text(encoding='utf-8')))
        if r['error'] or r['elapsed_seconds']>241:verdict['passed']=False;verdict['checks']['execution_budget']=False
        rows.append({'run_key':r['run_key'],'case_id':r['case_id'],'system':r['system'],'repetition':r['repetition'],'frozen_passed':r['verdict']['passed'],'normalized_passed':verdict['passed'],'normalized_checks':verdict['checks'],'citations':verdict['detail']['citations']})
    (OUT/'formatting_sensitivity.json').write_text(dumps({'scope':'Remove outer Markdown JSON fence only. Same frozen validator; no new LLM calls; original scores/files unchanged.','runs':rows}),encoding='utf-8')
    print(dumps(rows));return rows
if __name__=='__main__':audit()
