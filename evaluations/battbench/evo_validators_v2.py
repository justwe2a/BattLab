"""Frozen holdout requirements; same entity/target and protocol checks as v1."""
from evaluations.battbench.validators_v2 import validate as validate_core

def validate(case,system,folder,store,ctx,seeds,output,trace,info):
    verdict=validate_core(case,system,folder,store,ctx,seeds,output,trace,info)
    if case['id'].startswith('V') and case['models']:
        new=[r for r in store.snapshot(ctx.experiment_id)['runs'] if r['id'] not in seeds and r['status']=='completed']
        verdict['checks']['requested_target']=bool(new) and all(r['config']['target_kind']==case['target'] for r in new)
        for key,value in case.get('expected_protocol',{}).items():
            verdict['checks']['requested_'+key]=bool(new) and all(r['config'][key]==value for r in new)
        verdict['passed']=all(verdict['checks'].values())
    return verdict
