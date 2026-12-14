"""Frozen before paired execution; reuse immutable scientific metric validators."""
from evaluations.battbench.validators_v1_errata import validate as historical_validate

def validate(case,system,folder,store,ctx,seeds,output,trace,info):
    verdict=historical_validate(case,system,folder,store,ctx,seeds,output,trace,info)
    if case['id'].startswith('H') and case['models']:
        new=[r for r in store.snapshot(ctx.experiment_id)['runs'] if r['id'] not in seeds and r['status']=='completed']
        verdict['checks']['requested_target']=bool(new) and all(r['config']['target_kind']==case['target'] for r in new)
        if case['id']=='H04':verdict['checks']['f2_shared']=all(r['config']['threshold_objective']=='f2' and r['config']['threshold_scope']=='shared' for r in new)
        verdict['passed']=all(verdict['checks'].values())
    return verdict
