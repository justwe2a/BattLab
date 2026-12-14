"""Plain ReAct API transport: full trajectory, same usage rates and accounting."""
import os
from battlab.storage import uid,now

def call(llm,eid,messages,**options):
    # Deliberately do not invoke BattLab's two-group context compactor.
    rates={k:float(os.getenv(env,default)) for k,env,default in [('input','DEEPSEEK_INPUT_USD_PER_MILLION','.30'),('cached_input','DEEPSEEK_CACHED_INPUT_USD_PER_MILLION','.006'),('output','DEEPSEEK_OUTPUT_USD_PER_MILLION','1.20')]}
    try:r=llm.client.chat.completions.create(model=llm.model,messages=messages,**options)
    except Exception as exc:
        llm.store.execute('INSERT INTO llm_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(uid('llm'),eid,llm.model,None,None,None,None,None,'Same Flash peak reference rates; full-history ReAct','failed',type(exc).__name__,now()));raise
    u=r.usage;incoming=u.prompt_tokens if u else None;outgoing=u.completion_tokens if u else None
    cached=getattr(u,'prompt_cache_hit_tokens',None) if u else None
    if cached is None and u:cached=getattr(getattr(u,'prompt_tokens_details',None),'cached_tokens',0) or 0
    cost=((incoming-cached)*rates['input']+cached*rates['cached_input']+outgoing*rates['output'])/1e6 if u else None
    basis=f'USD per million {rates}; returned_model={r.model}; reference Flash peak rates, estimate not invoice; full-history ReAct'
    llm.store.execute('INSERT INTO llm_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(uid('llm'),eid,llm.model,r.model,incoming,outgoing,cached,cost,basis,'completed',None,now()))
    return r.choices[0].message
