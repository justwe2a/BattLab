"""DeepSeek transport and usage accounting; credentials never enter persistence."""
import os
from dotenv import load_dotenv
from openai import OpenAI
from .storage import ROOT,uid,now

load_dotenv(ROOT/'.env',override=False)

def available():
    return bool(os.getenv('DEEPSEEK_API_KEY'))

def require_cloud_mode(store, eid):
    if store.get('experiments',eid)['mode'] != 'deepseek':
        raise ValueError('当前是本地零费用模式。使用云端生成代码或专家评审前，请主动切换到 DeepSeek 深度解读。')

class LLM:
    def __init__(self,store):
        self.store=store
        self.model=os.getenv('DEEPSEEK_MODEL','deepseek-chat')
        self.client=OpenAI(api_key=os.environ['DEEPSEEK_API_KEY'],
            base_url=os.getenv('DEEPSEEK_BASE_URL','https://api.deepseek.com'),timeout=90,max_retries=1)

    def call(self,eid,messages,**options):
        # Check the persisted choice on every request, including retries and routing.
        require_cloud_mode(self.store, eid)
        from .orchestration.budget import calls
        budget=calls.get()
        review_only=options.pop('review_only',False)
        if budget is not None and not review_only:
            if budget['used']>=8:raise ValueError('本轮调用预算已用尽；已有证据与产物保留')
            budget['used']+=1
        from .orchestration.compact import messages_for_llm,schema_for_llm
        from .evolution.runtime import augment
        messages=messages if review_only else messages_for_llm(augment(self.store,eid,messages))
        if 'tools' in options:options['tools']=schema_for_llm(options['tools'])
        from .orchestration.compact import transport_view
        if not review_only:messages=transport_view(messages,options.get('tools'))
        self.last_messages=messages
        values=dict(model=self.model,messages=messages,**options)
        basis='USD reference estimate: DeepSeek Flash peak tariff, 2026-11-30; legacy deepseek-chat price not verified; env overrides supported'
        try:
            result=self.client.chat.completions.create(**values)
        except Exception as error:
            # Exception bodies can contain request headers; persist only the exception class.
            self.store.execute('INSERT INTO llm_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                (uid('llm'),eid,self.model,None,None,None,None,None,basis,'failed',type(error).__name__,now()))
            raise
        usage=result.usage
        incoming=usage.prompt_tokens if usage else None
        outgoing=usage.completion_tokens if usage else None
        cached=getattr(usage,'prompt_cache_hit_tokens',None) if usage else None
        if cached is None and usage:
            cached=getattr(getattr(usage,'prompt_tokens_details',None),'cached_tokens',0) or 0
        rates={name:float(os.getenv(env,default)) for name,env,default in (
            ('input','DEEPSEEK_INPUT_USD_PER_MILLION','.30'),
            ('cached_input','DEEPSEEK_CACHED_INPUT_USD_PER_MILLION','.006'),
            ('output','DEEPSEEK_OUTPUT_USD_PER_MILLION','1.20'))}
        basis=f'USD per million {rates}; returned_model={result.model}; reference Flash peak rates, 2026-11-30, env overrides; estimate, not invoice'
        cost=None
        if incoming is not None and outgoing is not None:
            cost=((incoming-cached)*rates['input']+cached*rates['cached_input']+outgoing*rates['output'])/1e6
        self.store.execute('INSERT INTO llm_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
            (uid('llm'),eid,self.model,result.model,incoming,outgoing,cached,cost,basis,'completed',None,now()))
        return result.choices[0].message
