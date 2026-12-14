"""Bounded LLM views. The original messages and tool artifacts remain in SQLite."""
import json

OMIT = {'artifact_ids','fit_cell_ids','predict_cell_ids','fit_vehicle_ids',
        'predict_vehicle_ids','threshold_vehicle_ids','model_parameters','train_vehicles',
        'test_vehicles','scaler_mean','scaler_scale','x_fit_mean','path',
        'feature_columns','used_feature_columns','source_text'}

def compact(value, depth=0):
    if isinstance(value, dict):
        omit=set(OMIT)
        if value.get('grade')=='A':omit|={'excerpt'}  # Metrics are already in the structured run.
        if 'dataset_id' in value and 'target_kind' in value:
            if value['target_kind']=='fault_presence':omit|={'sampling_step','soh_horizon','observation_n','despike_capacity','target_transform'}
            else:omit|={'ev_scope','threshold_scope','threshold_objective','vehicle_aggregation','test_fraction'}
            if value['target_kind']=='total_life':omit|={'sampling_step','soh_horizon'}
        result={k:compact(v,depth+1) for k,v in value.items() if k not in omit}
        if isinstance(result.get('features'),dict):result['features']=dict(list(result['features'].items())[:6])
        if isinstance(result.get('features'),list):result['features']=result['features'][:3]
        return result
    if isinstance(value, list):
        limit=6 if depth<4 else 3
        return [compact(v,depth+1) for v in value[:limit]] + ([{'omitted_items':len(value)-limit}] if len(value)>limit else [])
    if isinstance(value,str):return value[:900]+('…' if len(value)>900 else '')
    return value

def bounded(value, chars=14000):
    result=compact(value)
    # Keep complete JSON, reducing older entries before truncating leaf strings.
    def shrink(v):
        if isinstance(v,dict):return {k:shrink(x) for k,x in v.items()}
        if isinstance(v,list):return [shrink(x) for x in v[:3]]
        if isinstance(v,str):return v[:350]
        return v
    if len(json.dumps(result,ensure_ascii=False))>chars:result=shrink(result)
    return result

def messages_for_llm(messages):
    """Keep the request and two recent complete function-call/response groups."""
    if len(messages)<3:return messages
    head=messages[:2];groups=[]
    for m in messages[2:]:
        if m['role']!='tool' or not groups:groups.append([])
        groups[-1].append(m)
    return head+[m for group in groups[-2:] for m in group]

def schema_for_llm(value):
    if isinstance(value,dict):return {k:schema_for_llm(v) for k,v in value.items() if k!='title'}
    if isinstance(value,list):return [schema_for_llm(v) for v in value]
    return value

def transport_view(messages,tools=None):
    """Bound the whole request, rather than each individual tool response.

    Conservative character estimate leaves headroom below 12k actual tokens.
    Full structured facts stay on disk/UI. Never truncate JSON or call arguments.
    """
    def size(value):
        text=json.dumps(value,ensure_ascii=False,separators=(',',':'))
        return sum(1 if ord(c)>127 else 1/3 for c in text)
    result=[dict(m) for m in messages]
    def slim(v,limit):
        if isinstance(v,dict):return {k:slim(x,limit) for k,x in v.items() if k not in OMIT|{'geometry','legend_bounds','canvas_pixels','raw_prediction'}}
        if isinstance(v,list):return [slim(x,limit) for x in v[:limit]]+([{'omitted_items':len(v)-limit}] if len(v)>limit else [])
        if isinstance(v,str):return v[:350]+('…（完整原文在工具产物中）' if len(v)>350 else '')
        return v
    for limit in (3,2,1):
        if size(result)+size(tools or [])<=8500:break
        for m in result:
            if m['role'] not in ('user','tool') or not isinstance(m.get('content'),str):continue
            try:value=json.loads(m['content'])
            except (ValueError,TypeError):continue
            reduced=slim(value,limit)
            # The current natural language request and code repair input are not summaries.
            if isinstance(value,dict):
                for key in ('request','previous_source','error'):
                    if key in value:reduced[key]=value[key]
            m['content']=json.dumps(reduced,ensure_ascii=False,separators=(',',':'))
    # Drop only whole older call/response groups, preserving the current request.
    if size(result)+size(tools or [])>8500 and len(result)>3:
        groups=[]
        for m in result[2:]:
            if m['role']!='tool' or not groups:groups.append([])
            groups[-1].append(m)
        result=result[:2]+[m for group in groups[-1:] for m in group]
    return result
