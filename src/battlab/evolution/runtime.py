"""Release-scoped additions; baseline experiments keep baseline behavior."""
import json,re
from ..storage import ROOT
from .service import snapshot,cards_for

def calibration(store,eid):
    if store is not None and eid and snapshot(store,eid)['router']=='v2':
        return json.loads((ROOT/'artifacts/models/router/v2/config.json').read_text(encoding='utf-8'))['calibration']
    return None

def knowledge_redirect(store,eid,text,route,has_runs):
    if has_runs or route.tier!='quick':return False
    selected=cards_for(store,eid,route.task_type,'routing')
    return any(c['id']=='empty_archive_literature' for c in selected) and bool(re.search(r'文献|论文|页码|PDF|XML|章节|paper|citation',text,re.I))

def augment(store,eid,messages):
    if not eid:return messages
    release=snapshot(store,eid)
    if not release['cards'] and not release['prompt']:return messages
    system=' '.join(str(m.get('content','')) for m in messages if m.get('role')=='system')
    stage='codegen' if 'build_model()' in system else 'planning' if '方案' in system and 'JSON' in system else 'analysis'
    rows=store.rows("SELECT payload FROM messages WHERE experiment_id=? AND role='route' ORDER BY rowid DESC LIMIT 1",(eid,))
    task=json.loads(rows[0]['payload']).get('task_type','qa_knowledge') if rows else 'qa_knowledge'
    additions=[c['text'] for c in cards_for(store,eid,task,stage)]
    if release['prompt'] and stage in ('analysis','codegen'):additions.append(release['prompt'])
    if not additions:return messages
    # Keep the first system/user pair intact for the shared history compactor.
    first={**messages[0],'content':messages[0]['content']+'\n本发布版本的作用域经验（不改变用户约束或科学协议）：\n'+'\n'.join(additions)}
    return [first,*messages[1:]]
