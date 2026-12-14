"""Grounded term/mechanism lookups and four retrieval modes."""
import json
import re
import time
import sqlite3
from .config import INDEX_ROOT, INDEX_VERSION, ROOT
from .corpus import documents, page_text, compact, source_section
from .sparse import BM25
from .schemas import SearchInput

def norm(value):
    return re.sub(r'[\s_\-]+','',value).casefold().replace('nmc','ncm')

def import_mechanisms(store):
    rows = json.loads((ROOT/'kb/mechanism_seeds.json').read_text(encoding='utf-8'))
    for row in rows:
        sources=[]
        for ref in [row,*row.get('supporting_sources',[])]:
            text = compact(page_text(ref['doc_id'],ref['page']))
            pos = text.casefold().find(ref['anchor'].casefold())
            if pos < 0:raise ValueError(f"Evidence anchor absent: {row['id']} page {ref['page']}")
            sources.append({'doc_id':ref['doc_id'],'page_start':ref['page'],'page_end':ref['page'],
                            'section':ref.get('section',f"PDF page {ref['page']}"),'excerpt':text[max(0,pos-100):pos+len(ref['anchor'])+180]})
        row = dict(row,status='draft_grounded',direction_basis='physical variable change, independent of SHAP sign',
                   source=sources[0],sources=sources)
        # Rebuilding a derived index must not reset human review decisions.
        prior=store.rows('SELECT status,content FROM kb_mechanisms WHERE mechanism_id=?',(row['id'],))
        if prior:
            previous=json.loads(prior[0]['content'])
            row['status']=prior[0]['status']
            row['reviews']=previous.get('reviews',[])
            row['review_note']=previous.get('review_note','')
        store.execute('INSERT OR REPLACE INTO kb_mechanisms VALUES(?,?,?,?,?,?)',
                      (row['id'],row['feature'],row['direction'],json.dumps(row['chemistry']),row['status'],json.dumps(row,ensure_ascii=False)))
    return len(rows)

class KnowledgeService:
    def __init__(self, store, vector_store=None, models=None):
        self.store = store
        self._vectors = vector_store
        self._models = models

    @property
    def vectors(self):
        if self._vectors is None:
            from .vector_store import QdrantStore
            self._vectors = QdrantStore()
        return self._vectors

    @property
    def models(self):
        if self._models is None:
            from .models import MODELS
            self._models = MODELS
        return self._models

    def terms(self):
        try:return self.store.rows('SELECT * FROM kb_terms ORDER BY term_id')
        except sqlite3.OperationalError:return []

    def mechanisms(self):
        try:
            rows=[json.loads(r['content']) for r in self.store.rows('SELECT content FROM kb_mechanisms ORDER BY mechanism_id')]
            titles={r['id']:r['title'] for r in documents()}
            for row in rows:
                for source in [row['source'],*row.get('sources',[])]:source['title']=titles.get(source['doc_id'],source['doc_id'])
            return rows
        except sqlite3.OperationalError:return []

    def review(self,id,status,note):
        from ..storage import now
        with self.store.connect() as c:
            row=c.execute('SELECT content FROM kb_mechanisms WHERE mechanism_id=?',(id,)).fetchone()
            if not row:raise KeyError(id)
            item=json.loads(row['content']);item['status']=status;item['review_note']=note
            item.setdefault('reviews',[]).append({'status':status,'note':note,'at':now()})
            c.execute('UPDATE kb_mechanisms SET status=?,content=? WHERE mechanism_id=?',(status,json.dumps(item,ensure_ascii=False),id))
        return next(m for m in self.mechanisms() if m['id']==id)

    def lookup_term(self, query):
        key = norm(query)
        return {'matches':[dict(r,synonyms=[x for x in r['synonyms'].split(';') if x]) for r in self.terms() if key in {norm(x) for x in [r['zh'],r['en'],r['abbr'],*r['synonyms'].split(';')] if x}]}

    def expand_query(self, query):
        additions = []
        for row in self.terms():
            aliases = [row['zh'],row['en'],row['abbr'],*row['synonyms'].split(';')]
            for alias in filter(None,aliases):
                pattern = re.escape(alias) if re.search('[\u4e00-\u9fff]',alias) else r'(?<!\w)'+re.escape(alias)+r'(?!\w)'
                if re.search(pattern,query,re.I):
                    additions.append(row['en'])
                    break
        return query+' '+ ' '.join(dict.fromkeys(additions)) if additions else query

    def lookup_mechanism(self, feature, direction=None, chemistry='general'):
        matches=[]
        chemistry = chemistry.upper().replace('NMC','NCM') if chemistry!='general' else chemistry
        for item in self.mechanisms():
            if norm(feature) not in {norm(x) for x in [item['feature'],*item['aliases']]}:
                continue
            if direction and item['direction'] != direction:
                continue
            if chemistry not in item['chemistry'] and 'general' not in item['chemistry']:
                continue
            matches.append(item)
        return {'matches':matches,'message':'请按每条 status 区分已审核、草稿及待改；物理方向独立于 SHAP 符号。' if matches else '现有知识库暂无支持该特征与体系的已核对机理'}

    def boundary(self, query):
        if re.search(r'\b(langgraph|codex|ace|gepa|dgm|hyperagents|docker|kubernetes)\b|deepseek\s*harness',query,re.I):
            return 'engineering_ref：工程资料不进入电池领域检索。'
        for r in documents():
            if r['status'] != 'unavailable':
                continue
            aliases=[r['id'],r['title']]
            if r['id']=='librain2026': aliases.append('LiBrain')
            if any(alias.casefold() in query.casefold() for alias in aliases):
                return f"unavailable：{r['id']} 未取得全文，不能提供正文证据。"
        return None

    def search(self, request):
        try:
            from qdrant_client.http.exceptions import ResponseHandlingException,UnexpectedResponse
            qdrant_errors=(ResponseHandlingException,UnexpectedResponse)
        except ImportError:
            qdrant_errors=()
        try:return self._search(request)
        except (ImportError,OSError,RuntimeError,*qdrant_errors) as error:
            request=SearchInput.model_validate(request)
            if self._models:self._models.state='unavailable';self._models.error=type(error).__name__
            return dict(hits=[],query=request.query,normalized_query=request.query,mode=request.mode,
                evidence_status='insufficient_evidence',reason='文献检索暂不可用。请在「费用与状态」检查知识库与检索组件。',latency_ms=0,
                peak_vram_mib=0,index_version=INDEX_VERSION,confidence='low',weak_evidence=True,scope=request.scope,degraded=True,
                fallback_terms=self.lookup_term(request.query)['matches'],fallback_mechanisms=[])

    def _search(self, request):
        request=SearchInput.model_validate(request)
        started=time.perf_counter(); expanded=self.expand_query(request.query)
        scope=request.scope
        if scope=='auto':scope='all' if re.search(r'shap|patchtst|chronos|conformal|sklearn|phmforge|ridge|归因|不确定性|机器学习|线性回归|时序模型',request.query,re.I) else 'battery'
        if request.layer=='L2_method':scope='methodology'
        boundary=self.boundary(request.query)
        hits=[];status='insufficient_evidence';reason=boundary or ''
        confidence='low';degraded=False;fallback_terms=[];fallback_mechanisms=[]
        if not boundary:
            from .runtime import qdrant_online
            if not qdrant_online():
                degraded=True;reason='Qdrant 未连接，无法检索文献。'
                reason+=('已尝试匹配本地知识条目。' if self.terms() or self.mechanisms() else '本地术语库与机理库尚未导入。')
                fallback_terms=[r for r in self.terms() if any(a and a.casefold() in request.query.casefold() for a in [r['zh'],r['en'],r['abbr'],*r['synonyms'].split(';')])]
                fallback_mechanisms=[r for r in self.mechanisms() if any(a.casefold() in request.query.casefold() for a in [r['feature'],*r['aliases']])]
                return dict(hits=[],query=request.query,normalized_query=expanded,mode=request.mode,evidence_status=status,reason=reason,latency_ms=(time.perf_counter()-started)*1000,peak_vram_mib=0,index_version=INDEX_VERSION,confidence='low',weak_evidence=True,scope=scope,degraded=True,fallback_terms=fallback_terms,fallback_mechanisms=fallback_mechanisms)
            sparse=BM25().vector(expanded,query=True)
            dense=None
            if request.mode!='bm25':
                dense=self.models.encode([expanded])[0]
            filters={key:getattr(request,key) for key in ('layer','chemistry','task_type','doc_id')};filters['scope']=scope
            if filters['chemistry']:
                filters['chemistry']=filters['chemistry'].upper().replace('NMC','NCM') if filters['chemistry']!='general' else 'general'
            hits=self.vectors.search(request.mode,dense,sparse,filters,max(request.top_k,request.candidate_k))
            for hit in hits:
                if hit.get('page_start') is None:
                    hit['section']=source_section(hit['doc_id'],hit['text'],hit['section'])
            if request.mode=='hybrid_rerank' and hits:
                scores=self.models.rerank(expanded,[h['title']+'\n'+h['text'] for h in hits])
                for hit,score in zip(hits,scores):
                    hit['retrieval_score']=hit['score'];hit['score']=score;hit['rerank_score']=score
                hits.sort(key=lambda h:h['score'],reverse=True)
            # Conservative evidence signalling, not an LLM answer or certainty score.
            qualified=bool(hits)
            # RRF score alone is not semantic confidence: require lexical battery context.
            domain_context=bool(re.search(r'batter|lithium|electrode|electrolyt|capacity|voltage|degrad|plating|charging|discharg|dynamic.vae|\b(lfp|ncm|nmc|soc|soh|rul|sei|matr|eol|ica|lli|lam|ev|bms)\b|电池|锂|电芯|容量|寿命|析锂|充电|放电|衰减|内阻',expanded,re.I))
            if qualified and (domain_context or scope in ('methodology','all')):
                confidence='high' if request.mode=='hybrid_rerank' and hits[0]['score']>=0 else 'medium'
                status='retrieved_evidence';reason='检索匹配较强，请核对原文适用范围。' if confidence=='high' else '本地文献直接证据较弱，仍返回相关片段供审阅。'
            else:
                reason='本地文献直接证据较弱；下列相关片段供审阅，不能据此确认结论。'
        return dict(hits=hits[:request.top_k],query=request.query,normalized_query=expanded,mode=request.mode,
                    evidence_status=status,reason=reason,latency_ms=(time.perf_counter()-started)*1000,
                    peak_vram_mib=self._models.peak_vram_mib if self._models else 0,index_version=INDEX_VERSION,confidence=confidence,weak_evidence=confidence!='high',scope=scope,degraded=degraded,fallback_terms=fallback_terms,fallback_mechanisms=fallback_mechanisms)
