from typing import Literal
from pydantic import BaseModel, Field, ConfigDict

class Input(BaseModel):
    model_config = ConfigDict(extra='forbid')

class TermInput(Input):
    query: str = Field(min_length=1)

class TermRecord(BaseModel):
    term_id: int
    zh: str
    en: str
    abbr: str
    category: str
    synonyms: list[str]
    note: str

class TermOutput(BaseModel):
    matches: list[TermRecord]

class MechanismInput(Input):
    feature: str
    direction: str | None = None
    chemistry: str = 'general'

class Source(BaseModel):
    doc_id: str
    title: str = ''
    page_start: int | None
    page_end: int | None
    section: str
    excerpt: str

class MechanismRecord(BaseModel):
    id: str
    feature: str
    aliases: list[str]
    direction: str
    chemistry: list[str]
    mechanism: str
    association: str
    boundary: str
    status: str
    direction_basis: str
    source: Source
    sources: list[Source] = Field(default_factory=list)

class MechanismOutput(BaseModel):
    matches: list[MechanismRecord]
    message: str

class SearchInput(Input):
    query: str = Field(min_length=1)
    mode: Literal['bm25','dense','hybrid','hybrid_rerank'] = 'hybrid_rerank'
    top_k: int = Field(default=5,ge=1,le=30)
    candidate_k: int = Field(default=30,ge=10,le=100)
    scope: Literal['auto','battery','methodology','all'] = 'auto'
    layer: Literal['L1','L2','L2_method'] | None = None
    chemistry: str | None = None
    task_type: str | None = None
    doc_id: str | None = None

class SearchHit(BaseModel):
    chunk_id: str
    score: float
    retrieval_score: float | None = None
    rerank_score: float | None = None
    text: str
    doc_id: str
    title: str
    domain: str
    layer: Literal['L1','L2','L2_method']
    page_start: int | None
    page_end: int | None
    section: str
    chemistry: list[str]
    task_type: list[str]
    source_url: str
    text_hash: str
    index_version: str
    review_status: str

class SearchOutput(BaseModel):
    hits: list[SearchHit]
    mode: str
    query: str
    normalized_query: str
    evidence_status: str
    reason: str
    latency_ms: float
    peak_vram_mib: float
    index_version: str
    confidence: Literal['high','medium','low'] = 'low'
    weak_evidence: bool = True
    scope: str = 'battery'
    degraded: bool = False
    fallback_terms: list[dict] = Field(default_factory=list)
    fallback_mechanisms: list[dict] = Field(default_factory=list)

class ReviewInput(Input):
    status: Literal['approved','needs_edit']
    note: str = Field(default='',max_length=2000)
