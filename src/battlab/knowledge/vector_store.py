"""Named dense/sparse vectors with filtering inside every recall operation."""
from typing import Protocol
from qdrant_client import QdrantClient, models as m
from .config import COLLECTION, INDEX_VERSION

class VectorStore(Protocol):
    def upsert(self, points: list): ...
    def search(self, mode: str, dense, sparse, filters: dict, limit: int): ...

def payload_filter(filters):
    scope=filters.get('scope','battery')
    domains=['battery','methodology'] if scope=='all' else ['methodology'] if scope=='methodology' else ['battery']
    conditions = [m.FieldCondition(key='domain',match=m.MatchAny(any=domains)),
                  m.FieldCondition(key='index_version',match=m.MatchValue(value=INDEX_VERSION))]
    for field in ('layer','chemistry','task_type','doc_id'):
        value = filters.get(field)
        if value:
            conditions.append(m.FieldCondition(key=field,match=m.MatchAny(any=value if isinstance(value,list) else [value])))
    return m.Filter(must=conditions)

class QdrantStore:
    def __init__(self, collection=COLLECTION):
        # The native loopback HTTP service must not inherit an external HTTP proxy.
        self.client = QdrantClient(url='http://127.0.0.1:6333',timeout=5,trust_env=False)
        self.collection = collection

    def create(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection,
                vectors_config={'dense':m.VectorParams(size=1024,distance=m.Distance.COSINE,on_disk=True)},
                sparse_vectors_config={'sparse':m.SparseVectorParams(index=m.SparseIndexParams(on_disk=True))},
                on_disk_payload=True)
        for key in ('layer','chemistry','task_type','doc_id','domain','index_version'):
            self.client.create_payload_index(self.collection,key,m.PayloadSchemaType.KEYWORD,wait=True)

    def upsert(self, points):
        self.client.upsert(self.collection,points=points,wait=True)

    def search(self, mode, dense, sparse, filters, limit):
        selection = payload_filter(filters)
        if mode in ('hybrid','hybrid_rerank'):
            result = self.client.query_points(self.collection,
                prefetch=[m.Prefetch(query=dense,using='dense',filter=selection,limit=limit),
                          m.Prefetch(query=m.SparseVector(**sparse),using='sparse',filter=selection,limit=limit)],
                query=m.FusionQuery(fusion=m.Fusion.RRF),query_filter=selection,limit=limit,with_payload=True)
        else:
            result = self.client.query_points(self.collection,
                query=m.SparseVector(**sparse) if mode=='bm25' else dense,
                using='sparse' if mode=='bm25' else 'dense',query_filter=selection,limit=limit,with_payload=True)
        return [dict(chunk_id=str(p.id),score=p.score,**p.payload) for p in result.points]
