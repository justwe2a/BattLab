"""Build source metadata, BM25 and true GPU dense vectors into native Qdrant."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.storage import Store
from battlab.knowledge.config import ROOT, INDEX_ROOT, INDEX_VERSION, MODEL_REVISIONS
from battlab.knowledge.corpus import build_corpus, documents
from battlab.knowledge.service import import_mechanisms
from battlab.knowledge.sparse import BM25

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--metadata-only',action='store_true');args=parser.parse_args()
    started=time.perf_counter();store=Store();chunks=build_corpus(store);count=import_mechanisms(store)
    bm25=BM25();texts=[c['title']+'\n'+c['text'] for c in chunks];bm25.fit(texts)
    report=dict(index_version=INDEX_VERSION,chunks=len(chunks),mechanisms=count,terms=len(store.rows('SELECT * FROM kb_terms')),
                documents={layer:sum(r['layer']==layer and r['domain']=='battery' and r['status']=='available' for r in documents()) for layer in ('L1','L2')},
                methodology_documents=sum(r['domain']=='methodology' for r in documents()),
                engineering_refs=sum(r['domain']=='engineering_ref' for r in documents()),unavailable=sum(r['status']=='unavailable' for r in documents()),model_revisions=MODEL_REVISIONS)
    if not args.metadata_only:
        from battlab.knowledge.vector_store import QdrantStore
        from battlab.knowledge.models import MODELS
        from qdrant_client.models import PointStruct,SparseVector
        vectors=QdrantStore();vectors.create()
        for start in range(0,len(chunks),32):
            batch=chunks[start:start+32];dense=MODELS.encode(texts[start:start+32])
            points=[PointStruct(id=c['id'],payload={k:v for k,v in c.items() if k!='id'},
                                vector={'dense':d,'sparse':SparseVector(**bm25.vector(t))}) for c,d,t in zip(batch,dense,texts[start:start+32])]
            vectors.upsert(points)
            print(f'Indexed {min(start+32,len(chunks))}/{len(chunks)} real chunks',flush=True)
        report['peak_vram_mib']=MODELS.peak_vram_mib
        # A rebuild replaces this derived corpus, including removed/old-version chunks.
        current={c['id'] for c in chunks};offset=None;obsolete=[]
        while True:
            points,offset=vectors.client.scroll(vectors.collection,limit=256,offset=offset,with_payload=False,with_vectors=False)
            obsolete.extend(str(p.id) for p in points if str(p.id) not in current)
            if offset is None:break
        if obsolete:vectors.client.delete(vectors.collection,points_selector=obsolete,wait=True)
        report['qdrant_points']=vectors.client.count(vectors.collection,exact=True).count
        MODELS.release()
    report['elapsed_seconds']=time.perf_counter()-started
    report['dense_indexed']=not args.metadata_only
    path=ROOT/'artifacts/m3b'/('corpus.json' if args.metadata_only else 'build.json')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
