"""Four real retrieval ablations; metrics recomputed from saved ranked predictions."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.storage import Store
from battlab.knowledge.config import ROOT
from battlab.knowledge.service import KnowledgeService

MODES=('bm25','dense','hybrid','hybrid_rerank')

def score_records(records):
    output=[]
    for mode in MODES:
        for split in ('dev','test','all'):
            subset=[r for r in records if r['mode']==mode and (split=='all' or r['split']==split)]
            if not subset:continue
            positives=[r for r in subset if r['gold_doc_ids']]
            paginated=[r for r in positives if any(e['page'] is not None for e in r['evidence'])]
            boundaries=[r for r in subset if not r['gold_doc_ids']]
            recalls=[];reciprocal=[];page_hits=[]
            for r in positives:
                gold=set(r['gold_doc_ids']);hits=r['result']['hits']
                recalls.append(len(gold & {h['doc_id'] for h in hits[:5]})/len(gold))
                reciprocal.append(next((1/(i+1) for i,h in enumerate(hits[:10]) if h['doc_id'] in gold),0.))
            for r in paginated:
                page_hits.append(any(h['doc_id']==e['doc_id'] and h['page_start'] is not None and h['page_start']<=e['page']<=h['page_end'] for e in r['evidence'] if e['page'] is not None for h in r['result']['hits'][:5]))
            mean=lambda x:sum(x)/len(x) if x else None
            output.append(dict(mode=mode,split=split,answerable=len(positives),boundaries=len(boundaries),
                recall_at_5=mean(recalls),mrr_at_10=mean(reciprocal),page_hit_at_5=mean(page_hits),
                engineering_isolation=mean([all(h['domain']=='battery' and h['layer'] in ('L1','L2') for h in r['result']['hits']) for r in subset]),
                boundary_abstention=mean([r['result']['evidence_status']=='insufficient_evidence' for r in boundaries]),
                answerable_evidence_rate=mean([r['result']['evidence_status']=='retrieved_evidence' for r in positives]),
                avg_query_ms=mean([r['result']['latency_ms'] for r in subset]),
                avg_answerable_query_ms=mean([r['result']['latency_ms'] for r in positives])))
    return output

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--recompute-only',action='store_true');parser.add_argument('--split',choices=['dev','test','all'],default='all');args=parser.parse_args()
    output=ROOT/'artifacts/m3a/retrieval';output.mkdir(parents=True,exist_ok=True)
    path=output/(args.split+'_predictions.jsonl')
    if not args.recompute_only:
        questions=[]
        for split in ('dev','test'):
            if args.split in ('all',split):questions.extend(json.loads(line) for line in (ROOT/f'evaluations/retrieval/{split}.jsonl').read_text(encoding='utf-8').splitlines())
        service=KnowledgeService(Store());startup=time.perf_counter()
        # A dev question warms both actual models; cold-start time reported separately.
        service.search(dict(query='What causes lithium battery capacity degradation?',mode='hybrid_rerank'))
        cold=time.perf_counter()-startup
        with path.open('w',encoding='utf-8') as f:
            for mode in MODES:
                for question in questions:
                    result=service.search(dict(query=question['query'],mode=mode,top_k=10,candidate_k=30))
                    record=dict(question,mode=mode,result=result)
                    f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
                    print(f"{mode} {question['id']} {result['latency_ms']:.1f} ms {result['evidence_status']}",flush=True)
        (output/(args.split+'_runtime.json')).write_text(json.dumps(dict(cold_start_seconds=cold,peak_vram_mib=service.models.peak_vram_mib),indent=2),encoding='utf-8')
        service.models.release()
    records=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    metrics=score_records(records)
    (output/(args.split+'_metrics.json')).write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
