import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from battlab.storage import Store
from battlab.knowledge.service import KnowledgeService

parser=argparse.ArgumentParser(description='本地电池知识检索（引用真实 PDF 页码）')
parser.add_argument('query');parser.add_argument('--mode',choices=['bm25','dense','hybrid','hybrid_rerank'],default='hybrid_rerank')
parser.add_argument('--layer',choices=['L1','L2','L2_method']);parser.add_argument('--scope',choices=['auto','battery','methodology','all'],default='auto');parser.add_argument('--chemistry');parser.add_argument('--task-type');parser.add_argument('--top-k',type=int,default=5)
args=parser.parse_args();service=KnowledgeService(Store());result=service.search(vars(args))
print(f"{result['evidence_status']}: {result['reason']} ({result['latency_ms']:.1f} ms)")
for h in result['hits']:
    locator=f"PDF p.{h['page_start']}" if h['page_start'] else h['section']
    print(f"\n{h['doc_id']} | {h['title']} | {locator} | score={h['score']:.5f}\n{h['text']}\n{h['source_url']}")
