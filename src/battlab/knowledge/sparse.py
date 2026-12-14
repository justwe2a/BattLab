"""Deterministic bilingual BM25: one persisted vocabulary/IDF for index and query."""
import json
import math
import re
from collections import Counter
import jieba
from .config import ROOT, INDEX_ROOT

jieba.dt.tmp_dir = str(ROOT/'cache')
STOP = set('a an the and or of for to in on is are was were with by from as at this that it be we our can'.split())

def tokenize(text):
    text = text.lower().replace('δ',' delta ').replace('∆',' delta ').replace('Δ',' delta ')
    words = []
    for block in re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]+',text):
        tokens = jieba.cut(block) if re.search(r'[\u4e00-\u9fff]',block) else [block]
        words.extend(t for t in tokens if t.strip() and t not in STOP)
    return words

class BM25:
    def __init__(self, path=None):
        self.path = path or INDEX_ROOT/'bm25.json'
        self.data = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else None

    def fit(self, texts):
        tokens = [tokenize(text) for text in texts]
        df = Counter(t for row in tokens for t in set(row))
        vocabulary = {term:i for i,term in enumerate(sorted(df))}
        n = len(tokens)
        self.data = dict(vocabulary=vocabulary,idf={t:math.log(1+(n-f+.5)/(f+.5)) for t,f in df.items()},
                         avgdl=sum(map(len,tokens))/n,n=n,k1=1.2,b=.75,tokenizer='jieba+ascii.v1')
        self.path.write_text(json.dumps(self.data,ensure_ascii=False),encoding='utf-8')

    def vector(self, text, query=False):
        tokens = tokenize(text); counts = Counter(tokens); d = self.data
        values = {}
        for term, tf in counts.items():
            if term not in d['vocabulary']:
                continue
            weight = 1.0 if query else d['idf'][term]*tf*(d['k1']+1)/(tf+d['k1']*(1-d['b']+d['b']*len(tokens)/d['avgdl']))
            values[d['vocabulary'][term]] = weight
        indices = sorted(values)
        return {'indices':indices,'values':[values[i] for i in indices]}
