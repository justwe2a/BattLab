"""Lazy FP16 GPU inference with bounded batches and explicit release for training."""
import gc
import threading
from .config import MODEL_ROOT, configure_cache

class GPUModels:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.kind = None
        self.lock = threading.RLock()
        self.peak_vram_mib = 0.0
        self.loaded = {}
        self.state = 'unloaded'
        self.error = None

    def release(self):
        with self.lock:
            self.model = self.tokenizer = self.kind = None
            self.loaded.clear()
            self.state='unloaded'
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load(self, kind):
        if self.kind == kind:
            return
        if kind in self.loaded:
            self.model,self.tokenizer=self.loaded[kind];self.kind=kind
            return
        self.state='loading'
        configure_cache()
        import torch
        from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
        name = 'bge-m3' if kind=='dense' else 'bge-reranker-v2-m3'
        path = MODEL_ROOT/name
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; run scripts/verify_gpu.py. No silent CPU substitute.')
        self.tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
        cls = AutoModel if kind=='dense' else AutoModelForSequenceClassification
        self.model = cls.from_pretrained(path,local_files_only=True,dtype=torch.float16).to('cuda').eval()
        self.kind = kind
        self.loaded[kind]=(self.model,self.tokenizer)
        self.state='ready' if len(self.loaded)==2 else 'unloaded'

    def _record_peak(self):
        import torch
        torch.cuda.synchronize()
        self.peak_vram_mib = max(self.peak_vram_mib,torch.cuda.max_memory_allocated()/2**20)

    def encode(self, texts, batch_size=4):
        with self.lock:
            import torch
            self.load('dense')
            vectors = []
            with torch.inference_mode():
                for start in range(0,len(texts),batch_size):
                    tokens = self.tokenizer(texts[start:start+batch_size],padding=True,truncation=True,max_length=768,return_tensors='pt').to('cuda')
                    # BGE-M3 dense representation uses normalized CLS, not mean pooling.
                    outputs = self.model(**tokens).last_hidden_state[:,0].float()
                    vectors.extend(torch.nn.functional.normalize(outputs,p=2,dim=1).cpu().tolist())
            self._record_peak()
            return vectors

    def rerank(self, query, passages, batch_size=2):
        with self.lock:
            import torch
            self.load('rerank')
            scores = []
            with torch.inference_mode():
                for start in range(0,len(passages),batch_size):
                    pairs = [(query,text) for text in passages[start:start+batch_size]]
                    tokens = self.tokenizer(pairs,padding=True,truncation=True,max_length=768,return_tensors='pt').to('cuda')
                    scores.extend(self.model(**tokens).logits.view(-1).float().cpu().tolist())
            self._record_peak()
            return scores

MODELS = GPUModels()
