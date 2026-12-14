import json
from pathlib import Path
import torch
from torch import nn
from ..knowledge.config import configure_cache
from ..storage import ROOT

configure_cache()
BASE=ROOT/'cache/models/chinese-roberta-wwm-ext'
MODEL=ROOT/'artifacts/models/router/v1'
from .labels import TIERS,TASKS,VERSION

class DualRouter(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        from transformers import AutoModel,AutoConfig
        config=AutoConfig.from_pretrained(BASE,local_files_only=True)
        self.encoder=AutoModel.from_pretrained(BASE,local_files_only=True) if pretrained else AutoModel.from_config(config)
        self.dropout=nn.Dropout(.1)
        self.tier=nn.Linear(config.hidden_size,len(TIERS))
        self.task=nn.Linear(config.hidden_size,len(TASKS))
    def forward(self,**tokens):
        cls=self.dropout(self.encoder(**tokens).last_hidden_state[:,0])
        return self.tier(cls),self.task(cls)

def load(device='cpu'):
    from transformers import AutoTokenizer
    config=json.loads((MODEL/'config.json').read_text(encoding='utf-8'))
    model=DualRouter();model.load_state_dict(torch.load(MODEL/'weights.pt',map_location='cpu',weights_only=True))
    return model.to(device).eval(),AutoTokenizer.from_pretrained(BASE,local_files_only=True),config

def read_data(split):
    return [r for line in (ROOT/'evaluations/routing/v1.jsonl').read_text(encoding='utf-8').splitlines() if (r:=json.loads(line))['split']==split]
