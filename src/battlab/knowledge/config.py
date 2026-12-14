"""One D-drive runtime location, set before importing model libraries."""
import os
from pathlib import Path
from ..storage import ROOT

MODEL_ROOT = ROOT / 'cache/models'
INDEX_ROOT = ROOT / 'data/knowledge'
COLLECTION = 'battlab_kb_v1'
INDEX_VERSION = '2026-12-01.m3b'
MODEL_REVISIONS = {
    'bge-m3': '5617a9f61b028005a4858fdac845db406aefb181',
    'bge-reranker-v2-m3': '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e',
}

def configure_cache():
    paths = {'HF_HOME': MODEL_ROOT/'huggingface',
             'HUGGINGFACE_HUB_CACHE': MODEL_ROOT/'huggingface/hub',
             'HF_HUB_CACHE': MODEL_ROOT/'huggingface/hub',
             'TORCH_HOME': MODEL_ROOT/'torch',
             'XDG_CACHE_HOME': ROOT/'cache', 'HF_XET_CACHE': MODEL_ROOT/'xet'}
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    return {name: str(path) for name, path in paths.items()}

configure_cache()
