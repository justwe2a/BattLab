"""Fast status reads and one optional background GPU warmup, no extra service."""
import json
import threading
import urllib.request
from .models import MODELS

def qdrant_online():
    try:
        with urllib.request.urlopen('http://127.0.0.1:6333/collections',timeout=.6) as response:
            return response.status==200
    except OSError:return False

_warm_lock=threading.Lock()

def warmup():
    if MODELS.state in ('loading','ready'):return {'state':MODELS.state}
    if not _warm_lock.acquire(blocking=False):return {'state':'loading'}
    MODELS.state='loading';MODELS.error=None
    def work():
        try:
            MODELS.encode(['battery health'])
            MODELS.rerank('battery health',['Battery capacity decreases during degradation.'])
            MODELS.state='ready'
        except Exception as error:
            MODELS.state='unavailable';MODELS.error=type(error).__name__
        finally:_warm_lock.release()
    threading.Thread(target=work,daemon=True,name='knowledge-warmup').start()
    return {'state':'loading'}

def system_status(store):
    def count(sql):
        try:return store.rows(sql)[0]['n']
        except Exception:return 0
    return dict(qdrant_online=qdrant_online(),models_state=MODELS.state,
        gpu_state=MODELS.state,model_error=MODELS.error,loaded_models=list(MODELS.loaded),peak_vram_mib=MODELS.peak_vram_mib,
        documents=count("SELECT count(*) n FROM kb_documents WHERE domain IN ('battery','methodology') AND status='available'"),
        approved_mechanisms=count("SELECT count(*) n FROM kb_mechanisms WHERE status='approved'"),
        needs_edit_mechanisms=count("SELECT count(*) n FROM kb_mechanisms WHERE status='needs_edit'"),
        draft_mechanisms=count("SELECT count(*) n FROM kb_mechanisms WHERE status='draft_grounded'"),
        terms=count('SELECT count(*) n FROM kb_terms'),
        total_mechanisms=count('SELECT count(*) n FROM kb_mechanisms'))
