"""One interaction reserves its last model call for a tool-free answer."""
from contextvars import ContextVar
from functools import wraps

calls = ContextVar('interaction_calls', default=None)

def remaining():
    state = calls.get()
    return 8 - state['used'] if state is not None else 8

def budgeted(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        token = calls.set({'used': 0})
        try:
            return fn(*args, **kwargs)
        finally:
            calls.reset(token)
    return wrapped

class RetrievalProgress:
    def __init__(self):
        self.seen = set()
        self.stale = 0

    def observe(self, name, result):
        if name != 'search_kb':
            self.stale = 0
            return
        keys = {h.get('chunk_id') or (h.get('doc_id'), h.get('text')) for h in result.get('hits', []) if h.get('text')}
        self.stale = self.stale + 1 if not keys - self.seen else 0
        self.seen |= keys
