"""Thread-local progress and cooperative cancellation, shared by trusted runners."""
from contextlib import contextmanager
from contextvars import ContextVar

_control = ContextVar('execution_control', default=None)

class Cancelled(RuntimeError):
    pass

def cancelled():
    control = _control.get()
    return bool(control and control.cancel.is_set())

def checkpoint():
    if cancelled():
        raise Cancelled('用户已停止运行；已完成产物保留')

def emit(stage, **details):
    checkpoint()
    control = _control.get()
    if control:
        control.emit(stage, **details)

@contextmanager
def execution(control):
    token = _control.set(control)
    try:
        yield
    finally:
        _control.reset(token)
